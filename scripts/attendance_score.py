#!/usr/bin/env python3
"""
A continuous attendance score, learned from the USGS Flow Photo Explorer (FPE) scores.

    python scripts/attendance_score.py match     find the local 224-pixel copy of every image FPE scored
    python scripts/attendance_score.py cv        fair test: 5 date groups, each scored by a model that never saw its dates
    python scripts/attendance_score.py final     train on every scored image -> models/attendance_score.pt

Why: FPE learned from pairs of images ("which shows more?") instead of classes, so its score falls smoothly as more of the
colony leaves. But it covers only one image per 15 minutes, 2018-2024. This model learns to give the same score, so that
every image can have one. High = many murres, low = empty. The units have no meaning of their own.
data/Flush_Rate_v10.csv is never used here. It is the yardstick.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import retrain_attendance as R  # noqa: E402

FPE = ROOT / "data" / "fpe-predictions-383.csv"
MATCHED = ROOT / "results" / "qc" / "fpe_matched.csv"
CLASS_CV = "cv5_new+targeted_no2016extras"  # its folds are reused, so class and score are tested on the same dates
NETS = R.OUT / "nets"
PASSES, BATCH, RATE = 6, 64, 3e-4


def match():
    f = pd.read_csv(FPE)
    f.columns = ["id", "utc", "fpe", "url"]
    f["minute"] = pd.to_datetime(f["utc"], format="%m/%d/%y %H:%M") - pd.Timedelta(hours=8)  # camera clocks are on Alaska summer time
    # FPE adds _1, _2 ... when a file name repeats. Camera numbers have four digits (MFDC_0018), so only 1-2 digits are cut
    f["file"] = f["url"].str.split("/").str[-1].str.upper().str.replace(r"(_\d{1,2})?\.JPG$", "", regex=True)
    parts = []
    for year, g in f.groupby(f["minute"].dt.year):
        found = list((ROOT / "results").glob(f"Marker{year}_results_*.csv"))
        if len(found) != 1:
            raise FileNotFoundError(f"expected one results CSV for {year}, found {len(found)}")
        r = pd.read_csv(found[0], usecols=["original_path", "processed_path", "datetime_taken"], low_memory=False)
        r["dt"] = pd.to_datetime(r["datetime_taken"], errors="coerce")
        r["minute"] = r["dt"].dt.floor("min")
        r["file"] = r["original_path"].str.replace("\\", "/", regex=False).str.split("/").str[-1].str.upper().str.replace(".JPG", "", regex=False)
        a = g.merge(r[["file", "minute", "dt", "processed_path"]], on=["file", "minute"])
        unique = a[~a["id"].duplicated(keep=False) & ~a["processed_path"].duplicated(keep=False)]
        print(f"{year}: {len(g)} scored, {len(unique)} matched to one local image, {a['id'].nunique() - len(unique)} ambiguous")
        parts.append(unique)
    m = pd.concat(parts)
    exists = m["processed_path"].map(lambda p: Path(p).exists())
    print(f"{(~exists).sum()} left out: listed in the results but without a local copy")
    m = m[exists].copy()
    m["day"] = m["dt"].dt.strftime("%Y-%m-%d")
    m[["id", "dt", "day", "fpe", "processed_path"]].to_csv(MATCHED, index=False)


def fold_of(days, seed=1):
    """Same date groups as the class model; dates without labels are spread over the groups by calendar day."""
    cv = pd.read_csv(R.OUT / f"{CLASS_CV}_seed{seed}.csv").groupby("day")["fold"].first()
    return np.array([int(cv[d]) if d in cv.index else pd.Timestamp(d).toordinal() % 5 for d in days])


def load_all(paths):
    """Images stay in ordinary memory; the graphics card would not hold them all."""
    return torch.cat([R.load(list(paths[i:i + 2048])) for i in range(0, len(paths), 2048)])


def score_net(state=None):
    net = R.YOLO(str(R.START)).model.float()
    if state is not None:
        net.load_state_dict(state)
    head = net.model[-1]
    head.linear = torch.nn.Linear(head.linear.in_features, 1)
    return net


def fit(net, x, y, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    for p in net.parameters():
        p.requires_grad = True
    net = net.to(R.DEVICE).train()
    steps = PASSES * (len(y) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=steps, pct_start=0.1)
    for _ in range(PASSES):
        order = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y) - BATCH + 1, BATCH):
            k = order[i:i + BATCH]
            out = net(R.augment(x[k].to(R.DEVICE).float() / 255, gen)).squeeze(1)
            loss = F.smooth_l1_loss(out, y[k].to(R.DEVICE))  # less thrown off by the odd wrong FPE score than squared error
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.no_grad()
def predict(net, x):
    out = []
    for i in range(0, len(x), 256):
        out.append(net(x[i:i + 256].to(R.DEVICE).float() / 255)[1].squeeze(1).cpu())  # [0] is a softmax, [1] the raw number
    return torch.cat(out).numpy()


def main(task):
    if task == "match":
        match()
        return
    df = pd.read_csv(MATCHED)
    x, y = load_all(df["processed_path"]), torch.tensor(df["fpe"].to_numpy(), dtype=torch.float32)
    mean, sd = y.mean(), y.std()
    if task == "cv":
        df["fold"], df["score"] = fold_of(df["day"]), np.nan
        for f in range(5):
            a, b = np.flatnonzero(df["fold"] != f), np.flatnonzero(df["fold"] == f)
            net = score_net(torch.load(NETS / f"{CLASS_CV}_seed1_fold{f}.pt"))
            net = fit(net, x[a], (y[a] - mean) / sd, 100 + f)
            df.loc[b, "score"] = predict(net, x[b]) * float(sd) + float(mean)
            torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "mean": float(mean), "sd": float(sd)}, NETS / f"score_fold{f}.pt")
            print(f"group {f}: trained on {len(a)}, tested on {len(b)}, r with FPE {np.corrcoef(df['score'][b], df['fpe'][b])[0, 1]:.3f}", flush=True)
        df.to_csv(R.OUT / "score_cv.csv", index=False)
    elif task == "final":
        out = ROOT / "models" / "attendance_score.pt"
        if out.exists():
            sys.exit(f"ERROR: {out} already exists")
        start = R.YOLO(str(ROOT / "models" / "attendance_v3.pt")).model.float().state_dict()
        net = fit(score_net(start), x, (y - mean) / sd, 1)
        torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "mean": float(mean), "sd": float(sd)}, out)
        print(f"saved {out}, trained on {len(y)} images")
    else:
        sys.exit("use: match, cv or final")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
