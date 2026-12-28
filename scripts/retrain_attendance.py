#!/usr/bin/env python3
"""
Retrain the attendance model, and test it fairly.

    python scripts/retrain_attendance.py cv --train new      5-fold test, training on the random labels only
    python scripts/retrain_attendance.py cv --train new+targeted  the same, adding the extra images picked for the weak spots
    python scripts/retrain_attendance.py cv --train new+old  the same, adding the thinned 2024 and 2020 Timelapse scores
    python scripts/retrain_attendance.py final --skip-extras 2016     how models/attendance_v3.pt was made: all labels except the 2016 extras

Run scripts/prepare_training.py first. Starts from models/yolo_weights.pt and never overwrites it.

How the test stays fair
- Tested on the random and targeted images, marked in the column "set". Only the random ones give an overall accuracy. The older
  scores are not used for testing: they are long runs of near-identical frames.
- Split by calendar date: a date used for testing is never used for training, from either set of labels.
- The number of passes is fixed in advance, and the last model is used. Picking the best pass on the test images would leak.
"""

import argparse
import copy
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"  # ultralytics otherwise downloads and installs packages without asking; set before importing it

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "labels" / "training_table.csv"
START = ROOT / "models" / "yolo_weights.pt"
OUT = ROOT / "results" / "qc" / "retrain"
CLASSES = ["Few_Half", "Many_All", "Zero"]  # same order as inside the current model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # the graphics card when PyTorch can see one
FOLDS = 5
EPOCHS = 25
BATCH = 32
RATE = 5e-4
# The older scores were taken every 15-30 s. Keep one per class per 5 minutes, at most 20 per class per day, so a few
# June and July days do not outweigh everything else.
THIN_MINUTES, THIN_MAX = 5, 20


def load(paths):
    with ThreadPoolExecutor(8) as pool:  # reading files, not the model, is the slow part once a graphics card is used
        return torch.from_numpy(np.stack(list(pool.map(lambda p: np.asarray(Image.open(p).convert("RGB")), paths)))).permute(0, 3, 1, 2)


def thin(old, rng):
    slot = pd.to_datetime(old["datetime"]).dt.floor(f"{THIN_MINUTES}min")
    one = old.sample(frac=1, random_state=rng).groupby([slot, "label"]).head(1)
    return one.groupby(["day", "label"]).head(THIN_MAX)


def augment(x, gen):
    """Small shifts and lighting changes only. No cropping or erasing: that can remove the only birds in a Few_Half image."""
    n = len(x)
    # Random numbers are always drawn on the CPU, so a seed means the same thing with or without a graphics card
    u = lambda lo, hi, *shape: (lo + (hi - lo) * torch.rand(n, *shape, generator=gen)).to(x.device)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = u(0.95, 1.05)
    theta[:, :, 2] = u(-0.06, 0.06, 2)  # up to about 7 of 224 pixels each way, for camera shifts
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * u(0.5, 1.5, 1, 1, 1)                          # color strength
    mid = x.mean((1, 2, 3), keepdim=True)
    x = (x - mid) * u(0.6, 1.4, 1, 1, 1) + mid * u(0.6, 1.4, 1, 1, 1)     # contrast and brightness
    return x.clamp(0, 1)


def fit(train, seed):
    """Fine-tune the current model on a table of images. Returns the network, in eval mode."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x, y = load(train["path"]).to(DEVICE), torch.tensor([CLASSES.index(c) for c in train["label"]]).to(DEVICE)
    yolo = YOLO(str(START))
    assert [yolo.names[i] for i in range(3)] == CLASSES, "class order differs from the current model"
    net = copy.deepcopy(yolo.model).float().to(DEVICE)
    for p in net.parameters():
        p.requires_grad = True
    # Few_Half is rare; weight by one over the square root of the class size, a compromise between ignoring and inflating it
    weight = 1 / torch.bincount(y, minlength=3).clamp(min=1).float().sqrt()
    weight = weight / weight.mean()
    steps = EPOCHS * (len(y) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=steps, pct_start=0.1)
    net.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y) - BATCH + 1, BATCH):
            k = order[i:i + BATCH]
            out = net(augment(x[k].float() / 255, gen))
            loss = F.cross_entropy(out, y[k], weight=weight, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


@torch.no_grad()
def predict(net, paths):
    x, where = load(paths), next(net.parameters()).device
    out = []
    for i in range(0, len(x), 64):
        r = net(x[i:i + 64].to(where).float() / 255)
        out.append((r[0] if isinstance(r, (tuple, list)) else r.softmax(1)).cpu())  # in eval mode YOLO returns probabilities first
    return torch.cat(out).numpy()


def run_fold(job):
    name, fold, seed, train, test, threads, save_as = job
    torch.set_num_threads(threads)
    net = fit(train, seed * 100 + fold)
    if save_as:  # kept so other images can be scored later by a model that never saw their date
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, save_as)  # so it loads on any computer
    prob = predict(net, test["path"])
    res = test[["id", "set", "year", "day", "datetime", "label", "label_first", "model_class", "seen"]].copy()
    for j, c in enumerate(CLASSES):
        res[f"p_{c}"] = prob[:, j]
    res["pred"] = [CLASSES[j] for j in prob.argmax(1)]
    res["fold"], res["seed"], res["n_train"] = fold, seed, len(train)
    print(f"{name} seed {seed} fold {fold}: trained on {len(train)}, tested on {len(test)}, "
          f"{100 * (res['pred'] == res['label']).mean():.1f}% agree", flush=True)
    return res


def cross_validate(which, seeds, workers, threads, tag, skip_extras):
    df = pd.read_csv(TABLE, keep_default_na=False)
    df["seen"] = df["seen"].astype(str) == "True"
    # Both sets are split together, so every --train choice is tested on the same images in the same folds
    rand, old = df[df["set"].isin(["random", "targeted"])].reset_index(drop=True), df[df["set"] == "old"]
    jobs, name = [], f"cv{tag}_{which}" + "".join(f"_no{y}extras" for y in skip_extras)
    (OUT / "nets").mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        strata = rand["label"] + rand["year"].astype(str)
        for fold, (a, b) in enumerate(cv.split(rand, strata, rand["day"])):
            train, test = rand.iloc[a], rand.iloc[b]
            if "targeted" not in which:
                train = train[train["set"] == "random"]
            train = train[~((train["set"] == "targeted") & train["year"].isin(skip_extras))]
            if "old" in which:
                train = pd.concat([train, thin(old[~old["day"].isin(test["day"])], seed)])
            assert not set(train["day"]) & set(test["day"]), "a test date leaked into training"
            jobs.append((name, fold, seed, train, test, threads, OUT / "nets" / f"{name}_seed{seed}_fold{fold}.pt"))
    if DEVICE == "cuda":  # one at a time: the card is the limit, and every extra process needs its own memory
        res = pd.concat(map(run_fold, jobs), ignore_index=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            res = pd.concat(pool.map(run_fold, jobs), ignore_index=True)
    res.to_csv(OUT / f"{name}_seed{'-'.join(map(str, seeds))}.csv", index=False)


def train_final(out, seed, threads, skip_extras):
    """Train on every random and targeted label and save in the same format as the current model, so the pipeline can load it."""
    if out.exists():
        sys.exit(f"ERROR: {out} already exists; choose another name")
    torch.set_num_threads(threads)
    df = pd.read_csv(TABLE, keep_default_na=False)
    df = df[df["set"].isin(["random", "targeted"]) & ~((df["set"] == "targeted") & df["year"].isin(skip_extras))]
    net = fit(df, seed).cpu()
    yolo = YOLO(str(START))
    yolo.model = net
    if yolo.ckpt:
        yolo.ckpt["ema"] = None  # otherwise the old weights stored here would be loaded instead of the new ones
    yolo.save(str(out))

    # Read the file back the way the pipeline does and compare with the network just trained
    ours = predict(net, df["path"])
    back = YOLO(str(out))
    theirs = np.stack([r.probs.data.cpu().numpy() for r in back.predict(list(df["path"]), imgsz=224, verbose=False)])
    print(f"saved {out}, trained on {len(df)} images, classes {back.names}")
    print(f"after reloading: largest probability difference {np.abs(ours - theirs).max():.4f}, "
          f"same class for {(ours.argmax(1) == theirs.argmax(1)).sum()} of {len(df)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Retrain and test the attendance model")
    ap.add_argument("task", choices=["cv", "final"])
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "attendance_v3.pt")
    ap.add_argument("--tag", default="", help="added to the test result file names")
    ap.add_argument("--train", choices=["new", "new+targeted", "new+old", "new+targeted+old"], default="new")
    ap.add_argument("--skip-extras", type=int, nargs="*", default=[], help="years whose targeted images are left out of training")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if not TABLE.exists():
        sys.exit("ERROR: run scripts/prepare_training.py first")
    if args.task == "final":
        train_final(args.out, args.seeds[0], args.threads, args.skip_extras)
    else:
        cross_validate(args.train, args.seeds, args.workers, args.threads, args.tag, args.skip_extras)
