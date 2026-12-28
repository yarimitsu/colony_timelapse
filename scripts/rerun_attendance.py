#!/usr/bin/env python3
"""
Classify every image already in results/ with the retrained model, into results/v3/. The old results are only read.

    python scripts/rerun_attendance.py                 all years 2018-2025
    python scripts/rerun_attendance.py --years 2021    one year
    python scripts/rerun_attendance.py --limit 5000    speed test, nothing saved

One row per row of the old file, in the same order, so the two can be compared line by line and the images left out of 2025
stay out. A year that is already done is skipped, so an interrupted run can simply be started again.

Columns: original_path, processed_path, datetime_taken, top_class, p_Zero, p_Few_Half, p_Many_All, score, note
    top_class   the class with the highest probability; empty when the image is missing or damaged
    score       continuous attendance, learned from the USGS Flow Photo Explorer (only if models/attendance_score.pt exists).
                High = many murres. The units have no meaning of their own.
    note        where the answer needs care
"""

import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import attendance_score as S  # noqa: E402
import retrain_attendance as R  # noqa: E402

CLASS_MODEL = ROOT / "models" / "attendance_v3.pt"
SCORE_MODEL = ROOT / "models" / "attendance_score.pt"
OUT = ROOT / "results" / "v3"
BATCH = 512
TIP_2020 = pd.Timestamp("2020-08-26 12:16:30")   # the camera fell; the ledge is only the top edge of the frame after this
HAZE_2020 = pd.Timestamp("2020-09-18")           # murres nearly gone; haze or low sun on the empty ledge can look like a full one


def read(path):
    """The image as an array, or None when it is missing or damaged."""
    try:
        with Image.open(io.BytesIO(Path(path).read_bytes())) as im:
            a = np.asarray(im.convert("RGB"))
        return a if a.shape == (224, 224, 3) else None
    except (OSError, ImportError):  # ImportError: ultralytics looks for an extra package when an image cannot be read
        return None


def load_batch(pool, paths):
    images = list(pool.map(read, paths))
    good = np.array([a is not None for a in images])
    x = torch.from_numpy(np.stack([a for a in images if a is not None])) if good.any() else None
    return good, x


@torch.no_grad()
def run(paths, net, score):
    """Class probabilities (order of R.CLASSES) and score for every path; blank where the image could not be read."""
    out = np.full((len(paths), 4), np.nan)
    starts = range(0, len(paths), BATCH)
    with ThreadPoolExecutor(12) as pool, ThreadPoolExecutor(3) as ahead:
        # Keep a few batches loading ahead so the graphics card does not wait for the disk
        waiting = []
        jobs = iter(starts)
        for _ in range(3):
            i = next(jobs, None)
            if i is not None:
                waiting.append((i, ahead.submit(load_batch, pool, paths[i:i + BATCH])))
        while waiting:
            i, job = waiting.pop(0)
            good, x = job.result()
            j = next(jobs, None)
            if j is not None:
                waiting.append((j, ahead.submit(load_batch, pool, paths[j:j + BATCH])))
            if x is None:
                continue
            x = x.to(R.DEVICE).permute(0, 3, 1, 2).float() / 255
            row = np.flatnonzero(good) + i
            out[row, :3] = net(x)[0].cpu().numpy()
            if score is not None:
                out[row, 3] = score["net"](x)[1].squeeze(1).cpu().numpy() * score["sd"] + score["mean"]
    return out


def main():
    ap = argparse.ArgumentParser(description="Classify all images again with the retrained model")
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2018, 2026)))
    ap.add_argument("--limit", type=int, help="only this many images per year, for a speed test; nothing is saved")
    args = ap.parse_args()

    yolo = R.YOLO(str(CLASS_MODEL))
    assert [yolo.names[i] for i in range(3)] == R.CLASSES, "class order differs from what this script expects"
    net, score = yolo.model.float().to(R.DEVICE).eval(), None
    if SCORE_MODEL.exists():
        score = torch.load(SCORE_MODEL)
        n = S.score_net()
        n.load_state_dict(score["net"])
        score["net"] = n.to(R.DEVICE).eval()
    print(f"running on {R.DEVICE}, class model {CLASS_MODEL.name}, score model {'yes' if score else 'no'}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    for year in args.years:
        target = OUT / f"Marker{year}_attendance_v3.csv"
        if target.exists() and not args.limit:
            print(f"{year}: already done", flush=True)
            continue
        found = list((ROOT / "results").glob(f"Marker{year}_results_*.csv"))
        if len(found) != 1:
            sys.exit(f"ERROR: expected one results CSV for {year}, found {len(found)}")
        df = pd.read_csv(found[0], usecols=["original_path", "processed_path", "datetime_taken"], low_memory=False)
        if args.limit:
            df = df.sample(args.limit, random_state=0)
        start = time.time()
        p = run(df["processed_path"].tolist(), net, score)
        speed = len(df) / (time.time() - start)
        if args.limit:
            print(f"{year}: {speed:.0f} images a second", flush=True)
            continue
        blank = np.isnan(p[:, 0])
        df["top_class"] = np.where(blank, None, np.array(R.CLASSES)[np.nan_to_num(p[:, :3]).argmax(1)])
        for name in ("Zero", "Few_Half", "Many_All"):
            df[f"p_{name}"] = p[:, R.CLASSES.index(name)].round(5)
        if score is not None:
            df["score"] = p[:, 3].round(4)
        when = pd.to_datetime(df["datetime_taken"], errors="coerce")
        df["note"] = np.select([blank, (when >= HAZE_2020) & (when.dt.year == 2020) & (df["top_class"] != "Zero"), (when >= TIP_2020) & (when.dt.year == 2020)],
                               ["image missing or damaged", "camera tipped; occupied is doubtful (haze)", "camera tipped; use as present or absent only"], "")
        tmp = target.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(target)
        print(f"{year}: {len(df):,} images, {blank.sum()} missing or damaged, {speed:.0f} a second", flush=True)


if __name__ == "__main__":
    main()
