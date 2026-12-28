#!/usr/bin/env python3
"""
Classify the 2016 and 2017 videos with the retrained model, one frame every 2 minutes, into results/v3/.

    python scripts/classify_videos.py                pull the frames, then classify them
    python scripts/classify_videos.py --test 300     speed test on a few frames that are not on D: yet

These years are motion-JPEG video with one frame per 20 seconds, so they never went through process_year.py. Frames are read from G: (never
changed) and saved as 224-pixel copies in processed_images/published_check_224/, where the frames for the check against the
flush record already are. Frames are treated as in training: 2017 is cropped to the ledge, and anything too dark to see is skipped.

The output has the same columns as the other years, with an empty score: the USGS model never scored these views, so the score is untested here.
Times are the corrected ones (the June 2017 camera clock was wrong).
"""

import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import make_label_sample as M  # noqa: E402
import prepare_training as P  # noqa: E402
import rerun_attendance as W  # noqa: E402
import retrain_attendance as R  # noqa: E402

FRAMES = ROOT / "processed_images" / "published_check_224"
STEP = "2min"
WEAK_2017 = pd.Timestamp("2017-07-04 09:40:00")  # the camera was re-aimed; after this the model often misses flushes


def extract(row, index, resizer):
    """Save one frame as a 224-pixel copy. Returns 'dark' or 'damaged' when it cannot be used, otherwise the path."""
    out = FRAMES / f"{row.year}_{row.dt:%Y%m%d_%H%M%S}.jpg"
    if out.exists():
        return str(out)
    try:
        im = Image.open(io.BytesIO(M.read_frame(M.RAW / row.source, *index[row.source][row.frame]))).convert("RGB")
    except OSError:
        return "damaged"
    if ImageStat.Stat(im.convert("L")).mean[0] < M.DARK:
        return "dark"
    if row.year == 2017:
        (w, h), (left, top, right, bottom) = im.size, P.CROP_2017
        im = im.crop((round(left * w), round(top * h), round(right * w), round(bottom * h)))
    f = io.BytesIO()
    im.save(f, "JPEG", quality=95)
    f.seek(0)
    if not resizer.resize_image(f, out):
        return "damaged"
    return str(out)


def main():
    ap = argparse.ArgumentParser(description="Classify the 2016 and 2017 videos")
    ap.add_argument("--test", type=int, help="only pull this many new frames, to measure the speed")
    args = ap.parse_args()
    FRAMES.mkdir(parents=True, exist_ok=True)
    resizer = P.ImageProcessor(yaml.safe_load((ROOT / "config" / "config.yaml").read_text()))

    v = pd.concat([M.video_candidates(y).assign(year=y) for y in (2016, 2017)])
    v["dt"] = pd.to_datetime(v["datetime"])
    v = v.sort_values("dt")
    v = v[v["dt"].dt.hour.between(3, 23)]
    v = v.groupby(["year", v["dt"].dt.floor(STEP)]).head(1).reset_index(drop=True)
    if args.test:
        new = [not (FRAMES / f"{r.year}_{r.dt:%Y%m%d_%H%M%S}.jpg").exists() for r in v.itertuples()]
        print(f"{len(v):,} frames in all, {sum(new):,} still to pull")
        v = v[new].sample(args.test, random_state=1)
    index = {s: M.frame_index(M.RAW / s) for s in v["source"].unique()}
    start = time.time()
    with ThreadPoolExecutor(10) as pool:
        v["processed_path"] = list(pool.map(lambda r: extract(r, index, resizer), v.itertuples()))
    print(f"frames ready in {time.time() - start:.0f} s ({len(v) / (time.time() - start):.0f} a second)", flush=True)
    if args.test:
        return

    net = R.YOLO(str(W.CLASS_MODEL)).model.float().to(R.DEVICE).eval()
    W.OUT.mkdir(parents=True, exist_ok=True)
    for year, d in v.groupby("year"):
        target = W.OUT / f"Marker{year}_attendance_v3.csv"
        bad = d["processed_path"].isin(["dark", "damaged"])
        print(f"{year}: {(d.processed_path == 'dark').sum():,} dark, {(d.processed_path == 'damaged').sum():,} damaged frames left out")
        d = d[~bad].copy()
        p = W.run(d["processed_path"].tolist(), net, None)
        blank = np.isnan(p[:, 0])
        out = pd.DataFrame({
            "original_path": [f"{M.RAW / s}#frame={f}" for s, f in zip(d["source"], d["frame"])],
            "processed_path": d["processed_path"].values,
            "datetime_taken": d["dt"].dt.strftime("%Y-%m-%d %H:%M:%S").values,
            "top_class": np.where(blank, None, np.array(R.CLASSES)[np.nan_to_num(p[:, :3]).argmax(1)]),
        })
        for name in ("Zero", "Few_Half", "Many_All"):
            out[f"p_{name}"] = p[:, R.CLASSES.index(name)].round(5)
        out["score"] = np.nan
        out["note"] = np.where(blank, "image missing or damaged",
                               np.where((year == 2017) & (d["dt"] >= WEAK_2017), "view after 4 July 2017: flushes are often missed", "video, one frame per 2 minutes"))
        tmp = target.with_suffix(".tmp")
        out.to_csv(tmp, index=False)
        tmp.replace(target)
        print(f"{year}: {len(out):,} frames, {d.dt.min()} to {d.dt.max()}, {out.top_class.value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
