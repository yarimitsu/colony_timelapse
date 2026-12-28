#!/usr/bin/env python3
"""
Collect every human-scored image into one table for retraining the attendance model.

    python scripts/prepare_training.py

Writes labels/training_table.csv, one row per image:
    path    the 224-pixel copy, made the same way as for the real runs (ImageProcessor.resize_image)
    label   Zero, Few_Half, Many_All
    set     "random" = the random sample labeled in label_images.py (the only fair test of overall accuracy)
            "targeted" = extra images picked where the model is weak (label_images.py --targeted). Good for training and for
                         testing the hard cases, but their accuracy says nothing about an average image
            "old"    = earlier Timelapse scores for 2024 and 2020 (for training only; long runs of near-identical frames)
    seen    True when the current model was trained on images from that day, so it has an unfair advantage there
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from image_processor import ImageProcessor  # noqa: E402

COPIES = ROOT / "processed_images"
VIDEO_COPIES = COPIES / "label_sample_224"
OLD_2024 = Path("I:/yolo_markercam/TimelapseData.ddb")
OLD_2020 = ROOT / "results" / "qc" / "Marker2020" / "human_scores.csv"
OUT = ROOT / "labels" / "training_table.csv"

# The 2017 camera was wide-angle, so the colony is cut out first. Same area the labeling window opens on
# (fractions: left, top, right, bottom). 2016 is used whole.
CROP_2017 = (0.23, 0.08, 0.79, 0.64)

SCORES = {"Zero": "Zero", "Few": "Few_Half", "Half": "Few_Half", "Most": "Many_All", "All_": "Many_All"}
# Days the current model was trained on (results/qc/training_set_review.py)
SEEN = {"2024-06-01", "2024-06-08", "2024-06-20", "2024-06-21", "2024-06-22", "2024-06-24", "2024-06-28", "2024-06-29",
        "2024-06-30", "2024-07-05"}


def new_labels(which):
    """which = "random" or "targeted"."""
    end = "" if which == "random" else "_targeted"
    sample = pd.read_csv(ROOT / "labels" / f"sample{end}.csv", keep_default_na=False)
    labels = pd.read_csv(ROOT / "labels" / f"labels{end}.csv", keep_default_na=False)
    df = sample.merge(labels[["id", "label"]], on="id", validate="1:1")
    # Where an image was labeled a second time (label_images.py --recheck), the second answer is used: it was given with the
    # foreground-only rule on screen. The first answer is kept beside it.
    df["label_first"] = df["label"]
    recheck = ROOT / "labels" / f"recheck{end}.csv"
    if recheck.exists():
        second = pd.read_csv(recheck, keep_default_na=False).set_index("id")["label"]
        df["label"] = df["id"].map(second).fillna(df["label"])
        print(f"{which}, second look: {len(second)} images, {(df['label'] != df['label_first']).sum()} labels changed")
    df = df[df["label"] != "Unreadable"].copy()

    resizer = ImageProcessor(yaml.safe_load((ROOT / "config" / "config.yaml").read_text()))
    VIDEO_COPIES.mkdir(exist_ok=True)
    paths = []
    for r in df.itertuples():
        if r.year >= 2018:
            folder, name = r.source.split("/")[-2:]
            # The 2022 copies were saved in a folder without "Marker" in its name
            paths.append(COPIES / ("2022" if r.year == 2022 else f"Marker{r.year}") / f"{folder}_{name}")
            continue
        out = VIDEO_COPIES / r.image
        src = COPIES / "label_sample" / r.image
        if r.year == 2017:
            img = Image.open(src)
            w, h = img.size
            l, t, rt, b = CROP_2017
            src = VIDEO_COPIES / f"crop_{r.image}"
            img.crop((round(l * w), round(t * h), round(rt * w), round(b * h))).save(src, quality=95)
        if not resizer.resize_image(src, out):
            raise OSError(f"could not resize {src}")
        paths.append(out)
    df["path"] = [str(p) for p in paths]
    return df.assign(set=which)[["id", "year", "datetime", "path", "label", "model_class", "set", "label_first"]]


def old_2024():
    # Read-only, so the Timelapse database cannot be changed by accident
    con = sqlite3.connect(f"file:{OLD_2024.as_posix()}?mode=ro", uri=True)
    df = pd.read_sql("select File, DateTime, Zero, Few, Half, Most, All_ from DataTable", con)
    con.close()
    flags = df[list(SCORES)].eq("true")
    df = df[flags.sum(axis=1) == 1].copy()  # frames with no score, or two, are not usable
    df["label"] = flags.loc[df.index].idxmax(axis=1).map(SCORES)
    # The scored copies were called 103RECNX_MBL_4549.JPG; the same frame here is 103RECNX_RCNX4549.JPG
    df["path"] = [str(COPIES / "Marker2024" / f"{f[:8]}_RCNX{f[-8:-4]}.JPG") for f in df["File"]]
    return df.assign(id="old_" + df["File"].str[:-4], year=2024, datetime=df["DateTime"])


def old_2020():
    df = pd.read_csv(OLD_2020)
    df["label"] = df["human"].map(SCORES)
    df["path"] = [str(COPIES / "Marker2020" / f"{a}_{b}") for a, b in zip(df["parent_folder"], df["File"])]
    return df.assign(id="old2020_" + df["parent_folder"] + "_" + df["File"].str[:-4], year=2020, datetime=df["DateTime"])


def main():
    old = pd.concat([old_2024(), old_2020()], ignore_index=True)
    old = old.assign(set="old", model_class="")[["id", "year", "datetime", "path", "label", "model_class", "set"]]
    df = pd.concat([new_labels("random"), new_labels("targeted"), old], ignore_index=True)
    df["label_first"] = df["label_first"].fillna("")
    df["day"] = pd.to_datetime(df["datetime"]).dt.strftime("%Y-%m-%d")
    df["seen"] = df["day"].isin(SEEN)

    missing = [p for p in df["path"] if not Path(p).exists()]
    if missing or df["label"].isna().any() or df["id"].duplicated().any():
        sys.exit(f"ERROR: {len(missing)} images missing (first: {missing[:3]}), {df['label'].isna().sum()} without a label, "
                 f"{df['id'].duplicated().sum()} duplicate ids")
    df.to_csv(OUT, index=False)
    print(pd.crosstab([df["set"], df["year"]], df["label"]).to_string())
    print(f"random images from days the current model trained on: {(df['seen'] & (df['set'] == 'random')).sum()}")


if __name__ == "__main__":
    main()
