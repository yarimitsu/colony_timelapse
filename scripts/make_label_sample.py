#!/usr/bin/env python3
"""
Draw a random sample of images from every Marker year for labeling by eye (then run scripts/label_images.py).

    python scripts/make_label_sample.py                  100 images per year
    python scripts/make_label_sample.py --per-year 200   tops up to 200 per year; images already drawn are kept
    python scripts/make_label_sample.py --years 2016 2020

Writes  labels/sample.csv                       one row per image, with its source file and the current model's class
        processed_images/label_sample/*.jpg     local copies, so the labeling tool does not wait on the G: drive
Raw images are only read, never changed.
"""

import argparse
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mjpeg_frames import frame_index, read_frame  # noqa: E402

RAW = Path("G:/USGS_mybook/Data/CI_colony_cams")
SAMPLE = ROOT / "labels" / "sample.csv"
IMAGES = ROOT / "processed_images" / "label_sample"
COLUMNS = ["id", "year", "datetime", "note", "source", "frame", "model_class", "image"]

SEED = 2025
MAX_WIDTH = 1600     # wide enough to judge by eye; the full-size original stays on G:
DARK = 25            # mean brightness 0-255. 2016 and 2017 ran all night; later cameras did not
VIDEO_STEP = 20      # seconds between video frames
AKDT = timezone(timedelta(hours=-8))  # camera clocks stay on Alaska summer time

# The 2017 june-july clock was on the wrong date and about 2 h 24 min fast. Its last frame is matched to the start of the
# next folder, so corrected times are good to a few minutes.
JUNE_2017_SHIFT = datetime(2017, 7, 4, 9, 40, 20) - datetime(2014, 11, 5, 12, 6, 20)


def photo_candidates(year):
    """All images in a year's results file, with paths pointed at the G: drive."""
    found = list((ROOT / "results").glob(f"Marker{year}_results_*.csv"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one results CSV for {year}, found {len(found)}")
    df = pd.read_csv(found[0], usecols=["original_path", "processed_path", "datetime_taken", "top_class"], low_memory=False)
    # Results were run from several drives (F:, H:, I:, G:), so rebuild each path on G:. 2025 kept its DCIM folder there.
    folder = next((n for n in (f"Marker {year}", f"Marker{year}") if (RAW / n).exists()), None)
    if folder is None:
        raise FileNotFoundError(f"no Marker {year} folder in {RAW}")
    inside = "DCIM/" if (RAW / folder / "DCIM").exists() else ""
    tail = df["original_path"].str.replace("\\", "/", regex=False).str.extract(r"([^/]+/[^/]+)$")[0]
    rel = folder + "/" + inside + tail
    return pd.DataFrame({"source": rel, "frame": -1, "small_copy": df["processed_path"], "datetime": df["datetime_taken"].astype(str).str[:19],
                         "note": "", "model_class": df["top_class"].fillna("")})


def video_candidates(year):
    """All frames in the 2016 or 2017 video files."""
    folder = RAW / f"Marker {year}"
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".tlv", ".avi") and "not useful" not in p.parts[-2])
    with ThreadPoolExecutor(6) as pool:
        lengths = list(pool.map(lambda p: len(frame_index(p)), files))
    parts = []
    for path, n in zip(files, lengths):
        # The file is saved as its last frame is taken, so count back from there
        end = datetime.fromtimestamp(path.stat().st_mtime, AKDT).replace(tzinfo=None)
        note = ""
        if path.parent.name == "june-july":
            end, note = end + JUNE_2017_SHIFT, "clock corrected"
        times = pd.Timestamp(end) - pd.to_timedelta(VIDEO_STEP * np.arange(n - 1, -1, -1), unit="s")
        parts.append(pd.DataFrame({"source": path.relative_to(RAW).as_posix(), "frame": np.arange(n),
                                   "datetime": times.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "model_class": ""}))
    return pd.concat(parts, ignore_index=True)


_index_cache = {}


def load(row):
    """Open one candidate. Returns (image, note); the image is None when it is too dark to judge or is damaged."""
    path, note = RAW / row.source, row.note
    if row.frame < 0 and not path.exists():
        # Some originals are no longer on G: (2023 folders 111-119). Use the 224-pixel copy the model saw; quietly drawing
        # a different image instead would leave mid-season out of the sample.
        path, note = Path(row.small_copy), "small copy only"
        if not path.exists():
            raise FileNotFoundError(f"{row.source}: no original on G: and no small copy")
    try:
        if row.frame >= 0:
            if path not in _index_cache:
                _index_cache[path] = frame_index(path)
            data = read_frame(path, *_index_cache[path][row.frame])
        else:
            data = path.read_bytes()
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (OSError, ValueError) as err:
        print(f"  NOTE: skipped {row.source} frame {row.frame}: {err}")
        return None, note
    if note == "small copy only":  # trim the white bars added when it was made
        img = img.crop(ImageChops.difference(img, Image.new("RGB", img.size, "white")).point(lambda v: 255 * (v > 40)).getbbox())
    if ImageStat.Stat(img.convert("L")).mean[0] < DARK:
        return None, note
    if img.width > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, round(img.height * MAX_WIDTH / img.width)), Image.Resampling.LANCZOS)
    return img, note


def draw_year(year, want, have):
    """Randomly draw images until the year has `want`. Returns the new rows."""
    mine = have[have["year"] == year]
    need = want - len(mine)
    if need <= 0:
        print(f"{year}: already has {len(mine)}")
        return []
    pool = video_candidates(year) if year in (2016, 2017) else photo_candidates(year)
    used = set(zip(mine["source"], mine["frame"]))
    # Seed depends on how many exist, so a top-up is repeatable but does not redraw the first batch
    order = pool.sample(frac=1, random_state=SEED + year + len(mine))
    rows, dark, number = [], 0, len(mine)
    candidates = (r for r in order.itertuples(index=False) if (r.source, r.frame) not in used)
    with ThreadPoolExecutor(8) as threads:
        while need > len(rows):
            batch = [r for _, r in zip(range(min(need - len(rows), 32)), candidates)]
            if not batch:
                break
            for r, (img, note) in zip(batch, threads.map(load, batch)):
                if img is None:
                    dark += 1
                    continue
                number += 1
                name = f"{year}_{number:04d}"
                img.save(IMAGES / f"{name}.jpg", quality=90)
                rows.append(dict(zip(COLUMNS, [name, year, r.datetime, note, r.source, r.frame, r.model_class,
                                               f"{name}.jpg"])))
    print(f"{year}: drew {len(rows)} from {len(pool):,} (skipped {dark} dark or damaged, "
          f"{sum(x['note'] == 'small copy only' for x in rows)} from small copies)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Draw a random labeling sample from every Marker year")
    ap.add_argument("--per-year", type=int, default=100)
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2016, 2026)))
    args = ap.parse_args()

    if not RAW.exists():
        sys.exit(f"ERROR: {RAW} is not available")
    IMAGES.mkdir(parents=True, exist_ok=True)
    SAMPLE.parent.mkdir(exist_ok=True)
    have = pd.read_csv(SAMPLE, keep_default_na=False) if SAMPLE.exists() else pd.DataFrame(columns=COLUMNS)

    for year in args.years:
        rows = draw_year(year, args.per_year, have)
        if rows:
            have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if len(have) else pd.DataFrame(rows)
            # Save after every year so an interruption loses at most one year
            tmp = SAMPLE.with_suffix(".tmp")
            have.sort_values("id").to_csv(tmp, index=False)
            tmp.replace(SAMPLE)
    print(f"{len(have)} images listed in {SAMPLE}")


if __name__ == "__main__":
    main()
