#!/usr/bin/env python3
"""
Resize a year's images in parallel BEFORE running process_year.py.

process_year.py resizes one image at a time. It also skips any image whose
resized copy already exists, so filling processed_images/<year>/ first gives
the same result sooner. The resizing itself is ImageProcessor.resize_image,
unchanged, so the pixels match what process_year.py would have written.

Usage (from the project root):
    python scripts/prefill_resize.py --year Marker2025 --source "G:/.../Marker2025"
    python scripts/prefill_resize.py --year Marker2025 --source "G:/.../Marker2025" --check
    python scripts/prefill_resize.py --year Marker2025 --source "G:/.../Marker2025" --metadata

--metadata writes processed_images/<year>_metadata.csv, which process_year.py also
reuses. Without it, process_year.py reopens every original to read its timestamp.
"""

import argparse
import fnmatch
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# image_processor imports these at the top, but resizing to JPG never calls them.
# Stand-ins let this script run on a machine where they are not installed.
for _name in ("exifread", "piexif"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)

import exifread  # noqa: E402
from image_processor import ImageProcessor  # noqa: E402

_processor = None  # one ImageProcessor per worker process


def _init(config):
    global _processor
    _processor = ImageProcessor(config)


def _resize(job):
    """Resize one image. Returns None if fine, or the source path if it failed."""
    src, dst = job
    # Write under a temporary name and rename at the end: process_year.py trusts any
    # file that exists, so an interrupted run must never leave a half-written JPG.
    tmp = dst.with_name(dst.name + ".part")
    if not _processor.resize_image(src, tmp):
        return str(src)
    os.replace(tmp, dst)
    return None


def find_images(ip, source, sizes=None):
    """
    Same list as ImageProcessor.find_images, but quicker on an external drive.

    The pipeline asks the drive about every file separately (8+ minutes for 2025).
    os.scandir gets the file type along with the folder listing. If `sizes` is a
    dict, it is filled with path -> size in bytes, also at no extra cost on Windows.
    """
    def names(folder):
        files, dirs = [], []
        with os.scandir(folder) as entries:
            for e in entries:
                (dirs if e.is_dir() else files).append(Path(e.path))
                if sizes is not None and not e.is_dir():
                    sizes[Path(e.path)] = e.stat().st_size
        return files, dirs

    files, level = [], [Path(source)]
    with ThreadPoolExecutor(8) as ex:
        while level:
            listed = list(ex.map(names, level))
            files += [f for fs, _ in listed for f in fs]
            level = [d for _, ds in listed for d in ds]
    # Same order of preference as ImageProcessor._detect_file_pattern
    for pattern in ("MLB_*.JPG", "RCNX*.JPG", "*.JPG"):
        found = [f for f in files if fnmatch.fnmatch(f.name, pattern)]
        if found:
            print(f"{len(found)} files match {pattern}", flush=True)
            return sorted(found)
    raise ValueError(f"No supported image files found in {source}")


def _opens(path):
    """Fully decode a resized image. Returns None if fine, or the path if not."""
    try:
        with Image.open(path) as im:
            im.load()
            return None if im.size == (224, 224) else str(path)
    except Exception:
        return str(path)


def _describe(job):
    """One metadata row, with the same fields as ImageProcessor.process_images."""
    src, dst, size, year_name = job
    # Resizing copies the EXIF block, so the timestamp is read from the local copy
    with open(dst, "rb") as f:
        tag = exifread.process_file(f, stop_tag="EXIF DateTimeOriginal").get("EXIF DateTimeOriginal")
    taken = (datetime.strptime(str(tag), "%Y:%m:%d %H:%M:%S") if tag
             else _processor.extract_datetime(src))  # pipeline's own fallback, on the original
    return {
        "original_path": str(src), "processed_path": str(dst), "processed_filename": dst.name,
        "parent_folder": src.parent.name, "datetime_taken": taken,
        "file_size_original": size, "file_size_processed": dst.stat().st_size,
        "location": "".join(filter(str.isalpha, year_name)),
        "year": "".join(filter(str.isdigit, year_name)), "dataset": year_name,
    }, tag is None


def write_metadata(ip, config, jobs, sizes, args):
    path = ip.processed_dir / f"{args.year}_metadata.csv"
    if path.exists():
        sys.exit(f"ERROR: {path} already exists; not overwriting it")
    todo = [(s, d, sizes[s], args.year) for s, d in jobs]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(config,)) as ex:
        rows = list(ex.map(_describe, todo, chunksize=200))
    df = pd.DataFrame([r for r, _ in rows])
    df = df.sort_values("datetime_taken", kind="stable").reset_index(drop=True)
    df.to_csv(path, index=False)
    print(f"{len(df)} rows written to {path}; "
          f"{sum(m for _, m in rows)} had no EXIF time and used the file date")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    # 12 of 28 cores by default, so the computer stays usable
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--check", action="store_true",
                    help="only check that every image has a readable resized copy")
    ap.add_argument("--metadata", action="store_true",
                    help="write the metadata CSV from the finished resized copies")
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    ip = ImageProcessor(config)
    out_dir = ip.processed_dir / args.year
    out_dir.mkdir(exist_ok=True)

    # Same image search and naming as the pipeline
    sizes = {}
    jobs = [(p, out_dir / ip.generate_new_filename(p))
            for p in find_images(ip, args.source, sizes)]
    if len({dst for _, dst in jobs}) != len(jobs):
        sys.exit("ERROR: two source images would get the same output name")
    have = {e.name for e in os.scandir(out_dir)}

    if args.check:
        missing = [d for _, d in jobs if d.name not in have]
        extra = have - {d.name for _, d in jobs}
        with ProcessPoolExecutor(args.workers) as ex:
            bad = [b for b in ex.map(_opens, [d for _, d in jobs if d.name in have],
                                     chunksize=200) if b]
        print(f"expected {len(jobs)}, missing {len(missing)}, unexpected {len(extra)}, "
              f"unreadable or wrong size {len(bad)}")
        for x in [*missing[:10], *sorted(extra)[:10], *bad[:10]]:
            print("  ", x)
        sys.exit(1 if missing or extra or bad else 0)

    if args.metadata:
        if any(d.name not in have for _, d in jobs):
            sys.exit("ERROR: some images are not resized yet; finish that first")
        return write_metadata(ip, config, jobs, sizes, args)

    todo = [j for j in jobs if j[1].name not in have]
    print(f"{len(jobs)} images, {len(jobs) - len(todo)} already done, {len(todo)} to do", flush=True)
    failed, start = [], time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(config,)) as ex:
        for i, bad in enumerate(ex.map(_resize, todo, chunksize=50), 1):
            if bad:
                failed.append(bad)
            if i % 10000 == 0:
                print(f"{i}/{len(todo)}  {i / (time.time() - start):.0f} images/s", flush=True)
    print(f"finished in {(time.time() - start) / 60:.1f} min, {len(failed)} failed")
    for x in failed[:20]:
        print("  ", x)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
