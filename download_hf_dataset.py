"""
Download a hand-landmark dataset from Hugging Face and turn it into a samples CSV the app can import.

Default dataset: sid220/asl-now-fingerspelling (MIT licence). It already holds MediaPipe hand
landmarks (21 points, x y z), one JSON file per sample, in one folder per letter. So no pictures
need processing: the points go straight into the same format as the Train tab.

Steps (in the project folder, inside the virtual environment):
    pip install huggingface_hub
    python download_hf_dataset.py                      # downloads + writes hf_samples.csv
    python import_dataset.py --csv hf_samples.csv --max-per-sign 300 --train

Options:
    --repo   another dataset with the same layout (<LABEL>/<anything>.json)
    --aspect width:height of the camera the dataset was recorded with (default 4:3). MediaPipe gives
             x and y as fractions of the picture, so this restores the true hand shape, as the app does.
    --out    output file (default hf_samples.csv)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

import sign_engine as se


def read_points(path: str):
    """One JSON file -> (21, 3) array, or None if it isn't one hand of 21 points."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if isinstance(data, dict):  # some datasets wrap the list: {"landmarks": [...]}
        data = next((v for v in data.values() if isinstance(v, list)), [])
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], list):
        data = data[0]          # a list holding one hand
    try:
        pts = np.array([[float(p["x"]), float(p["y"]), float(p.get("z", 0.0))] for p in data], np.float32)
    except (TypeError, KeyError, ValueError):
        return None
    return pts if pts.shape == (21, 3) and np.isfinite(pts).all() else None


def convert_folder(folder: str, aspect: str = "4:3", progress=None, cancelled=None):
    """Downloaded JSON samples -> [(folder label, (21, 3) landmarks)] in the app's format."""
    w, h = (float(v) for v in aspect.split(":"))
    files = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)
    if not files:
        raise RuntimeError(f"No .json sample files found in {folder}")
    out = []
    for n, path in enumerate(files, 1):
        if cancelled and n % 500 == 0 and cancelled():
            raise RuntimeError("Cancelled.")
        if progress and n % 500 == 0:
            progress(n, len(files), "")
        label = os.path.basename(os.path.dirname(path)).strip()
        pts = read_points(path)
        if pts is not None and label:
            out.append((label, se.aspect_correct(pts, w, h)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="sid220/asl-now-fingerspelling")
    ap.add_argument("--folder", help="use an already downloaded copy instead of downloading")
    ap.add_argument("--aspect", default="4:3", help="camera width:height (default 4:3)")
    ap.add_argument("--out", default="hf_samples.csv")
    args = ap.parse_args()

    folder = args.folder
    if not folder:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            sys.exit("Install the downloader first:  pip install huggingface_hub")
        folder = os.path.join("datasets", args.repo.replace("/", "__"))
        print(f"Downloading {args.repo} to {folder} ... (first time only; later runs reuse it)")
        snapshot_download(args.repo, repo_type="dataset", local_dir=folder, allow_patterns=["*.json", "*.md"])

    w, h = (float(v) for v in args.aspect.split(":"))
    files = [p for p in glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)]
    if not files:
        sys.exit(f"No .json sample files found in {folder}")

    counts, bad = Counter(), 0
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["label"] + [f"{a}{i}" for i in range(21) for a in "xyz"])
        for path in files:
            label = os.path.basename(os.path.dirname(path)).strip()
            pts = read_points(path)
            if pts is None or not label:
                bad += 1
                continue
            pts = se.aspect_correct(pts, w, h)   # same true-proportion step the app applies to the camera
            out.writerow([label] + [f"{v:.5f}" for v in pts.reshape(-1)])
            counts[label] += 1

    print(f"\nWrote {sum(counts.values())} samples to {args.out}  ({bad} files skipped)")
    for label, n in sorted(counts.items()):
        print(f"  {label:<10} {n}")
    print(f"\nNext:  python import_dataset.py --csv {args.out} --max-per-sign 300 --train")


if __name__ == "__main__":
    main()
