"""Import a sign language dataset into the app's training samples, then (optionally) train.

The app learns from hand LANDMARKS (21 points per hand), not from pictures. This script
turns a dataset into landmark samples in the same file the Train tab uses (data/samples.csv),
so the new signs appear in the Train tab and can be trained like recorded ones.

Two kinds of input are supported:

1. A folder of IMAGES, one sub-folder per sign (the layout of the Kaggle "ASL Alphabet" set):
       dataset/
           A/   img001.jpg  img002.jpg ...
           B/   ...
           HELLO/ ...
   MediaPipe finds the hand in each picture; pictures with no hand found are skipped.
   Kaggle folder names "space" and "del" become SPACE and DELETE; "nothing" is skipped.
   J and Z need movement, so they are skipped.

2. Another samples.csv (for example a friend's recordings from the Train tab):
       python import_dataset.py --csv friend_samples.csv

Examples (run in the project folder, inside the virtual environment):
    python import_dataset.py "C:\\Datasets\\asl_alphabet_train"
    python import_dataset.py "C:\\Datasets\\asl_alphabet_train" --max-per-sign 150 --train
    python import_dataset.py --csv friend_samples.csv --train

A copy of the current samples.csv is saved first (samples_backup_<date>.csv).
"""
import argparse
import csv
import datetime
import os
import random
import shutil
import sys
from collections import Counter


from sign_engine import (SAMPLES_PATH, STATIC_LETTERS, CustomClassifier, SampleStore,
                         aspect_correct, clean_sign_name, ensure_hand_model, pack_mediapipe_result,
                         parse_sample_row)

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
FOLDER_ALIASES = {"SPACE": "SPACE", "DEL": "DELETE", "DELETE": "DELETE"}
SKIP_FOLDERS = {"NOTHING", "NONE", "BLANK", "BACKGROUND"}


def sign_for_folder(folder_name: str):
    """Return (sign name, None) or (None, reason) for one dataset sub-folder."""
    name = " ".join(folder_name.replace("_", " ").split()).upper()
    if name in SKIP_FOLDERS:
        return None, "no hand in these pictures"
    if name in FOLDER_ALIASES:
        return FOLDER_ALIASES[name], None
    if len(name) == 1:
        if name in STATIC_LETTERS:
            return name, None
        return None, "needs movement (not a static sign)"
    try:
        return clean_sign_name(name), None
    except ValueError as e:
        return None, str(e)


def backup(path: str) -> None:
    if os.path.exists(path):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        copy = os.path.join(os.path.dirname(path), f"samples_backup_{stamp}.csv")
        shutil.copy2(path, copy)
        print(f"Backup of your current samples: {copy}")


def import_images(root: str, store: SampleStore, max_per_sign: int, flip: bool, min_conf: float) -> Counter:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_hand_model(print)),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=min_conf))

    added = Counter()
    folders = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if not folders:
        sys.exit(f"No sub-folders in {root}. Put each sign's pictures in its own folder (A, B, HELLO ...).")
    rng = random.Random(42)
    for folder in folders:
        sign, reason = sign_for_folder(folder)
        if sign is None:
            print(f"  skip  {folder:<12} ({reason})")
            continue
        files = [f for f in os.listdir(os.path.join(root, folder)) if f.lower().endswith(IMAGE_TYPES)]
        rng.shuffle(files)  # take a random mix, not just the first pictures
        tried = 0
        for f in files:
            if added[sign] >= max_per_sign:
                break
            img = cv2.imread(os.path.join(root, folder, f))
            if img is None:
                continue
            tried += 1
            if flip:  # the app records from a mirrored camera picture; match it
                img = cv2.flip(img, 1)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if result.hand_landmarks:
                # one or both hands (a two-hand sign keeps both), with true proportions like the app
                h, w = img.shape[:2]
                store.add(sign, aspect_correct(pack_mediapipe_result(result), w, h))
                added[sign] += 1
        print(f"  {sign:<12} {added[sign]:>4} samples  (hand found in {added[sign]} of {tried} pictures tried)")
    landmarker.close()
    return added


def import_csv(path: str, store: SampleStore, max_per_sign: int) -> Counter:
    added = Counter()
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            parsed = parse_sample_row(row)          # one-hand (64 columns) or two-hand (127 columns)
            if parsed is None:
                continue
            sign, reason = sign_for_folder(parsed[0])
            if sign is None or added[sign] >= max_per_sign:
                continue
            store.add(sign, parsed[1])
            added[sign] += 1
    for sign, n in sorted(added.items()):
        print(f"  {sign:<12} {n:>4} samples")
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description="Import a sign dataset into the app's training samples.")
    ap.add_argument("folder", nargs="?", help="dataset folder with one sub-folder of pictures per sign")
    ap.add_argument("--csv", help="import another samples.csv instead of pictures")
    ap.add_argument("--max-per-sign", type=int, default=150, help="samples to add per sign (default 150)")
    ap.add_argument("--no-flip", action="store_true", help="do not mirror the pictures")
    ap.add_argument("--min-confidence", type=float, default=0.5, help="hand detection confidence (default 0.5)")
    ap.add_argument("--samples", default=SAMPLES_PATH, help=f"samples file to add to (default {SAMPLES_PATH})")
    ap.add_argument("--train", action="store_true", help="train the model straight after importing")
    args = ap.parse_args()
    if not args.folder and not args.csv:
        ap.error("give a dataset folder or --csv FILE")
    if args.csv and not os.path.isfile(args.csv):
        sys.exit(f"File not found: {args.csv}\nCheck the path (keep it in quotes).")
    if args.folder and not args.csv and not os.path.isdir(args.folder):
        sys.exit(f"Folder not found: {args.folder}\n"
                 "Check the path (keep it in quotes). It must be the folder that holds A, B, C ... "
                 "If the dataset is still a .zip file, extract it first.")

    os.makedirs(os.path.dirname(os.path.abspath(args.samples)), exist_ok=True)
    backup(args.samples)
    store = SampleStore(args.samples)
    print(f"Adding samples to: {os.path.abspath(args.samples)}")
    if args.csv:
        added = import_csv(args.csv, store, args.max_per_sign)
    else:
        added = import_images(args.folder, store, args.max_per_sign, not args.no_flip, args.min_confidence)
    print(f"\nAdded {sum(added.values())} samples for {len(added)} signs.")

    if args.train:
        labels, landmarks = store.load()
        print(f"Training on {len(labels)} samples ...")
        result = CustomClassifier().train(labels, landmarks)
        print(f"Test accuracy: {result['accuracy']:.1%}  ({len(result['labels'])} signs)")
        weak = sorted(result["per_sign"].items(), key=lambda kv: kv[1])[:5]
        print("Weakest signs: " + ", ".join(f"{s} {a:.0%}" for s, a in weak))
        if result["skipped"]:
            print(f"Not trained (fewer than {CustomClassifier.MIN_PER_LABEL} samples): {', '.join(result['skipped'])}")
    else:
        print("Now open the app, go to the Train tab and press Train.")


if __name__ == "__main__":
    main()
