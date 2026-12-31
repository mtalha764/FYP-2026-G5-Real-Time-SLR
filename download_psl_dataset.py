"""
Download the Pakistan Sign Language (PSL) dataset from Hugging Face and turn it into a samples CSV
the app can import.

Dataset: Bakhtyar12/Pakistani-Sign-Language (MIT licence). Each sample is a short VIDEO clip stored
as 30 frames of MediaPipe landmarks (225 numbers a frame: left hand 63, right hand 63, upper-body
pose 99), in folders  data/<sign>/<clip>/0.npy ... 29.npy.

The app recognises still poses, so this script takes a few frames from the middle of each clip
(where the sign is usually held) and saves each as one sample, with one or both hands, exactly
like a recording from the Train tab. Sign names get a "PSL " prefix, so they never mix with the
ASL letters already in the app (e.g. PSL ALIF, PSL SHUKRIYA).

Steps (in the project folder, inside the virtual environment):
    pip install huggingface_hub
    python download_psl_dataset.py --check          # look at the data first: layout + signs
    python download_psl_dataset.py                  # writes psl_samples.csv
    python import_dataset.py --csv psl_samples.csv --max-per-sign 300 --train

Options:
    --frames 10-20   which frames of each 30-frame clip to use (default 10-20, every 2nd)
    --order          order of the three blocks in each frame (default: detected automatically)
    --swap-hands     use if two-hand signs look mirrored (left/right blocks the other way round)
    --aspect 4:3     camera width:height used for recording (restores true hand shape)
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

import sign_engine as se

BLOCKS = {"lh": 63, "rh": 63, "pose": 99}
ORDERS = [("lh", "rh", "pose"), ("pose", "lh", "rh"), ("rh", "lh", "pose"), ("pose", "rh", "lh")]
POSE_LEFT_WRIST, POSE_RIGHT_WRIST = 15, 16


def split_frame(frame: np.ndarray, order) -> dict:
    out, i = {}, 0
    for name in order:
        n = BLOCKS[name]
        out[name] = frame[i:i + n].reshape(-1, 3)
        i += n
    return out


def present(points: np.ndarray) -> bool:
    """MediaPipe tools write zeros for a hand that wasn't found."""
    return bool(np.isfinite(points).all() and np.abs(points).sum() > 1e-6 and points[:, :2].std() > 1e-4)


def detect_order(frames: list) -> tuple:
    """Pick the block order whose pose block looks like a body (33 points spread wide) and whose
    hand blocks look like hands (21 points, close together). Uses many frames for a stable vote."""
    scores = Counter()
    for f in frames:
        for order in ORDERS:
            b = split_frame(f, order)
            pose, hands = b["pose"], [b["lh"], b["rh"]]
            if not present(pose):
                continue
            pose_spread = np.ptp(pose[:, :2], axis=0).max()
            hand_spread = max((np.ptp(h[:, :2], axis=0).max() for h in hands if present(h)), default=0)
            if hand_spread and pose_spread > 1.5 * hand_spread:
                scores[order] += 1
    return scores.most_common(1)[0][0] if scores else ORDERS[0]


def place_hand(hand: np.ndarray, pose: np.ndarray, wrist_index: int) -> np.ndarray:
    """If the hand was saved relative to its own wrist (wrist at 0,0,0), move it to where the body's
    wrist is, so the distance between the two hands is kept."""
    if np.abs(hand[0]).sum() < 1e-6 and present(pose):
        return hand + np.array([pose[wrist_index, 0], pose[wrist_index, 1], 0.0], np.float32)
    return hand


def sign_name(folder: str):
    words = re.sub(r"[_\-]+", " ", folder).strip()
    try:
        return se.clean_sign_name(f"PSL {words}"[:24])
    except ValueError:
        return None


def download_with_retry(snapshot_download, repo: str, folder: str, attempts: int = 8, log=print, cancelled=None,
                        patterns=("*.npy", "*.md")) -> None:
    """Hugging Face limits how fast files can be downloaded (error 429), especially without signing in.
    Wait and try again; files already downloaded are kept, so each try continues where the last stopped."""
    import time
    wait = 60
    for attempt in range(1, attempts + 1):
        try:
            snapshot_download(repo, repo_type="dataset", local_dir=folder, allow_patterns=list(patterns),
                              max_workers=2)
            return
        except Exception as exc:
            text = str(exc)
            if "429" not in text and "Too Many Requests" not in text:
                raise
            if attempt == attempts:
                raise RuntimeError("Hugging Face is still limiting downloads. Sign in to Hugging Face and try again: "
                                   "it continues where it stopped.") from exc
            log(f"Hugging Face says: too many requests. Waiting {wait} s, then continuing "
                f"(try {attempt + 1} of {attempts}). Signing in to Hugging Face avoids most of these waits.")
            for _ in range(wait):
                if cancelled and cancelled():
                    raise RuntimeError("Cancelled.")
                time.sleep(1)
            wait = min(wait * 2, 600)


def download(repo: str, folder: str, log=print, cancelled=None, patterns=("*.npy", "*.md")) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise RuntimeError("The Hugging Face downloader is missing. Run:  pip install huggingface_hub")
    log(f"Downloading {repo} ... (first time only; a stopped download continues where it left off)")
    download_with_retry(snapshot_download, repo, folder, log=log, cancelled=cancelled, patterns=patterns)
    return folder


def find_clips(folder: str):
    clips = defaultdict(list)   # sign folder -> [clip folder]
    for f in glob.glob(os.path.join(folder, "**", "0.npy"), recursive=True):
        clip = os.path.dirname(f)
        clips[os.path.basename(os.path.dirname(clip))].append(clip)
    return clips


def convert(folder: str, frames: str = "10-20", step: int = 2, order=None, swap_hands: bool = False,
            aspect: str = "4:3", log=print, progress=None, cancelled=None):
    """Turn the downloaded clips into app samples.
    Returns (samples [(label, landmarks)], kept {(label, hands): count}, skipped folder names, block order)."""
    clips = find_clips(folder)
    if not clips:
        raise RuntimeError(f"No PSL clips (<sign>/<clip>/0.npy) found in {folder}")
    lo, hi = (int(v) for v in frames.split("-"))
    frame_ids = list(range(lo, hi + 1, max(step, 1)))

    def load(clip, i):
        p = os.path.join(clip, f"{i}.npy")
        if not os.path.exists(p):
            return None
        a = np.load(p).astype(np.float32).reshape(-1)
        return a if a.size == 225 else None

    probe = [a for c in [c for cs in clips.values() for c in cs[:3]][:60] for i in frame_ids if (a := load(c, i)) is not None]
    order = tuple(order) if order else detect_order(probe)
    left, right = ("rh", "lh") if swap_hands else ("lh", "rh")
    log(f"{len(clips)} signs, {sum(map(len, clips.values()))} clips. Block order: {', '.join(order)}")

    w, h = (float(v) for v in aspect.split(":"))
    out, kept, skipped_names = [], Counter(), []
    for n, (folder_name, sign_clips) in enumerate(sorted(clips.items()), 1):
        if cancelled and cancelled():
            raise RuntimeError("Cancelled.")
        if progress:
            progress(n, len(clips), folder_name)
        label = sign_name(folder_name)
        if label is None:
            skipped_names.append(folder_name)
            continue
        samples = []
        for clip in sign_clips:
            for i in frame_ids:
                a = load(clip, i)
                if a is None:
                    continue
                b = split_frame(a, order)
                hands = [place_hand(b[left], b["pose"], POSE_LEFT_WRIST) if present(b[left]) else None,
                         place_hand(b[right], b["pose"], POSE_RIGHT_WRIST) if present(b[right]) else None]
                hands = [x for x in hands if x is not None]
                if hands:
                    hands.sort(key=lambda p: p[0, 0])           # left one in the picture first, as the app does
                    samples.append(se.aspect_correct(se.pack_hands(hands), w, h))
        if not samples:
            continue
        # like recording in the app: keep only frames with this sign's usual number of hands
        usual = Counter(se.hand_count(s) for s in samples).most_common(1)[0][0]
        for s in samples:
            if se.hand_count(s) == usual:
                out.append((label, s))
                kept[(label, usual)] += 1
    return out, kept, skipped_names, order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Bakhtyar12/Pakistani-Sign-Language")
    ap.add_argument("--folder", help="use an already downloaded copy instead of downloading")
    ap.add_argument("--frames", default="10-20")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--order", help="e.g. lh,rh,pose")
    ap.add_argument("--swap-hands", action="store_true")
    ap.add_argument("--aspect", default="4:3")
    ap.add_argument("--out", default="psl_samples.csv")
    ap.add_argument("--check", action="store_true", help="only describe the data, write nothing")
    args = ap.parse_args()

    folder = args.folder or os.path.join("datasets", args.repo.replace("/", "__"))
    try:
        if not args.folder:
            download(args.repo, folder)
        samples, kept, skipped_names, _ = convert(folder, args.frames, args.step,
                                                  args.order.split(",") if args.order else None,
                                                  args.swap_hands, args.aspect)
    except RuntimeError as exc:
        sys.exit(str(exc))
    rows = [[label] + [f"{v:.5f}" for v in (s[:21] if se.hand_count(s) == 1 else s).reshape(-1)] for label, s in samples]

    print(f"\n{'Sign':<26}{'Hands':>6}{'Samples':>9}")
    for (label, n), c in sorted(kept.items()):
        print(f"{label:<26}{n:>6}{c:>9}")
    if skipped_names:
        print(f"\nSkipped {len(skipped_names)} sign(s) whose names can't be used as sign names: "
              f"{', '.join(skipped_names[:10])}{' ...' if len(skipped_names) > 10 else ''}")
    if args.check:
        print("\n(--check: nothing written)")
        return
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["label"] + [f"{a}{i}" for i in range(42) for a in "xyz"])
        out.writerows(rows)
    print(f"\nWrote {len(rows)} samples to {args.out}")
    print(f"Next:  python import_dataset.py --csv {args.out} --max-per-sign 300 --train")


if __name__ == "__main__":
    main()
