"""Live accuracy test with the webcam: makes a CSV of every try and a summary per sign.

For each sign the window shows the target. Make the sign, press SPACE, hold it still for
about 1.5 seconds; the script records what the model says. Then lower your hand, and repeat.
After the set number of tries it moves to the next sign.

    python live_test.py                      # standard model, 10 tries per sign, all its signs
    python live_test.py --model personal     # your own trained model (Train tab)
    python live_test.py --tries 5 --signs A B C HELLO

Keys:  SPACE = record this try   S = skip this sign   Q = stop and save

Results (saved in output/live_test/):
    live_test_<date>.csv          one row per try: sign, try, predicted, confidence, correct
    live_test_<date>_summary.csv  one row per sign: correct out of tries, accuracy; overall at the end
"""
import argparse
import csv
import datetime
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np

import sign_engine as se

HOLD_SECONDS = 1.5          # how long predictions are collected for one try
WINDOW = "Live accuracy test  (SPACE = record, S = skip sign, Q = quit)"


def put(img, text, y, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_hand(img, landmarks, color=(0, 140, 255)):
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in landmarks]
    for a, b in se.HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(img, p, 4, (255, 255, 255), -1)


def draw_hands(img, hands):
    """Draw every hand: first (left) hand orange, second hand blue."""
    for i, hand in enumerate(se.order_hands(hands)):
        draw_hand(img, hand.landmarks, (0, 140, 255) if i == 0 else (255, 140, 40))


def main() -> None:
    ap = argparse.ArgumentParser(description="Live webcam accuracy test that saves CSV results.")
    ap.add_argument("--model", choices=["standard", "personal"], default="standard")
    ap.add_argument("--tries", type=int, default=10, help="tries per sign (default 10)")
    ap.add_argument("--signs", nargs="*", help="only these signs (default: every sign the model knows)")
    ap.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    ap.add_argument("--tester", default="", help="name of the person signing, saved in the CSV")
    args = ap.parse_args()

    path = se.GENERAL_MODEL_PATH if args.model == "standard" else se.CUSTOM_MODEL_PATH
    model = se.CustomClassifier(path=path)
    if not model.ready:
        sys.exit(f"No {args.model} model found at {path}. Train it first.")
    signs = [s.upper() for s in args.signs] if args.signs else list(model.labels)
    unknown = [s for s in signs if s not in model.labels]
    if unknown:
        sys.exit(f"The {args.model} model doesn't know: {', '.join(unknown)}")

    out_dir = os.path.join(se.OUTPUT_DIR, "live_test")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    tries_path = os.path.join(out_dir, f"live_test_{stamp}.csv")
    summary_path = os.path.join(out_dir, f"live_test_{stamp}_summary.csv")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Close the Sign Language app first, or try --camera 1.")
    tracker = se.HandTracker()
    rows = []
    stopped = False
    print(f"Testing {len(signs)} signs x {args.tries} tries with the {args.model} model. Look at the camera window.")

    for sign in signs:
        if stopped:
            break
        done = 0
        while done < args.tries:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)                       # mirror, like the app
            hands = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw_hands(frame, hands)
            put(frame, f"Make:  {sign}", 50, 1.4, (0, 165, 255), 3)
            put(frame, f"Try {done + 1} of {args.tries}   (sign {signs.index(sign) + 1} of {len(signs)})", 90)
            found = {0: "No hand", 1: "One hand found", 2: "Both hands found"}[min(len(hands), 2)]
            put(frame, found, 125, 0.7, (80, 210, 140) if hands else (90, 90, 240))
            put(frame, "SPACE = record   S = skip sign   Q = quit", frame.shape[0] - 20, 0.6)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                stopped = True
                break
            if key == ord("s"):
                break
            if key != ord(" "):
                continue

            # collect predictions while the sign is held
            votes, confs, end = Counter(), {}, time.time() + HOLD_SECONDS
            while time.time() < end:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                hands = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if hands:
                    h, w = frame.shape[:2]
                    # both hands in one array, true proportions: the same input the app uses
                    label, conf = model.predict(se.aspect_correct(se.pack_observations(hands), w, h))
                    votes[label] += 1
                    confs.setdefault(label, []).append(conf)
                    draw_hands(frame, hands)
                put(frame, f"Hold {sign} still...", 50, 1.2, (0, 165, 255), 3)
                cv2.imshow(WINDOW, frame)
                cv2.waitKey(1)
            if votes:
                predicted = votes.most_common(1)[0][0]
                conf = float(np.mean(confs[predicted]))
            else:
                predicted, conf = "(no hand)", 0.0
            correct = predicted == sign
            done += 1
            rows.append({"date_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                         "tester": args.tester, "model": args.model, "sign": sign, "try": done,
                         "predicted": predicted, "confidence": f"{conf:.2f}", "correct": int(correct)})
            print(f"  {sign:<8} try {done:>2}: {predicted:<10} {conf:4.0%}  {'OK' if correct else 'WRONG'}")

            # show the result briefly
            ok, frame = cap.read()
            if ok:
                frame = cv2.flip(frame, 1)
                put(frame, f"{'CORRECT' if correct else 'WRONG'}: {predicted}", 50, 1.4,
                    (80, 210, 140) if correct else (90, 90, 240), 3)
                put(frame, "Lower your hand, then make the sign again", 90)
                cv2.imshow(WINDOW, frame)
                cv2.waitKey(700)

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    if not rows:
        sys.exit("No tries recorded; nothing saved.")

    with open(tries_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per_sign = {}
    for r in rows:
        c, n = per_sign.get(r["sign"], (0, 0))
        per_sign[r["sign"]] = (c + r["correct"], n + 1)
    total_c = sum(c for c, _ in per_sign.values())
    total_n = sum(n for _, n in per_sign.values())
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sign", "correct", "tries", "accuracy", "most_common_mistake"])
        for sign, (c, n) in per_sign.items():
            wrong = Counter(r["predicted"] for r in rows if r["sign"] == sign and not r["correct"])
            w.writerow([sign, c, n, f"{c / n:.0%}", wrong.most_common(1)[0][0] if wrong else ""])
        w.writerow(["OVERALL", total_c, total_n, f"{total_c / total_n:.1%}", ""])

    print(f"\nOverall live accuracy: {total_c}/{total_n} = {total_c / total_n:.1%}")
    print("Per sign: " + ", ".join(f"{s} {c}/{n}" for s, (c, n) in per_sign.items()))
    print(f"Saved:\n  {tries_path}\n  {summary_path}")


if __name__ == "__main__":
    main()
