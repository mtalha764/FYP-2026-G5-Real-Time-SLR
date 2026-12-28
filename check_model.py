"""Cross-check the trained model on pictures it has NEVER seen.

Works with the Kaggle "asl_alphabet_test" folder (files named A_test.jpg, B_test.jpg ...)
or any folder with one sub-folder of pictures per sign (A/, B/, HELLO/ ...).

    python check_model.py "$HOME\\Downloads\\asl_alphabet_test\\asl_alphabet_test"

Prints, for every picture: the true sign, what the model says and its confidence,
then the overall accuracy. Nothing is changed or saved.
"""
import os
import sys

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from import_dataset import IMAGE_TYPES, sign_for_folder
from sign_engine import CustomClassifier, aspect_correct, ensure_hand_model, pack_mediapipe_result


def pictures(root):
    """Yield (true sign, picture path)."""
    for entry in sorted(os.listdir(root)):
        path = os.path.join(root, entry)
        if os.path.isdir(path):
            sign, _ = sign_for_folder(entry)
            if sign:
                for f in sorted(os.listdir(path)):
                    if f.lower().endswith(IMAGE_TYPES):
                        yield sign, os.path.join(path, f)
        elif entry.lower().endswith(IMAGE_TYPES):
            # Kaggle test set: "A_test.jpg", "space_test.jpg"
            sign, _ = sign_for_folder(os.path.splitext(entry)[0].split("_")[0])
            if sign:
                yield sign, path


def main():
    if len(sys.argv) < 2:
        sys.exit('Usage: python check_model.py "FOLDER WITH TEST PICTURES"')
    model = CustomClassifier()
    if not model.ready:
        sys.exit("No trained model found. Train first (Train tab, or import_dataset.py --train).")
    print(f"Model: {len(model.labels)} signs, test accuracy when trained: {model.accuracy:.1%}\n")

    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_hand_model(print)),
        running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.5))

    right = total = no_hand = 0
    wrong = []
    print(f"{'Picture':<22}{'True':<9}{'Model says':<12}Confidence")
    for sign, path in pictures(sys.argv[1]):
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.flip(img, 1)  # same mirroring as the app and the import
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                            data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        name = os.path.basename(path)[:20]
        if not result.hand_landmarks:
            no_hand += 1
            print(f"{name:<22}{sign:<9}{'(no hand found)':<12}")
            continue
        h, w = img.shape[:2]
        pts = aspect_correct(pack_mediapipe_result(result), w, h)   # one or both hands, like the app
        guess, conf = model.predict(pts)
        total += 1
        ok = guess == sign
        right += ok
        if not ok:
            wrong.append(f"{sign}->{guess}")
        print(f"{name:<22}{sign:<9}{guess:<12}{conf:5.0%}  {'OK' if ok else 'WRONG'}")
    landmarker.close()

    print(f"\nCorrect: {right} of {total} pictures with a hand  =  {right / max(total, 1):.1%}")
    if no_hand:
        print(f"No hand found in {no_hand} picture(s) (not counted).")
    if wrong:
        print("Mistakes: " + ", ".join(wrong))


if __name__ == "__main__":
    main()
