"""
Build the standard model that ships with the app, so end users never have to train.

1. Ask several people (different hands, skin tones, lighting) to record signs in the app's
   Train tab. Each person then copies their  data/samples.csv  and renames it after
   themselves, e.g.  signers/ali.csv,  signers/sara.csv  ...
2. Put all those files in one folder (default: signers/).
3. Run:   python build_standard_model.py            (or:  python build_standard_model.py myfolder)

The script trains one model on everyone's samples and saves it as
models/general_model.joblib. The installer build then includes it automatically.

It also prints a "new signer" test: for each person, a model trained on everyone else is
tested on that person's samples. That is the accuracy a brand-new user can expect.
"""
from __future__ import annotations

import glob
import os
import sys
from collections import Counter

import numpy as np

import sign_engine as se


def load_folder(folder: str):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    people = {}
    for path in files:
        labels, landmarks = se.SampleStore(path).load()
        if labels:
            people[os.path.splitext(os.path.basename(path))[0]] = (list(labels), list(landmarks))
    return people


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "signers"
    if not os.path.isdir(folder):
        sys.exit(f"Folder not found: {folder}\nPut one samples CSV per person in it (see the top of this file).")
    people = load_folder(folder)
    if not people:
        sys.exit(f"No samples found in {folder}/*.csv")

    all_labels = [l for labels, _ in people.values() for l in labels]
    all_landmarks = [lm for _, lms in people.values() for lm in lms]
    print(f"Signers: {len(people)}  ({', '.join(people)})")
    print(f"Samples: {len(all_labels)}  Signs: {len(set(all_labels))}")
    for sign, count in sorted(Counter(all_labels).items()):
        print(f"  {sign:<12} {count}")

    # "New signer" test: leave one person out each time.
    if len(people) >= 2:
        print("\nNew-signer test (trained on everyone else, tested on this person):")
        scores = []
        for name, (labels, landmarks) in people.items():
            others_l = [l for n, (ls, _) in people.items() if n != name for l in ls]
            others_m = [m for n, (_, ms) in people.items() if n != name for m in ms]
            temp = se.CustomClassifier(path=os.path.join(se.MODEL_DIR, "_temp_eval.joblib"))
            temp.train(others_l, others_m)
            known = [i for i, l in enumerate(labels) if l in temp.labels]
            if not known:
                continue
            correct = sum(temp.predict(landmarks[i])[0] == labels[i] for i in known)
            scores.append(correct / len(known))
            print(f"  {name:<16} {correct / len(known):.1%}  ({len(known)} samples)")
            temp.delete()
        if scores:
            print(f"  Average for a new user: {np.mean(scores):.1%}")

    os.makedirs(se.BUNDLED_MODEL_DIR, exist_ok=True)
    model = se.CustomClassifier(path=se.GENERAL_MODEL_PATH)
    result = model.train(all_labels, all_landmarks)
    print(f"\nStandard model saved: {se.GENERAL_MODEL_PATH}")
    print(f"Test accuracy (mixed signers): {result['accuracy']:.1%}  Signs: {', '.join(result['labels'])}")
    if result["skipped"]:
        print(f"Skipped (fewer than {se.CustomClassifier.MIN_PER_LABEL} samples): {', '.join(result['skipped'])}")


if __name__ == "__main__":
    main()
