"""Tests for two-hand support. Run from the project folder:   python tests/test_two_hands.py

Uses simulated hands (no camera, no MediaPipe needed). Checks that:
  1. old one-hand samples.csv files still load, and one- and two-hand rows can be mixed
  2. a model learns one-hand letters AND two-hand word signs together
  3. a one-hand letter (B) and a two-hand sign made of the same hand shape (BOOK) are told apart
  4. mirrored (other-hand) two-hand signs are still recognised
  5. a model trained before two-hand support (feature version 2) still works for letters
  6. the live video code handles 0, 1 and 2 hands
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sign_engine as se  # noqa: E402

RNG = np.random.default_rng(1)
TMP = tempfile.mkdtemp()

# one-hand letters: (thumb, index, middle, ring, pinky) curls, spread  (same shapes as the demo mode)
LETTERS = {"A": ([0.5, 1, 1, 1, 1], 0.2), "B": ([1, 0, 0, 0, 0], 0.2), "L": ([0, 0, 1, 1, 1], 0.2),
           "Y": ([0, 1, 1, 1, 0], 0.5), "V": ([1, 0, 0, 1, 1], 0.9), "I": ([1, 1, 1, 1, 0], 0.2)}
FLAT, FIST, CURVED = [1, 0, 0, 0, 0], [0.5, 1, 1, 1, 1], [0.6, 0.5, 0.5, 0.5, 0.5]
# two-hand word signs (simplified still poses): first hand, second hand, gap between wrists, height
WORDS = {"BOOK": (FLAT, FLAT, 0.30, 0.0),       # two flat hands side by side
         "MORE": (CURVED, CURVED, 0.16, 0.0),   # two curved hands, fingertips touching
         "HELP": (FIST, FLAT, 0.05, 0.22)}      # fist resting above a flat hand


def letter(name, rng=RNG):
    curls, spread = LETTERS[name]
    return se.synthesize_hand(curls, spread, rotation=rng.uniform(-0.25, 0.25), scale=rng.uniform(0.75, 1.15),
                              center=(rng.uniform(0.35, 0.65), rng.uniform(0.5, 0.7)), noise=0.005, rng=rng)


def word(name, rng=RNG):
    a, b, gap, height = WORDS[name]
    return se.synthesize_two_hands(a, b, gap=gap * rng.uniform(0.85, 1.15), height=height,
                                   tilt=rng.uniform(-0.15, 0.15), scale=rng.uniform(0.7, 1.0),
                                   center=(rng.uniform(0.4, 0.6), rng.uniform(0.55, 0.7)), noise=0.005, rng=rng)


def check(cond, text):
    print(("  PASS  " if cond else "  FAIL  ") + text)
    assert cond, text   # pytest shows the failing check; run as a script it stops here too


def test_store():
    print("1. Sample file: old format + two-hand rows")
    path = os.path.join(TMP, "samples.csv")
    with open(path, "w") as f:  # an old file written before two-hand support (64 columns)
        f.write("label," + ",".join(f"{a}{i}" for i in range(21) for a in "xyz") + "\n")
        for _ in range(3):
            f.write("A," + ",".join(f"{v:.5f}" for v in letter("A").reshape(-1)) + "\n")
    store = se.SampleStore(path)
    store.add("BOOK", word("BOOK"))
    store.add("B", se.pack_hands([letter("B")]))
    labels, lms = store.load()
    check(labels == ["A", "A", "A", "BOOK", "B"], f"labels load in order: {labels}")
    check(lms.shape == (5, 42, 3), f"packed array shape {lms.shape}")
    check([se.hand_count(x) for x in lms] == [1, 1, 1, 2, 1], "hand counts 1,1,1,2,1")
    with open(path) as f:
        lengths = [len(line.strip().split(",")) for line in f][1:]
    check(lengths == [64, 64, 64, 127, 64], f"one-hand rows stay 64 columns, two-hand rows 127: {lengths}")
    store.delete("A")
    labels, lms = store.load()
    check(labels == ["BOOK", "B"] and se.hand_count(lms[0]) == 2, "deleting one sign keeps the two-hand rows intact")
    check(store.hand_counts()["BOOK"][2] == 1, "hand_counts() reports BOOK as a two-hand sign")


_MODEL = []   # the model trained in test_model, reused by test_video_worker


def trained_model():
    if not _MODEL:
        test_model()
    return _MODEL[0]


def test_model():
    print("2-4. Training on letters + two-hand words")
    labels, samples = [], []
    for name in LETTERS:
        for _ in range(60):
            labels.append(name); samples.append(se.pack_hands([letter(name)]))
    for name in WORDS:
        for _ in range(60):
            labels.append(name); samples.append(word(name))
    model = se.CustomClassifier(path=os.path.join(TMP, "model.joblib"))
    result = model.train(labels, np.stack(samples))
    check(model.two_hand and model.features == 3, "new model uses feature version 3 (two hands)")
    check(sorted(result["two_hand_signs"]) == sorted(WORDS), f"two-hand signs found: {result['two_hand_signs']}")
    print(f"        held-out test accuracy while training: {result['accuracy']:.1%}")

    rng = np.random.default_rng(99)  # brand-new samples the model has never seen
    per = {}
    for name in list(LETTERS) + list(WORDS):
        ok = 0
        for _ in range(40):
            x = se.pack_hands([letter(name, rng)]) if name in LETTERS else word(name, rng)
            ok += model.predict(x)[0] == name
        per[name] = ok / 40
    print("        accuracy on new samples: " + ", ".join(f"{k} {v:.0%}" for k, v in per.items()))
    check(min(per.values()) >= 0.9, "every sign >= 90% on new samples")
    check(per["B"] >= 0.9 and per["BOOK"] >= 0.9, "one-hand B and two-hand BOOK (same hand shape) are told apart")

    mirrored = np.mean([model.predict(se.mirror_landmarks(word(n, rng)))[0] == n for n in WORDS for _ in range(30)])
    check(mirrored >= 0.9, f"mirrored two-hand signs still recognised: {mirrored:.0%}")
    one = np.mean([model.predict(letter(n, rng))[0] == n for n in LETTERS for _ in range(20)])
    check(one >= 0.9, f"a plain (21, 3) one-hand array also works: {one:.0%}")
    _MODEL[:] = [model]


def test_old_model():
    print("5. Model trained before two-hand support (feature version 2)")
    import joblib
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = [], []
    for name in LETTERS:
        for _ in range(50):
            X.append(se.extract_feature_vector(letter(name))); y.append(name)
    old = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800, random_state=42))
    old.fit(np.array(X), np.array(y))
    path = os.path.join(TMP, "old_model.joblib")
    joblib.dump({"model": old, "labels": sorted(LETTERS), "accuracy": 0.9, "features": 2}, path)
    m = se.CustomClassifier(path=path)
    check(m.ready and m.features == 2 and not m.two_hand, "old model still loads (not thrown away)")
    check(m.needs_retrain, "old model is marked: train again to add two-hand signs")
    rng = np.random.default_rng(5)
    acc = np.mean([m.predict(se.pack_hands([letter(n, rng)]))[0] == n for n in LETTERS for _ in range(20)])
    check(acc >= 0.9, f"old model still recognises letters from the new packed input: {acc:.0%}")
    lbl, _ = m.predict(word("BOOK", rng))
    check(lbl in LETTERS, f"old model given two hands uses the first hand only (said {lbl}), no crash")
    r = se.Recognizer(); r.custom = m; r.use_custom = True
    check("one hand only" in r.mode, f"status bar says so: '{r.mode}'")


def test_video_worker(model=None):   # default value: pytest won't look for a "model" fixture
    print("6. Live video code with 0, 1 and 2 hands")
    model = model or trained_model()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import gui_app
    rec = se.Recognizer(); rec.custom = model; rec.use_custom = True
    worker = gui_app.VideoWorker(0, rec, mirror=True)
    frame = np.zeros((720, 1280, 3), np.uint8)
    info = worker._analyse(frame.copy(), [])
    check(info["hand_count"] == 0 and info["label"] == "IDLE", "no hand: IDLE")
    rng = np.random.default_rng(3)

    def obs(lm, side):
        lm = lm.copy(); lm[:, 0] = 0.5 + (lm[:, 0] - 0.5) * (720 / 1280)   # square -> 16:9 picture
        return se.HandObservation(lm, side, 0.95)

    for _ in range(15):
        info = worker._analyse(frame.copy(), [obs(letter("L", rng), "Right")])
    check(info["hand_count"] == 1 and info["label"] == "L", f"one hand: {info['label']} ({info['handedness']})")
    worker.recognizer.smoother.reset()
    for _ in range(15):
        pair = word("BOOK", rng)
        hands = [obs(pair[21:], "Right"), obs(pair[:21], "Left")]   # given in the "wrong" order on purpose
        img = frame.copy()
        info = worker._analyse(img, hands)
    check(info["hand_count"] == 2 and info["label"] == "BOOK", f"two hands (any order): {info['label']}")
    check(info["handedness"] == "Left + Right", f"both hands reported: {info['handedness']}")
    check(info["landmarks"].shape == (42, 3), "the sample saved while recording holds both hands")
    check(img.any(), "both skeletons and the box were drawn")


if __name__ == "__main__":
    test_store()
    test_model()
    test_old_model()
    test_video_worker()
    print("\nAll two-hand tests passed.")
