"""Tests for Import dataset (Train tab). Run:  python tests/test_dataset_import.py   (or pytest)

The Hugging Face download is replaced by a small fake dataset in the same layout, so no internet is needed.
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def check(cond, text):
    print(("  PASS  " if cond else "  FAIL  ") + text)
    assert cond, text


def fake_psl(folder, rng):
    """Same layout as Bakhtyar12/Pakistani-Sign-Language: data/<sign>/<clip>/0..29.npy, 225 values a frame."""
    import sign_engine as se

    def frame(lh, rh):
        pose = np.zeros((33, 3), np.float32)
        pose[:, 0] = rng.uniform(-0.3, 0.3, 33)
        pose[:, 1] = rng.uniform(-0.1, 0.6, 33)
        pose[0] = 0
        pose[15], pose[16] = [-0.15, 0.35, 0], [0.15, 0.35, 0]
        parts = [np.zeros(63, np.float32) if h is None else (h - h[0]).reshape(-1) for h in (lh, rh)]
        return np.concatenate(parts + [pose.reshape(-1)])

    signs = {"alif": ("one", [0.5, 1, 1, 1, 1]), "bay": ("one", [1, 0, 0, 0, 0]),
             "shukriya": ("two", [1, 0, 0, 0, 0]), "گھر": ("one", [0, 0, 1, 1, 1])}
    for name, (kind, c) in signs.items():
        for clip in range(4):
            d = os.path.join(folder, "data", name, str(clip))
            os.makedirs(d, exist_ok=True)
            for i in range(30):
                if kind == "one":
                    f = frame(None, se.synthesize_hand(c, 0.2, scale=0.3, rng=rng))
                else:
                    p = se.synthesize_two_hands(c, c, gap=0.3, scale=0.3, rng=rng)
                    f = frame(p[:21], p[21:])
                np.save(os.path.join(d, f"{i}.npy"), f)


def run(dlg, app, timeout=60):
    dlg.start()
    t = time.time()
    while dlg._running and time.time() - t < timeout:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()


def test_import_in_app():
    print("Import dataset inside the app")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    import sign_engine as se
    import dataset_import
    import download_psl_dataset as psl

    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    dataset_import.DATASETS_DIR = os.path.join(tmp, "datasets")
    downloads = []

    def fake_download(repo, folder, log=print, cancelled=None, patterns=None):
        downloads.append(repo)
        if not os.path.isdir(folder):
            if repo.startswith("Bakhtyar12"):
                fake_psl(folder, rng)
            else:
                for letter, c in (("A", [0.5, 1, 1, 1, 1]), ("B", [1, 0, 0, 0, 0]), ("J", [1, 1, 1, 1, 0])):
                    os.makedirs(os.path.join(folder, letter))
                    for i in range(15):
                        pts = se.synthesize_hand(c, 0.2, rng=rng)
                        with open(os.path.join(folder, letter, f"{i}.json"), "w") as fh:
                            json.dump([{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in pts], fh)
        log("(fake download)")
        return folder
    psl.download = fake_download

    store = se.SampleStore(os.path.join(tmp, "samples.csv"))
    store.add("A", se.synthesize_hand([0.5, 1, 1, 1, 1], 0.2, rng=rng))   # an existing recording
    dlg = dataset_import.DatasetImportDialog(store)
    dlg.show()
    dlg.dataset_combo.setCurrentIndex(dlg.dataset_combo.findData("psl"))
    dlg.max_spin.setValue(20)   # fake data has 24 frames a sign: the cap must apply
    run(dlg, app)
    info = dlg.result_info
    check(info is not None, f"PSL import finished ({dlg.log_box.toPlainText().splitlines()[-1] if dlg.log_box.toPlainText() else ''})")
    counts = store.counts()
    check(counts.get("PSL ALIF") == 20 and counts.get("PSL BAY") == 20, f"PSL signs added, capped at 20 each: {dict(counts)}")
    check(counts.get("PSL گھر") == 20, "Urdu-named sign saved and read back (UTF-8)")
    check(store.hand_counts()["PSL SHUKRIYA"][2] == 20, "two-hand sign kept both hands")
    check(counts.get("A") == 1, "your own recordings are kept")
    check(os.path.exists(os.path.join(tmp, "imported", "psl.csv")), "saved separately as imported/psl.csv")
    with open(store.path, encoding="utf-8") as fh:
        check(sum(1 for _ in fh) == 2, "samples.csv (your recordings) unchanged")
    check(info["train"] is True, "training requested after import")

    run(dlg, app)       # import again: replaces, no duplicates
    check(store.counts().get("PSL ALIF") == 20, "importing again replaces instead of duplicating")

    dlg.dataset_combo.setCurrentIndex(dlg.dataset_combo.findData("asl"))
    run(dlg, app)
    counts = store.counts()
    check(counts.get("B") == 15 and counts.get("A") == 16, f"ASL letters imported, your own A kept: A {counts.get('A')}, B {counts.get('B')}")
    check(set(store.imports()) == {"psl", "asl"} and counts.get("PSL ALIF") == 20, f"both imports kept side by side: {store.imports()}")
    store.remove_import("asl")
    check(store.counts().get("A") == 1 and "B" not in store.counts(), "removing an import leaves your recordings")
    store.delete("PSL BAY")
    check("PSL BAY" not in store.counts(), "deleting a sign in the Train tab also removes it from imports")
    check("J" not in counts, "J skipped (needs movement)")
    check(downloads[0] == "Bakhtyar12/Pakistani-Sign-Language" and downloads[-1] == "sid220/asl-now-fingerspelling",
          "right Hugging Face datasets requested")
    dlg.close()


def test_retry_on_429():
    print("Hugging Face rate limit (429)")
    import download_psl_dataset as psl
    import time as _t
    calls, logs = [], []
    real_sleep = _t.sleep
    _t.sleep = lambda s: None
    try:
        def fake(*a, **k):
            calls.append(1)
            if len(calls) < 3:
                raise RuntimeError("429 Client Error: Too Many Requests")
        psl.download_with_retry(fake, "x/y", "/tmp/x", log=logs.append)
    finally:
        _t.sleep = real_sleep
    check(len(calls) == 3 and len(logs) == 2, "waits and continues after 429, telling the user")


if __name__ == "__main__":
    test_import_in_app()
    test_retry_on_429()
    print("\nAll dataset import tests passed.")
