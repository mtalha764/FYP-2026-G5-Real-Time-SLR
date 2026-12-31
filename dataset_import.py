"""
Import a sign dataset from Hugging Face inside the app (Train tab → Import dataset...).

Choose the dataset, press Start, and the app:
  1. downloads it (continues where it stopped; waits and retries if Hugging Face limits downloads),
  2. turns it into the same samples the Train tab records (one or both hands),
  3. saves them as their own file (data/imported/psl.csv): your recordings are never changed, and importing
     the same dataset again replaces only that file,
  4. trains the model, if ticked.

Developed by Muhammad Talha.
"""
from __future__ import annotations

import os
import random
import threading
from collections import Counter

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
                               QVBoxLayout)

import sign_engine as se

DATASETS = {
    "psl": {"name": "Pakistan Sign Language: alphabet and words (PSL)", "repo": "Bakhtyar12/Pakistani-Sign-Language",
            "licence": "MIT", "patterns": ("*.npy", "*.md"), "files": "*.npy"},
    "asl": {"name": "ASL fingerspelling letters", "repo": "sid220/asl-now-fingerspelling",
            "licence": "MIT", "patterns": ("*.json", "*.md"), "files": "*.json"},
}
DATASETS_DIR = os.path.join(se.DATA_DIR, "datasets")


def hf_user() -> str:
    """Hugging Face account name if signed in on this PC, else ''."""
    try:
        from huggingface_hub import get_token, whoami
        if not get_token():
            return ""
        return whoami().get("name", "") or "signed in"
    except Exception:
        return ""


def count_files(folder: str, ext: str) -> int:
    n = 0
    for _root, _dirs, files in os.walk(folder):
        n += sum(1 for f in files if f.endswith(ext))
    return n


class _Events(QObject):
    log = Signal(str)
    progress = Signal(int, int)
    finished = Signal(dict)
    failed = Signal(str)


class DatasetImportDialog(QDialog):
    def __init__(self, store: "se.SampleStore", parent=None):
        super().__init__(parent)
        self.store = store
        self.result_info = None
        self._cancel = False
        self._running = False
        self.setWindowTitle("Import a dataset from Hugging Face")
        self.resize(640, 560)

        lay = QVBoxLayout(self)
        intro = QLabel("Download a ready-made sign dataset and add it to your training samples. "
                       "It is kept separate from your own recordings, which are never changed.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        form = QFormLayout()
        self.dataset_combo = QComboBox()
        for key, d in DATASETS.items():
            self.dataset_combo.addItem(d["name"], key)
        self.dataset_combo.addItem("A dataset folder already on this PC...", "folder")
        self.dataset_combo.currentIndexChanged.connect(self._dataset_changed)
        form.addRow("Dataset", self.dataset_combo)
        self.source_label = QLabel()
        self.source_label.setObjectName("muted")
        self.source_label.setWordWrap(True)
        self.source_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("", self.source_label)

        hf_row = QHBoxLayout()
        self.hf_label = QLabel()
        self.hf_label.setWordWrap(True)
        self.hf_btn = QPushButton("🔑 Sign in to Hugging Face...")
        self.hf_btn.clicked.connect(self._sign_in)
        hf_row.addWidget(self.hf_label, 1)
        hf_row.addWidget(self.hf_btn)
        form.addRow("Hugging Face", hf_row)

        self.max_spin = QSpinBox()
        self.max_spin.setRange(20, 5000)
        self.max_spin.setValue(300)
        self.max_spin.setSuffix(" samples")
        form.addRow("Most per sign", self.max_spin)
        imp_row = QHBoxLayout()
        self.imports_combo = QComboBox()
        self.remove_btn = QPushButton("🗑 Remove")
        self.remove_btn.clicked.connect(self._remove_import)
        imp_row.addWidget(self.imports_combo, 1)
        imp_row.addWidget(self.remove_btn)
        form.addRow("Already imported", imp_row)
        self.train_chk = QCheckBox("Train the model when the import finishes")
        self.train_chk.setChecked(True)
        form.addRow("", self.train_chk)
        lay.addLayout(form)

        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.hide()
        lay.addWidget(self.bar)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setPlaceholderText("Progress appears here.")
        lay.addWidget(self.log_box, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.start_btn = QPushButton("⬇ Start import")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn = QPushButton("Close")
        self.cancel_btn.clicked.connect(self._cancel_or_close)
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.cancel_btn)
        lay.addLayout(buttons)

        self.events = _Events()
        self.events.log.connect(self._log)
        self.events.progress.connect(self._progress)
        self.events.finished.connect(self._finished)
        self.events.failed.connect(self._failed)
        self.file_timer = QTimer(self)
        self.file_timer.setInterval(3000)
        self.file_timer.timeout.connect(self._show_download_count)
        self.folder = ""
        self._dataset_changed()
        self._refresh_hf()
        self._refresh_imports()

    # ---------- options ----------
    def _dataset_changed(self) -> None:
        key = self.dataset_combo.currentData()
        if key == "folder":
            self.source_label.setText("Choose the folder when you press Start (a PSL folder with .npy clips, "
                                      "or an ASL folder with .json samples).")
        else:
            d = DATASETS[key]
            self.source_label.setText(f"huggingface.co/datasets/{d['repo']}  ·  licence: {d['licence']}  ·  "
                                      "please credit it in your report")

    def _refresh_hf(self) -> None:
        user = hf_user()
        if user:
            self.hf_label.setText(f"✓ Signed in as {user}")
            self.hf_btn.setText("Change account...")
        else:
            self.hf_label.setText("Not signed in. Downloads still work, but Hugging Face may slow them down (error 429).")

    def _sign_in(self) -> None:
        token, ok = QInputDialog.getText(
            self, "Sign in to Hugging Face",
            "Paste a Read token from huggingface.co → Settings → Access Tokens.\n"
            "It is saved by Hugging Face's own tools on this PC, not in SignLangAI.",
            QLineEdit.EchoMode.Password)
        if not ok or not token.strip():
            return
        try:
            from huggingface_hub import login
            login(token=token.strip(), add_to_git_credential=False)
        except Exception as exc:
            QMessageBox.warning(self, "Hugging Face", f"Sign-in failed: {exc}")
            return
        self._refresh_hf()

    def _refresh_imports(self) -> None:
        self.imports_combo.clear()
        for name, n in self.store.imports().items():
            self.imports_combo.addItem(f"{name}  ({n} samples)", name)
        has = self.imports_combo.count() > 0
        if not has:
            self.imports_combo.addItem("none yet", None)
        self.imports_combo.setEnabled(has)
        self.remove_btn.setEnabled(has and not self._running)

    def _remove_import(self) -> None:
        name = self.imports_combo.currentData()
        if not name:
            return
        if QMessageBox.question(self, "Import", f"Remove the imported dataset {name}? Your own recordings stay. "
                                "Train the model again afterwards.") == QMessageBox.StandardButton.Yes:
            self.store.remove_import(name)
            self.result_info = {"samples": 0, "signs": 0, "two_hand": [], "counts": {}, "train": False, "removed": name}
            self._log(f"Removed {name}.")
            self._refresh_imports()

    # ---------- running ----------
    def _log(self, text: str) -> None:
        self.log_box.appendPlainText(text)

    def _progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)

    def _show_download_count(self) -> None:
        d = DATASETS.get(self.dataset_combo.currentData())
        if d and self.folder and os.path.isdir(self.folder):
            n = count_files(self.folder, d["files"][1:])
            self.bar.setFormat(f"{n} files downloaded")

    def start(self) -> None:
        key = self.dataset_combo.currentData()
        if key == "folder":
            folder = QFileDialog.getExistingDirectory(self, "Choose the dataset folder")
            if not folder:
                return
            kind = "psl" if count_files(folder, ".npy") else "asl" if count_files(folder, ".json") else ""
            if not kind:
                QMessageBox.warning(self, "Import", "No PSL clips (.npy) or ASL samples (.json) found in that folder.")
                return
            self.folder, download = folder, False
        else:
            kind = key
            self.folder, download = os.path.join(DATASETS_DIR, DATASETS[key]["repo"].replace("/", "__")), True
        self._cancel, self._running = False, True
        self.start_btn.setEnabled(False)
        self.dataset_combo.setEnabled(False)
        self.cancel_btn.setText("Cancel")
        self.bar.show()
        self.bar.setRange(0, 0)
        self.bar.setFormat("%v / %m")
        self.log_box.clear()
        if download:
            self.file_timer.start()
        opts = dict(kind=kind, folder=self.folder, download=download, max_per_sign=self.max_spin.value(),
                    name=kind if download else f"{kind}_folder")
        self.remove_btn.setEnabled(False)
        threading.Thread(target=self._work, args=(opts,), daemon=True).start()

    def _work(self, o: dict) -> None:
        ev = self.events
        cancelled = lambda: self._cancel  # noqa: E731
        try:
            if o["kind"] == "psl":
                import download_psl_dataset as psl
                if o["download"]:
                    psl.download(DATASETS["psl"]["repo"], o["folder"], log=ev.log.emit, cancelled=cancelled)
                ev.log.emit("Download complete. Converting clips into samples...")
                samples, kept, skipped, _ = psl.convert(o["folder"], log=ev.log.emit, cancelled=cancelled,
                                                        progress=lambda n, t, _name: ev.progress.emit(n, t))
                if skipped:
                    ev.log.emit(f"Skipped {len(skipped)} sign(s) with names the app can't use: {', '.join(skipped[:8])}")
            else:
                import download_hf_dataset as asl
                import download_psl_dataset as psl
                from import_dataset import sign_for_folder
                if o["download"]:
                    psl.download(DATASETS["asl"]["repo"], o["folder"], log=ev.log.emit, cancelled=cancelled,
                                 patterns=DATASETS["asl"]["patterns"])
                ev.log.emit("Download complete. Converting samples...")
                raw = asl.convert_folder(o["folder"], progress=lambda n, t, _x: ev.progress.emit(n, t), cancelled=cancelled)
                samples, reasons = [], Counter()
                for label, pts in raw:
                    sign, reason = sign_for_folder(label)
                    if sign:
                        samples.append((sign, pts))
                    else:
                        reasons[f"{label} ({reason})"] += 1
                if reasons:
                    ev.log.emit("Skipped: " + ", ".join(sorted(reasons)))
            if self._cancel:
                raise RuntimeError("Cancelled.")
            if not samples:
                raise RuntimeError("The dataset gave no usable samples.")

            by_sign = {}
            for label, lm in samples:
                by_sign.setdefault(label, []).append(lm)
            rng = random.Random(0)
            chosen = []
            for label, items in sorted(by_sign.items()):
                if len(items) > o["max_per_sign"]:
                    items = rng.sample(items, o["max_per_sign"])
                chosen += [(label, lm) for lm in items]

            path = self.store.write_import(o["name"], chosen)
            ev.log.emit(f"Saved as {path} (your own recordings are unchanged).")
            counts = Counter(label for label, _ in chosen)
            two = sorted({label for label, lm in chosen if se.hand_count(lm) == 2})
            ev.log.emit(f"Added {len(chosen)} samples of {len(counts)} signs.")
            ev.finished.emit({"samples": len(chosen), "signs": len(counts), "two_hand": two, "counts": dict(counts)})
        except Exception as exc:
            ev.failed.emit(str(exc) or exc.__class__.__name__)

    def _stop_running(self) -> None:
        self._running = False
        self.file_timer.stop()
        self.start_btn.setEnabled(True)
        self.dataset_combo.setEnabled(True)
        self.cancel_btn.setText("Close")
        self.bar.setFormat("%v / %m")

    def _finished(self, info: dict) -> None:
        self._stop_running()
        self._refresh_imports()
        self.bar.setRange(0, 1)
        self.bar.setValue(1)
        self.result_info = dict(info, train=self.train_chk.isChecked())
        signs = ", ".join(f"{k} {v}" for k, v in sorted(info["counts"].items())[:12])
        more = " ..." if info["signs"] > 12 else ""
        self._log(f"\n✓ Done: {info['samples']} samples of {info['signs']} signs ({signs}{more}).")
        if info["two_hand"]:
            self._log(f"Two-hand signs: {', '.join(info['two_hand'][:12])}")
        if self.train_chk.isChecked():
            self._log("Close this window: training starts now.")
        self.start_btn.setText("⬇ Import again")

    def _failed(self, message: str) -> None:
        self._stop_running()
        self.bar.hide()
        self._log(f"\n✗ {message}")
        if message != "Cancelled.":
            QMessageBox.warning(self, "Import", message)

    def _cancel_or_close(self) -> None:
        if self._running:
            self._cancel = True
            self.cancel_btn.setEnabled(False)
            self._log("Stopping... (a download in progress finishes its current files first; "
                      "next time it continues where it stopped)")
            QTimer.singleShot(1500, lambda: self.cancel_btn.setEnabled(True))
            return
        self.accept()

    def closeEvent(self, event) -> None:
        if self._running:
            self._cancel = True
        super().closeEvent(event)
