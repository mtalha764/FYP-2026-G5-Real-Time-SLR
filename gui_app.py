#!/usr/bin/env python3
"""
Real-Time Sign Language Recognition — desktop GUI (PySide6 / Qt).

Run:
    python gui_app.py                 # webcam 0
    python gui_app.py --source 1      # another webcam
    python gui_app.py --source clip.mp4
    python gui_app.py --demo          # no camera needed: simulated hand types words

Tabs: Recognize (live letters -> sentence), Practice (letter game),
      Train (teach it YOUR hand, fixes accuracy), ASL Chart (reference).
Accounts: sign in first (the first account becomes the Admin). Staff pick a patient and start a session;
everything the patient signs or practises is saved to their history, shown in the Dashboard.
Developed by Muhammad Talha.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter,
    QStatusBar, QTableWidget, QTableWidgetItem, QTabWidget, QToolBar, QVBoxLayout, QWidget,
)

import sign_engine as se
import urdu
import psl_chart
import database as dbm
import dashboard as dash
from database import AuthError, can

APP_TITLE = "Sign Language Recognition"
CHILD_LETTERS = ["A", "B", "C", "I", "L", "O", "V", "W", "Y"]   # easiest hand shapes, used in child mode
CHILD_BREAK_MINUTES = 15
ACCENT = "#ff8c00"
GOOD = "#4cd18a"
WARN = "#f0b429"
BAD = "#f05a5a"


# ---------------------------------------------------------------------------
# Demo mode (no webcam / no model needed) — great for presenting or testing
# ---------------------------------------------------------------------------
DEMO_SHAPES = {  # (thumb, index, middle, ring, pinky) curl and finger spread for the simulated hand
    "B": ([1, 0, 0, 0, 0], 0.2), "A": ([0.5, 1, 1, 1, 1], 0.2), "Y": ([0, 1, 1, 1, 0], 0.5),
    "L": ([0, 0, 1, 1, 1], 0.2), "V": ([1, 0, 0, 1, 1], 0.9), "I": ([1, 1, 1, 1, 0], 0.2),
    "W": ([1, 0, 0, 0, 1], 0.6),
}
DEMO_WORDS = ["BAY", "VIAL", "WAY"]


class DemoCapture:
    """Pretends to be cv2.VideoCapture: dark animated background at ~30 fps."""

    def __init__(self, w: int = 1280, h: int = 720):
        self.w, self.h, self._t0, self._last = w, h, time.time(), 0.0

    def isOpened(self) -> bool:
        return True

    def read(self):
        wait = 1 / 30 - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        t = self._last - self._t0
        y = np.linspace(0, 1, self.h, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, self.w, dtype=np.float32)[None, :]
        base = 28 + 18 * np.sin(x * 3 + t * 0.6) * np.cos(y * 2)
        frame = np.dstack([base + 14, base + 6, base]).clip(0, 255).astype(np.uint8)
        cv2.putText(frame, "DEMO MODE - simulated hand", (30, self.h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (140, 140, 160), 2, cv2.LINE_AA)
        return True, frame

    def get(self, _prop) -> float:
        return 0.0

    def set(self, *_a) -> bool:
        return True

    def release(self) -> None:
        pass


class DemoTracker:
    """Spells DEMO_WORDS: each letter shown ~1.4 s, short gaps between letters, long gaps between words."""

    def __init__(self, progress: Optional[Callable[[str], None]] = None):
        self.rng = np.random.default_rng(7)
        self.timeline = []
        for word in DEMO_WORDS:
            for ch in word:
                self.timeline += [(ch, 1.4), (None, 0.35)]
            self.timeline[-1] = (None, 1.6)
        self.total = sum(d for _, d in self.timeline)
        self.t0 = time.time()

    def detect(self, _frame_rgb):
        t = (time.time() - self.t0) % self.total
        for letter, dur in self.timeline:
            if t < dur:
                break
            t -= dur
        if letter is None:
            return []
        curls, spread = DEMO_SHAPES[letter]
        sway = 0.02 * np.sin(time.time() * 1.5)
        lm = se.synthesize_hand(curls, spread, rotation=0.1 * np.sin(time.time()), center=(0.5 + sway, 0.66),
                                scale=0.95, noise=0.003, rng=self.rng)
        lm[:, 0] = 0.5 + (lm[:, 0] - 0.5) * (720 / 1280)  # square space -> 16:9 normalised coordinates
        return [se.HandObservation(lm, "Right", 0.98)]

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Speech (optional)
# ---------------------------------------------------------------------------
def speak_text(text: str) -> bool:
    """Read text aloud. Uses pyttsx3 if installed, otherwise the operating system's voice."""
    text = text.strip()
    if not text:
        return False
    if urdu.is_urdu(text):
        def _run_urdu():
            problem = urdu.speak_urdu(text, load_settings().get("urdu_voice", "ur-PK-UzmaNeural"))
            if problem and speech_notice is not None:
                speech_notice(problem)          # a Qt signal: safe to call from this thread
        _speech_queue.put(_run_urdu)
        return True

    def _run():
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            return
        except Exception:
            pass
        try:
            if sys.platform == "darwin":
                subprocess.run(["say", text], check=False)
            elif sys.platform.startswith("win"):
                safe = text.replace("'", "''")
                subprocess.run(["powershell", "-NoProfile", "-Command",
                                "Add-Type -AssemblyName System.Speech; "
                                f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"],
                               check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            elif shutil.which("espeak"):
                subprocess.run(["espeak", text], check=False)
        except Exception:
            pass

    _speech_queue.put(_run)
    return True


_speech_queue: "queue.Queue" = None  # set below
speech_notice: Optional[Callable[[str], None]] = None   # set by MainWindow


def _speech_loop() -> None:
    while True:
        job = _speech_queue.get()
        job()


def _start_speech_thread() -> None:
    global _speech_queue
    import queue as _q
    _speech_queue = _q.Queue()
    threading.Thread(target=_speech_loop, daemon=True).start()


_start_speech_thread()


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------
class VideoWorker(QThread):
    """Reads the camera, runs MediaPipe + the classifier, draws the overlay, records video."""

    frame_ready = Signal(QImage, object)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, source, recognizer: se.Recognizer, mirror: bool, tracker_factory=None):
        super().__init__()
        self.source = source
        self.recognizer = recognizer
        self.mirror = mirror
        self.swap_hands = False  # "Swap L/R" box: for cameras that already flip the picture
        self.show_points = True
        self.show_skeleton = True
        self.paused = False
        self._running = True
        self._record_request: Optional[str] = None
        self._stop_record = False
        self._writer = None
        self.recording_path: Optional[str] = None
        self.tracker_factory = tracker_factory or (lambda progress: se.HandTracker(progress=progress))

    # called from the GUI thread
    def stop(self) -> None:
        self._running = False

    def start_recording(self, path: str) -> None:
        self._record_request = path

    def stop_recording(self) -> None:
        self._stop_record = True

    def _open_capture(self):
        if self.source == "demo":
            return DemoCapture()
        if isinstance(self.source, int) and sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return cap
        cap = cv2.VideoCapture(self.source)
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap

    def run(self) -> None:
        try:
            self.status.emit("Loading hand tracker...")
            tracker = self.tracker_factory(self.status.emit)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        cap = self._open_capture()
        if not cap.isOpened():
            tracker.close()
            what = f"camera {self.source}" if isinstance(self.source, int) else f"file {self.source}"
            self.failed.emit(f"Could not open {what}. Check it is connected and not used by another app.")
            return
        is_file = isinstance(self.source, str) and self.source != "demo"
        src_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0.0
        frame_interval = 1.0 / src_fps if src_fps and src_fps > 0 else 0.0
        fps_hist: deque = deque(maxlen=30)
        last = time.perf_counter()
        misses = 0
        self.status.emit("Running")
        try:
            while self._running:
                if self.paused:
                    self.msleep(30)
                    last = time.perf_counter()
                    continue
                t_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the video
                        continue
                    misses += 1
                    if misses > 150:
                        self.failed.emit("The camera stopped sending frames.")
                        break
                    self.msleep(10)
                    continue
                misses = 0
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hands = tracker.detect(rgb)
                if self.mirror != self.swap_hands:
                    # The flipped (mirror) picture makes MediaPipe see a left hand as a right one and
                    # vice versa, so swap the labels back to match the person's real hand. Some cameras
                    # flip the picture themselves; the "Swap L/R" box corrects for that.
                    for hand in hands:
                        hand.handedness = {"Left": "Right", "Right": "Left"}.get(hand.handedness, hand.handedness)
                info = self._analyse(rgb, hands)

                now = time.perf_counter()
                dt = now - last
                last = now
                if dt > 0:
                    fps_hist.append(1.0 / dt)
                info["fps"] = float(np.mean(fps_hist)) if fps_hist else 0.0
                self._handle_recording(rgb, info["fps"] if not src_fps else src_fps)

                h, w = rgb.shape[:2]
                image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(image, info)

                if frame_interval:  # play video files at their real speed
                    remaining = frame_interval - (time.perf_counter() - t_start)
                    if remaining > 0:
                        time.sleep(remaining)
        finally:
            cap.release()
            tracker.close()
            if self._writer is not None:
                self._writer.release()
                self._writer = None

    def _handle_recording(self, rgb: np.ndarray, fps: float) -> None:
        if self._stop_record and self._writer is not None:
            self._writer.release()
            self._writer = None
            self._stop_record = False
        if self._record_request and self._writer is None:
            h, w = rgb.shape[:2]
            rate = float(min(30.0, max(5.0, fps or 20.0)))
            self._writer = cv2.VideoWriter(self._record_request, cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
            self.recording_path = self._record_request
            self._record_request = None
        if self._writer is not None:
            self._writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def _analyse(self, rgb: np.ndarray, hands) -> dict:
        info = {"hand_count": len(hands), "handedness": "", "hand_score": 0.0, "raw_label": "IDLE",
                "confidence": 0.0, "label": "IDLE", "stability": 0.0, "hold": 0.0, "committed": None,
                "landmarks": None}
        if not hands:
            self.recognizer.smoother.reset()
            return info
        hands = se.order_hands(hands)                 # up to two hands, left of the picture first
        h, w = rgb.shape[:2]
        # both hands in one array, with true proportions for the angle-based features
        shape = se.aspect_correct(se.pack_observations(hands), w, h)
        raw, conf = self.recognizer.classify(shape)
        label, stability, hold, committed = self.recognizer.smoother.update(raw, conf)
        info.update(hand_count=len(hands), handedness=" + ".join(hand.handedness for hand in hands),
                    hand_score=min(hand.score for hand in hands), raw_label=raw, confidence=conf,
                    label=label, stability=stability, hold=hold, committed=committed,
                    landmarks=shape)
        self._draw(rgb, hands, label, conf, hold)
        return info

    # skeleton colours: first hand orange, second hand blue, so the two are easy to tell apart
    HAND_COLOURS = [((255, 190, 60), (255, 140, 0)), ((90, 200, 255), (40, 140, 255))]

    def _draw(self, rgb: np.ndarray, hands, label: str, conf: float, hold: float) -> None:
        h, w = rgb.shape[:2]
        all_pts = []
        for idx, hand in enumerate(hands):
            pts = [(int(x * w), int(y * h)) for x, y, _ in hand.landmarks]
            all_pts += pts
            bone, joint = self.HAND_COLOURS[idx % len(self.HAND_COLOURS)]
            if self.show_skeleton:
                for a, b in se.HAND_CONNECTIONS:
                    cv2.line(rgb, pts[a], pts[b], bone, 3, cv2.LINE_AA)
            if self.show_points:
                for i, p in enumerate(pts):
                    color = (255, 255, 255) if i in (4, 8, 12, 16, 20) else joint
                    cv2.circle(rgb, p, 6, color, -1, cv2.LINE_AA)
                    cv2.circle(rgb, p, 7, (30, 30, 30), 1, cv2.LINE_AA)
            if 0 < hold < 1:  # hold-steady progress ring around each wrist
                cv2.ellipse(rgb, pts[0], (34, 34), -90, 0, int(360 * hold), (76, 209, 138), 5, cv2.LINE_AA)
        if not all_pts:
            return
        # one box around everything that is signing (one hand or both)
        xs, ys = [p[0] for p in all_pts], [p[1] for p in all_pts]
        x1, y1 = max(0, min(xs) - 25), max(0, min(ys) - 25)
        x2, y2 = min(w - 1, max(xs) + 25), min(h - 1, max(ys) + 25)
        color = (76, 209, 138) if hold >= 1 else (240, 180, 41) if conf >= 0.5 else (240, 90, 90)
        cv2.rectangle(rgb, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        who = "Both hands" if len(hands) == 2 else hands[0].handedness
        tag = f"{who} | {label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(rgb, (x1, max(0, y1 - th - 14)), (x1 + tw + 12, y1), color, -1)
        cv2.putText(rgb, tag, (x1 + 6, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2, cv2.LINE_AA)


class TrainWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, store: se.SampleStore, classifier: se.CustomClassifier):
        super().__init__()
        self.store, self.classifier = store, classifier

    def run(self) -> None:
        try:
            labels, landmarks = self.store.load()
            self.done.emit(self.classifier.train(labels, landmarks))
        except Exception as exc:
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------
class VideoView(QLabel):
    """Shows frames scaled to fit while keeping the aspect ratio."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setObjectName("video")
        self._image: Optional[QImage] = None
        self.show_message("Press  ▶ Start  to open the camera\n\n(or run with --demo to try it without one)")

    def show_message(self, text: str) -> None:
        self._image = None
        self.setPixmap(QPixmap())
        self.setText(text)

    def set_image(self, image: QImage) -> None:
        self._image = image
        self._refresh()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._image is not None:
            self.setPixmap(QPixmap.fromImage(self._image).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class ChartView(QScrollArea):
    def __init__(self, path: str):
        super().__init__()
        self.setWidgetResizable(True)
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.setWidget(self.label)
        self.pixmap = QPixmap(path) if os.path.exists(path) else QPixmap()
        if self.pixmap.isNull():
            self.label.setWordWrap(True)
            self.label.setText(f"Put an ASL alphabet image at:\n{path}")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self.pixmap.isNull():
            width = max(200, self.viewport().width() - 8)
            self.label.setPixmap(self.pixmap.scaledToWidth(width, Qt.TransformationMode.SmoothTransformation))


def scrollable(page: QWidget) -> QScrollArea:
    """Put a side tab in a scroll area: on small or scaled screens it scrolls instead of squeezing its
    controls on top of each other."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(page)
    return area


def big_label(text: str, size: int, color: str = "#f5f5fa") -> QLabel:
    lab = QLabel(text)
    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lab.setStyleSheet(f"color:{color}; font-size:{size}pt; font-weight:bold; background:transparent;")
    lab.setProperty("bigsize", size)
    lab.setProperty("bigcolor", color)
    return lab


SETTINGS_PATH = os.path.join(se.DATA_DIR, "settings.json")


def load_settings() -> dict:
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(**values) -> None:
    data = load_settings()
    data.update(values)
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass


def open_in_explorer(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    if sys.platform.startswith("win"):
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def fit_big_label(lab: QLabel, text: str, base: int) -> None:
    """Show text in a big label, shrinking the font for long words such as THANK YOU."""
    size = base if len(text) <= 2 else max(22, int(base * 2.2 / len(text)))
    family = urdu.urdu_font_family() if urdu.is_urdu(text) else ""
    if lab.property("bigsize") != size or lab.property("bigfamily") != family:
        color = lab.property("bigcolor") or "#f5f5fa"
        font = f"font-family:'{family}'; " if family else ""
        lab.setStyleSheet(f"color:{color}; {font}font-size:{size}pt; font-weight:bold; background:transparent;")
        lab.setProperty("bigsize", size)
        lab.setProperty("bigfamily", family)
    lab.setText(text)


def card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    logout_requested = Signal(bool)   # True = signed out automatically after inactivity
    speech_message = Signal(str)      # problems from the speech thread (e.g. no Urdu voice)

    def __init__(self, source=0, demo: bool = False, tracker_factory=None,
                 db: Optional[dbm.Database] = None, user: Optional[dbm.User] = None):
        super().__init__()
        self.db, self.user = db, user
        self.session_id: Optional[int] = None
        self.session_patient: Optional[dict] = None
        self.session_modes: set = set()
        self.session_started = 0.0
        self.break_shown = False
        self.child_mode = False
        self.child_stars = 0
        self.practice_target_at = time.time()
        self.logged_out = False
        self.logout_message = ""
        self.setWindowTitle(APP_TITLE)
        icon_path = os.path.join(se.ASSETS_DIR, "app.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1440, 860)
        self.recognizer = se.Recognizer()
        self.store = se.SampleStore()
        self.meanings = se.MeaningStore()
        self.urdu_meanings = urdu.UrduMeaningStore(os.path.join(se.DATA_DIR, "meanings_ur.json"))
        self.sentence = se.SentenceBuilder(self.meanings, self.urdu_meanings)
        self.sentence.language = load_settings().get("output_language", "en")
        self.recognizer.alphabet = load_settings().get("sign_language", "both")
        global speech_notice
        speech_notice = self.speech_message.emit
        self.speech_message.connect(lambda m: self.statusBar().showMessage(urdu.tr(m), 10000))
        self.worker: Optional[VideoWorker] = None
        self.train_worker: Optional[TrainWorker] = None
        self.tracker_factory = tracker_factory
        self.last_image: Optional[QImage] = None
        self.file_source: Optional[str] = None
        self.no_hand_since: Optional[float] = None
        self.auto_space_done = True
        self.capture_label: Optional[str] = None
        self.capture_hands: Optional[int] = None  # 1 or 2: how many hands the sign being recorded uses
        self._new_signs: set = set()  # signs added in the Train tab that have no samples yet
        self.capture_left = 0
        self.capture_total = 0
        self.capture_start_at = 0.0
        self.practice_target: Optional[str] = None
        self.practice_score = self.practice_streak = self.practice_skipped = 0
        self._syncing_text = False

        self._build_toolbar()
        if self.user is not None:
            self._build_account_toolbar()
        self._build_body()
        self._build_statusbar()
        self._build_shortcuts()
        self._apply_settings()
        self.refresh_counts()
        self._update_mode_label()
        self.next_practice_letter()

        if demo:
            self.source_combo.setCurrentIndex(self.source_combo.findData("demo"))
            self.mirror_chk.setChecked(False)
        elif isinstance(source, str):
            self.file_source = source
            self.source_combo.setItemText(self.source_combo.findData("file"), f"File: {os.path.basename(source)}")
            self.source_combo.setCurrentIndex(self.source_combo.findData("file"))
            self.mirror_chk.setChecked(False)
        else:
            idx = self.source_combo.findData(int(source))
            self.source_combo.setCurrentIndex(idx if idx >= 0 else 0)

        self._countdown_timer = QTimer(self)
        self._countdown_timer.timeout.connect(self._tick_capture_countdown)
        if self.user is not None:
            self.setWindowTitle(f"{APP_TITLE} — {self.user.full_name} ({self.user.role_name})")
            self.idle = dash.IdleWatcher(parent=self)
            self.idle.timed_out.connect(lambda: self.logout(auto=True))
            self._session_timer = QTimer(self)
            self._session_timer.timeout.connect(self._tick_session)
            self._session_timer.start(1000)

    # ---------- layout ----------
    def _build_toolbar(self) -> None:
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)
        self.source_combo = QComboBox()
        for i in range(4):
            self.source_combo.addItem(f"Camera {i}", i)
        self.source_combo.addItem("Video file...", "file")
        self.source_combo.addItem("Demo (no camera)", "demo")
        self.source_combo.activated.connect(self._source_chosen)
        tb.addWidget(QLabel(" Source: "))
        tb.addWidget(self.source_combo)
        tb.addSeparator()
        self.start_btn = QPushButton("▶  Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.toggle_camera)
        self.pause_btn = QPushButton("⏸  Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._set_paused)
        self.shot_btn = QPushButton("📷  Screenshot")
        self.shot_btn.clicked.connect(self.save_screenshot)
        self.rec_btn = QPushButton("⏺  Record")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setObjectName("record")
        self.rec_btn.toggled.connect(self.toggle_recording)
        for b in (self.start_btn, self.pause_btn, self.shot_btn, self.rec_btn):
            tb.addWidget(b)
        tb.addSeparator()
        self.mirror_chk = QCheckBox("Mirror")
        self.mirror_chk.setChecked(True)
        self.mirror_chk.toggled.connect(lambda v: setattr(self.worker, "mirror", v) if self.worker else None)
        self.points_chk = QCheckBox("Points")
        self.points_chk.setChecked(True)
        self.points_chk.toggled.connect(lambda v: setattr(self.worker, "show_points", v) if self.worker else None)
        self.skel_chk = QCheckBox("Skeleton")
        self.skel_chk.setChecked(True)
        self.skel_chk.toggled.connect(lambda v: setattr(self.worker, "show_skeleton", v) if self.worker else None)
        self.swap_chk = QCheckBox("Swap L/R")
        self.swap_chk.setToolTip("Tick this if your right hand is shown as Left (and left as Right)")
        self.swap_chk.setChecked(bool(load_settings().get("swap_hands", False)))
        self.swap_chk.toggled.connect(self._swap_toggled)
        self.training_chk = QCheckBox("Training tools")
        self.training_chk.setToolTip("Show the Train tab (record your own signs and train a model)")
        self.training_chk.setChecked(bool(load_settings().get("show_training", not se.FROZEN)))
        if self.user is not None and not can(self.user, "train"):
            self.training_chk.setChecked(False)   # guardians use the app; staff train it
            self.training_chk.setVisible(False)
        self.training_chk.toggled.connect(self._training_toggled)
        for c in (self.mirror_chk, self.swap_chk, self.points_chk, self.skel_chk, self.training_chk):
            tb.addWidget(c)
        tb.addSeparator()
        tb.addWidget(QLabel(" 🌐 "))
        self.ui_lang_combo = QComboBox()
        self.ui_lang_combo.addItem("English", "en")
        self.ui_lang_combo.addItem("اردو", "ur")
        self.ui_lang_combo.setToolTip("Interface language")
        self.ui_lang_combo.setCurrentIndex(max(0, self.ui_lang_combo.findData(urdu.LANG)))
        self.ui_lang_combo.activated.connect(self._ui_language_chosen)
        tb.addWidget(self.ui_lang_combo)

    def _build_account_toolbar(self) -> None:
        self.addToolBarBreak()
        tb = QToolBar("Account")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addWidget(QLabel(" Patient: "))
        self.patient_combo = QComboBox()
        self.patient_combo.setMinimumWidth(230)
        tb.addWidget(self.patient_combo)
        self.session_btn = QPushButton("▶  Start session")
        self.session_btn.setObjectName("primary")
        self.session_btn.clicked.connect(self.toggle_session)
        tb.addWidget(self.session_btn)
        self.session_label = QLabel("  No session: nothing is being recorded")
        self.session_label.setObjectName("muted")
        tb.addWidget(self.session_label)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        tb.addWidget(QLabel(f"👤 {self.user.full_name} · {self.user.role_name}  "))
        pw = QPushButton("🔑 Password")
        pw.clicked.connect(self.change_password)
        out = QPushButton("⎋ Sign out")
        out.clicked.connect(lambda: self.logout(auto=False))
        tb.addWidget(pw)
        tb.addWidget(out)
        self.refresh_patient_combo()

    def _training_toggled(self, value: bool) -> None:
        save_settings(show_training=value)
        if hasattr(self, "tabs") and hasattr(self, "train_tab_index"):
            self.tabs.setTabVisible(self.train_tab_index, value)

    def _swap_toggled(self, value: bool) -> None:
        if self.worker:
            self.worker.swap_hands = value
        save_settings(swap_hands=value)

    def _build_body(self) -> None:
        splitter = QSplitter()
        self.video = VideoView()
        splitter.addWidget(self.video)
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(400)
        self.tabs.setMaximumWidth(520)
        self.tabs.addTab(scrollable(self._build_recognize_tab()), "Recognize")
        self.tabs.addTab(scrollable(self._build_practice_tab()), "Practice")
        self.train_tab_index = self.tabs.addTab(scrollable(self._build_train_tab()), "Train")
        self.tabs.addTab(ChartView(os.path.join(se.ASSETS_DIR, "asl_alphabet.png")), "ASL Chart")
        self.psl_chart = psl_chart.PslChartView(self.store, self.urdu_meanings)
        self.tabs.addTab(self.psl_chart, "PSL Chart")
        self.tabs.setTabVisible(self.train_tab_index, self.training_chk.isChecked())
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([980, 440])
        if self.user is None:
            self.setCentralWidget(splitter)
            return
        self.main_tabs = QTabWidget()
        self.main_tabs.setObjectName("main")
        self.main_tabs.addTab(splitter, "🎥  Live")
        self.dashboard = dash.DashboardPage(self.db, self.user)
        self.dashboard.start_session_requested.connect(self.start_session)
        self.dashboard.patients_changed.connect(self.refresh_patient_combo)
        self.main_tabs.addTab(self.dashboard, "📊  Dashboard")
        self.users_page = self.audit_page = None
        if can(self.user, "manage_users"):
            self.users_page = dash.UsersPage(self.db, self.user)
            self.users_page.users_changed.connect(self.refresh_patient_combo)
            self.users_page.database_restored.connect(self._after_restore)
            self.main_tabs.addTab(self.users_page, "👥  Users")
            self.audit_page = dash.AuditPage(self.db, self.user)
            self.main_tabs.addTab(self.audit_page, "🧾  Audit log")
        self.main_tabs.currentChanged.connect(self._main_tab_changed)
        self.setCentralWidget(self.main_tabs)

    def _build_recognize_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        c = card()
        cl = QGridLayout(c)
        self.letter_label = big_label("–", 84)
        self.letter_caption = QLabel("Show a hand sign to the camera")
        self.letter_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.letter_caption.setObjectName("muted")
        cl.addWidget(self.letter_label, 0, 0, 1, 2)
        cl.addWidget(self.letter_caption, 1, 0, 1, 2)
        cl.addWidget(QLabel("Confidence"), 2, 0)
        self.conf_bar = QProgressBar()
        cl.addWidget(self.conf_bar, 2, 1)
        cl.addWidget(QLabel("Hold steady"), 3, 0)
        self.hold_bar = QProgressBar()
        self.hold_bar.setObjectName("hold")
        cl.addWidget(self.hold_bar, 3, 1)
        self.hand_label = QLabel("Hand: –")
        self.hand_label.setObjectName("muted")
        cl.addWidget(self.hand_label, 4, 0, 1, 2)
        lay.addWidget(c)

        lay.addWidget(QLabel("Sentence"))
        self.sentence_edit = QPlainTextEdit()
        self.sentence_edit.setObjectName("sentence")
        self.sentence_edit.setPlaceholderText("Recognised letters appear here. You can also type to correct them.")
        self.sentence_edit.setFixedHeight(110)
        self.sentence_edit.textChanged.connect(self._sentence_edited)
        lay.addWidget(self.sentence_edit)
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output text"))
        self.out_lang_combo = QComboBox()
        self.out_lang_combo.addItem("English", "en")
        self.out_lang_combo.addItem("اردو  (Urdu)", "ur")
        self.out_lang_combo.setCurrentIndex(max(0, self.out_lang_combo.findData(self.sentence.language)))
        self.out_lang_combo.activated.connect(self._output_language_chosen)
        out_row.addWidget(self.out_lang_combo, 1)
        lay.addLayout(out_row)
        sl_row = QHBoxLayout()
        sl_row.addWidget(QLabel("Sign language"))
        self.sign_lang_combo = QComboBox()
        self.sign_lang_combo.addItem("ASL + PSL (all signs)", "both")
        self.sign_lang_combo.addItem("ASL (English letters)", "asl")
        self.sign_lang_combo.addItem("PSL (Urdu letters)", "psl")
        self.sign_lang_combo.setCurrentIndex(max(0, self.sign_lang_combo.findData(self.recognizer.alphabet)))
        self.sign_lang_combo.activated.connect(self._sign_language_chosen)
        sl_row.addWidget(self.sign_lang_combo, 1)
        lay.addLayout(sl_row)
        self._style_sentence_box()

        row1, row2 = QHBoxLayout(), QHBoxLayout()
        for text, fn, row in (("␣ Space", lambda: self.add_to_sentence("SPACE"), row1),
                              ("⌫ Delete", lambda: self.add_to_sentence("DELETE"), row1),
                              ("✕ Clear", self.clear_sentence, row1),
                              ("📋 Copy", self.copy_sentence, row2),
                              ("💾 Save .txt", self.export_sentence, row2),
                              ("🔊 Speak", lambda: speak_text(self.sentence.sentence), row2)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row1)
        lay.addLayout(row2)

        g = QGroupBox("Settings")
        gl = QGridLayout(g)
        self.hold_slider = QSlider(Qt.Orientation.Horizontal)
        self.hold_slider.setRange(4, 30)
        self.hold_slider.setValue(10)
        self.hold_value = QLabel()
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(30, 90)
        self.conf_slider.setValue(50)
        self.conf_value = QLabel()
        self.hold_slider.valueChanged.connect(self._apply_settings)
        self.conf_slider.valueChanged.connect(self._apply_settings)
        gl.addWidget(QLabel("Hold time"), 0, 0)
        gl.addWidget(self.hold_slider, 0, 1)
        gl.addWidget(self.hold_value, 0, 2)
        gl.addWidget(QLabel("Min confidence"), 1, 0)
        gl.addWidget(self.conf_slider, 1, 1)
        gl.addWidget(self.conf_value, 1, 2)
        self.autospace_chk = QCheckBox("Add a space when the hand leaves the camera")
        self.autospace_chk.setChecked(True)
        gl.addWidget(self.autospace_chk, 2, 0, 1, 3)
        self.autospeak_chk = QCheckBox("Speak each word aloud when it is finished")
        self.autospeak_chk.setChecked(bool(load_settings().get("auto_speak", True)))
        self.autospeak_chk.toggled.connect(lambda v: save_settings(auto_speak=v))
        gl.addWidget(self.autospeak_chk, 4, 0, 1, 3)
        gl.addWidget(QLabel("Recogniser"), 3, 0)
        self.model_combo = QComboBox()
        self.model_combo.addItem("Built-in letter templates", "templates")
        if self.recognizer.general.ready:
            self.model_combo.addItem("Standard model (included)", "general")
        self.model_combo.addItem("My trained model", "personal")
        self.model_combo.activated.connect(self._model_chosen)
        gl.addWidget(self.model_combo, 3, 1, 1, 2)
        self.autostart_chk = QCheckBox("Start the camera when the app opens")
        self.autostart_chk.setChecked(bool(load_settings().get("auto_start", True)))
        self.autostart_chk.toggled.connect(lambda v: save_settings(auto_start=v))
        gl.addWidget(self.autostart_chk, 5, 0, 1, 3)
        lay.addWidget(g)
        lay.addStretch(1)
        return w

    def _build_practice_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        info = QLabel("Make the sign shown below and hold it steady. Open the ASL Chart tab if you need a reminder.")
        info.setWordWrap(True)
        info.setObjectName("muted")
        lay.addWidget(info)
        self.child_banner = QLabel("👶 <b>Child mode</b>: big letters, easy signs and a star for every right answer. "
                                   f"Take a short break every {CHILD_BREAK_MINUTES} minutes.")
        if urdu.LANG == "ur":
            self.child_banner.setText(urdu.CHILD_BANNER.format(n=CHILD_BREAK_MINUTES))
        self.child_banner.setWordWrap(True)
        self.child_banner.setStyleSheet(f"background:#2b2416; border:1px solid {ACCENT}; border-radius:8px; padding:8px;")
        self.child_banner.setVisible(False)
        lay.addWidget(self.child_banner)
        c = card()
        cl = QVBoxLayout(c)
        cl.addWidget(QLabel("Sign this letter:"))
        self.practice_letter = big_label("?", 110, ACCENT)
        cl.addWidget(self.practice_letter)
        self.practice_feedback = big_label("", 16)
        cl.addWidget(self.practice_feedback)
        self.practice_seen = QLabel("I see: –")
        self.practice_seen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.practice_seen.setObjectName("muted")
        cl.addWidget(self.practice_seen)
        lay.addWidget(c)
        self.practice_stats = big_label("", 14)
        lay.addWidget(self.practice_stats)
        row = QHBoxLayout()
        skip = QPushButton("Skip ⏭")
        skip.clicked.connect(lambda: self.next_practice_letter(skipped=True))
        reset = QPushButton("Reset score")
        reset.clicked.connect(self.reset_practice)
        row.addWidget(skip)
        row.addWidget(reset)
        lay.addLayout(row)
        self.practice_pool_label = QLabel()
        self.practice_pool_label.setWordWrap(True)
        self.practice_pool_label.setObjectName("muted")
        lay.addWidget(self.practice_pool_label)
        lay.addStretch(1)
        return w

    def _build_train_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        help_text = QLabel(
            "<b>Teach the app your own hand</b> — this makes recognition far more accurate and adds letters the "
            "built-in rules don't know (G, H, P, Q). <br>1. Start the camera. 2. Pick a letter and press "
            "<i>Record samples</i>, then hold the sign (move it slightly) while it records. 3. Repeat for "
            f"each letter (at least {se.CustomClassifier.MIN_PER_LABEL} samples). 4. Press <i>Train model</i>. "
            "J and Z need movement, so they can't be recognised from single frames.<br>"
            "<b>Your own signs:</b> type a name such as STOP below and press <i>Add sign</i>, then record it "
            "like a letter. Use one still pose per sign.<br>"
            "<b>Two-hand signs</b> (e.g. BOOK, MORE, HELP): keep <i>both</i> hands in view while recording. The app "
            "sees how many hands are up when recording starts and only keeps frames with that many hands. "
            "Letters stay one-hand: show only one hand when you record or sign them.<br>"
            "<b>Meaning:</b> give the selected sign the words it should type and say, e.g. "
            "<i>Stop, Ruko, Don't go</i>, and press <i>Save meaning</i>.")
        if urdu.LANG == "ur":
            help_text.setText(urdu.TRAIN_HELP.format(n=se.CustomClassifier.MIN_PER_LABEL))
        help_text.setWordWrap(True)
        lay.addWidget(help_text)

        new_row = QHBoxLayout()
        self.new_sign_edit = QLineEdit()
        self.new_sign_edit.setPlaceholderText("New sign name, e.g. HELLO, THANK YOU, YES")
        self.new_sign_edit.setMaxLength(24)
        self.new_sign_edit.returnPressed.connect(self.add_custom_sign)
        add_sign_btn = QPushButton("➕ Add sign")
        add_sign_btn.clicked.connect(self.add_custom_sign)
        new_row.addWidget(self.new_sign_edit, 1)
        new_row.addWidget(add_sign_btn)
        lay.addLayout(new_row)

        row = QHBoxLayout()
        self.train_label_combo = QComboBox()
        self.train_label_combo.setMinimumWidth(110)
        self.train_label_combo.addItems(se.TRAINABLE_LABELS)
        self.train_count_spin = QSpinBox()
        self.train_count_spin.setRange(30, 600)
        self.train_count_spin.setValue(150)
        self.train_count_spin.setSuffix(" samples")
        self.record_samples_btn = QPushButton("⏺ Record samples")
        self.record_samples_btn.setObjectName("primary")
        self.record_samples_btn.clicked.connect(self.start_capture)
        row.addWidget(self.train_label_combo)
        row.addWidget(self.train_count_spin)
        row.addWidget(self.record_samples_btn, 1)
        lay.addLayout(row)
        meaning_row = QHBoxLayout()
        self.meaning_edit = QLineEdit()
        self.meaning_edit.setPlaceholderText("Meaning: what this sign types and says, e.g. Stop, Ruko, Don't go")
        self.meaning_edit.setMaxLength(100)
        self.meaning_edit.returnPressed.connect(self.save_meaning)
        save_meaning_btn = QPushButton("💾 Save meaning")
        save_meaning_btn.clicked.connect(self.save_meaning)
        meaning_row.addWidget(self.meaning_edit, 1)
        meaning_row.addWidget(save_meaning_btn)
        lay.addLayout(meaning_row)
        urdu_row = QHBoxLayout()
        self.urdu_meaning_edit = QLineEdit()
        self.urdu_meaning_edit.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.urdu_meaning_edit.setPlaceholderText("Urdu meaning: what this sign types in Urdu, e.g. شکریہ")
        self.urdu_meaning_edit.setMaxLength(100)
        self.urdu_meaning_edit.returnPressed.connect(self.save_urdu_meaning)
        save_urdu_btn = QPushButton("💾 Save Urdu")
        save_urdu_btn.clicked.connect(self.save_urdu_meaning)
        urdu_row.addWidget(self.urdu_meaning_edit, 1)
        urdu_row.addWidget(save_urdu_btn)
        lay.addLayout(urdu_row)
        self.train_label_combo.currentTextChanged.connect(
            lambda label: (self.meaning_edit.setText(self.meanings.get(label) or ""),
                           self.urdu_meaning_edit.setText(self.urdu_meanings.get(label) or "")))
        self.capture_status = big_label("", 15, ACCENT)
        self.capture_status.setWordWrap(True)
        lay.addWidget(self.capture_status)
        self.capture_bar = QProgressBar()
        lay.addWidget(self.capture_bar)

        self.counts_table = QTableWidget(0, 4)
        self.counts_table.setProperty("_ur_raw", True)   # signs and meanings are shown as typed
        self.counts_table.setHorizontalHeaderLabels(["Sign", "Samples", "Types and says", "Urdu"])
        self.counts_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.counts_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.counts_table.verticalHeader().setVisible(False)
        self.counts_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.counts_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.counts_table.cellClicked.connect(
            lambda r, _c: self.train_label_combo.setCurrentText(self.counts_table.item(r, 0).text()))
        lay.addWidget(self.counts_table, 1)

        row2 = QHBoxLayout()
        self.train_btn = QPushButton("🧠 Train model")
        self.train_btn.setObjectName("primary")
        self.train_btn.clicked.connect(self.train_model)
        del_one = QPushButton("Delete this sign's samples")
        del_one.clicked.connect(self.delete_label_samples)
        row2.addWidget(self.train_btn)
        row2.addWidget(del_one)
        lay.addLayout(row2)
        row3 = QHBoxLayout()
        del_all = QPushButton("Delete all samples")
        del_all.clicked.connect(self.delete_all_samples)
        del_model = QPushButton("Delete trained model")
        del_model.clicked.connect(self.delete_model)
        row3.addWidget(del_all)
        row3.addWidget(del_model)
        lay.addLayout(row3)
        import_btn = QPushButton("⬇ Import Data")
        import_btn.setToolTip("Import a PSL or ASL dataset from Hugging Face (or a folder on this PC)")
        import_btn.setObjectName("primary")
        import_btn.clicked.connect(self.import_dataset)
        lay.addWidget(import_btn)
        open_folder = QPushButton("📂 Open data folder (samples, training history)")
        open_folder.clicked.connect(lambda: open_in_explorer(se.DATA_DIR))
        lay.addWidget(open_folder)
        self.train_result = QLabel()
        self.train_result.setWordWrap(True)
        lay.addWidget(self.train_result)
        return w

    def _build_statusbar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.mode_label = QLabel()
        self.fps_label = QLabel("FPS: –")
        sb.addPermanentWidget(self.mode_label)
        sb.addPermanentWidget(self.fps_label)
        sb.showMessage("Ready")

    def _build_shortcuts(self) -> None:
        for keys, fn in (("F5", self.toggle_camera), ("Ctrl+P", self.pause_btn.toggle),
                         ("Ctrl+S", self.save_screenshot), ("Ctrl+R", self.rec_btn.toggle),
                         ("Ctrl+Q", self.close)):
            QShortcut(QKeySequence(keys), self, activated=fn)

    # ---------- camera ----------
    def _source_chosen(self, _index: int) -> None:
        data = self.source_combo.currentData()
        if data == "file":
            path, _ = QFileDialog.getOpenFileName(self, "Choose a video", "", "Videos (*.mp4 *.avi *.mov *.mkv)")
            if not path:
                return
            self.file_source = path
            self.source_combo.setItemText(self.source_combo.currentIndex(), f"File: {os.path.basename(path)}")
        self.mirror_chk.setChecked(isinstance(data, int))
        if self.worker is not None:  # switch source live
            self.stop_camera()
            self.start_camera()

    def _current_source(self):
        data = self.source_combo.currentData()
        if data == "file":
            return self.file_source
        return data

    def toggle_camera(self) -> None:
        if self.worker is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self) -> None:
        source = self._current_source()
        if source is None:
            self._source_chosen(self.source_combo.currentIndex())
            source = self._current_source()
            if source is None:
                return
        factory = self.tracker_factory
        if source == "demo" and factory is None:
            factory = lambda progress: DemoTracker(progress)
        self.worker = VideoWorker(source, self.recognizer, self.mirror_chk.isChecked(), factory)
        self.worker.swap_hands = self.swap_chk.isChecked()
        self.worker.show_points = self.points_chk.isChecked()
        self.worker.show_skeleton = self.skel_chk.isChecked()
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.status.connect(self.statusBar().showMessage)
        self.worker.failed.connect(self.on_worker_failed)
        self.worker.finished.connect(self._worker_finished)
        self.worker.start()
        self.start_btn.setText("■  Stop")
        self.video.show_message("Starting camera...")

    def stop_camera(self) -> None:
        if self.worker is None:
            return
        if self.rec_btn.isChecked():
            self.rec_btn.setChecked(False)
        w = self.worker
        self.worker = None
        w.stop()
        w.wait(3000)
        self.start_btn.setText("▶  Start")
        self.pause_btn.setChecked(False)
        self.video.show_message("Camera stopped. Press  ▶ Start  to open it again.")
        self.statusBar().showMessage("Stopped")

    def _worker_finished(self) -> None:
        if self.worker is not None and not self.worker.isRunning():
            self.worker = None
            self.start_btn.setText("▶  Start")

    def on_worker_failed(self, message: str) -> None:
        self.video.show_message(message)
        self.statusBar().showMessage("Error")
        QMessageBox.warning(self, APP_TITLE, message)

    def _set_paused(self, paused: bool) -> None:
        if self.worker:
            self.worker.paused = paused
        self.pause_btn.setText("▶  Resume" if paused else "⏸  Pause")

    # ---------- per-frame update ----------
    def on_frame(self, image: QImage, info: dict) -> None:
        self.last_image = image
        self.video.set_image(image)
        self.fps_label.setText(f"FPS: {info.get('fps', 0):.0f}")

        label = info["label"]
        has_hand = info["hand_count"] > 0
        shown = label if label not in ("IDLE",) else "–"
        text = "?" if shown == "UNKNOWN" else ("·" if shown == "NOTHING" else shown)
        if shown not in ("–", "UNKNOWN", "NOTHING") and shown not in se.RESERVED_LABELS:
            ur = self.sentence.urdu_text(shown) or (urdu.urdu_for(shown, self.urdu_meanings)
                                                    if se.is_psl_label(shown) else None)
            text = ur or text           # e.g. PSL BAY shows ب
        fit_big_label(self.letter_label, text, 84)
        if not has_hand:
            self.letter_caption.setText("Show a hand sign to the camera")
        elif label == "UNKNOWN":
            self.letter_caption.setText("Not sure — try adjusting your hand")
        elif info["hold"] >= 1:
            self.letter_caption.setText("Typed ✓")
        else:
            self.letter_caption.setText("Hold steady to type it")
        self.conf_bar.setValue(int(info["confidence"] * 100))
        self.hold_bar.setValue(int(info["hold"] * 100))
        hands_word = "Hands" if info["hand_count"] == 2 else "Hand"
        self.hand_label.setText(
            f"{hands_word}: {info['handedness']} ({info['hand_score']:.0%})   •   Raw guess: {info['raw_label']}"
            if has_hand else "Hand: –")

        # auto space
        now = time.time()
        if has_hand:
            self.no_hand_since, self.auto_space_done = None, False
        elif self.no_hand_since is None:
            self.no_hand_since = now
        elif (not self.auto_space_done and self.autospace_chk.isChecked() and now - self.no_hand_since > 1.0
              and self.tabs.currentIndex() == 0):
            if self.sentence.sentence and not self.sentence.sentence.endswith(" "):
                self.add_to_sentence("SPACE")
            self.auto_space_done = True

        if has_hand and self.user is not None:
            self.idle.poke()   # someone is signing: don't sign out for inactivity
        committed = info.get("committed")
        tab = self.tabs.currentIndex()
        if committed:
            if tab == 1:
                self.check_practice(committed)
            elif tab in (0, 3):
                self.add_to_sentence(committed)
                if self.session_id and committed not in se.NON_TYPING:
                    self.db.clinic.log_sign(self.session_id, committed, info["confidence"])
                    self.session_modes.add("Recognize")
        if tab == 1:
            self.practice_seen.setText(f"I see: {label if has_hand else '–'}")

        # recording training samples
        if self.capture_label and time.time() >= self.capture_start_at and info["landmarks"] is not None:
            # The first frame decides whether this sign uses one hand or two. Frames where the other
            # hand drops out (or a second hand wanders in) are skipped, so the samples of one sign
            # never mix one-hand and two-hand shapes.
            if self.capture_hands is None:
                self.capture_hands = info["hand_count"]
            hands_text = "both hands" if self.capture_hands == 2 else "one hand"
            if info["hand_count"] != self.capture_hands:
                self.capture_status.setText(
                    f"Recording {self.capture_label} with {hands_text}: keep {hands_text} in view "
                    f"({self.capture_total - self.capture_left}/{self.capture_total})")
                return
            self.store.add(self.capture_label, info["landmarks"])
            self.capture_left -= 1
            done = self.capture_total - self.capture_left
            self.capture_bar.setValue(int(100 * done / self.capture_total))
            self.capture_status.setText(f"Recording {self.capture_label} with {hands_text}: {done}/{self.capture_total}")
            if self.capture_left <= 0:
                self._finish_capture()

    # ---------- languages ----------
    def _ui_language_chosen(self) -> None:
        lang = self.ui_lang_combo.currentData()
        if lang == urdu.LANG:
            return
        save_settings(language=lang, output_language=lang)   # Urdu screens type Urdu, English screens English
        msg = ("Restart the app to change the interface language." if lang == "en"
               else "انٹرفیس کی زبان بدلنے کے لیے ایپ دوبارہ کھولیں۔")
        ask = "Restart now?" if lang == "en" else "ابھی دوبارہ کھولیں؟"
        if QMessageBox.question(self, APP_TITLE, f"{msg}\n\n{ask}") == QMessageBox.StandardButton.Yes:
            restart_app()

    def _sign_language_chosen(self) -> None:
        self.recognizer.alphabet = self.sign_lang_combo.currentData()
        save_settings(sign_language=self.recognizer.alphabet)
        self.recognizer.smoother.reset()
        if self.recognizer.alphabet == "psl" and self.sentence.language != "ur":
            self.out_lang_combo.setCurrentIndex(self.out_lang_combo.findData("ur"))   # PSL letters type Urdu
            self._output_language_chosen()
        self._apply_settings()
        if not self.recognizer.alphabet_ready:
            message = ("No PSL signs in the model yet. Import the PSL dataset and train (see the Train tab)."
                       if self.recognizer.alphabet == "psl" else "No ASL signs in the model.")
            self.statusBar().showMessage(message, 12000)
            QMessageBox.information(self, APP_TITLE, message)

    def _output_language_chosen(self) -> None:
        self.sentence.language = self.out_lang_combo.currentData()
        save_settings(output_language=self.sentence.language)
        self._style_sentence_box()

    def _style_sentence_box(self) -> None:
        """Urdu text is written right to left, in an Urdu font."""
        is_ur = self.sentence.language == "ur"
        self.sentence_edit.setLayoutDirection(Qt.LayoutDirection.RightToLeft if is_ur else Qt.LayoutDirection.LeftToRight)
        option = self.sentence_edit.document().defaultTextOption()
        option.setTextDirection(Qt.LayoutDirection.RightToLeft if is_ur else Qt.LayoutDirection.LeftToRight)
        option.setAlignment(Qt.AlignmentFlag.AlignRight if is_ur else Qt.AlignmentFlag.AlignLeft)
        self.sentence_edit.document().setDefaultTextOption(option)
        family = urdu.urdu_font_family(nastaliq=True) if is_ur else ""
        self.sentence_edit.setStyleSheet(f"font-family: '{family}'; font-size: 22pt;" if family else "")

    def save_urdu_meaning(self) -> None:
        label = self.train_label_combo.currentText()
        if label in se.CONTROL_GESTURES:
            QMessageBox.information(self, APP_TITLE, f"{label} is a control gesture and can't have a meaning.")
            return
        text = self.urdu_meaning_edit.text().strip()
        self.urdu_meanings.set(label, text)
        self.refresh_counts()
        self.capture_status.setText(f"{label} now types in Urdu: {text}" if text else f"{label} types its own name again")

    # ---------- sentence ----------
    def add_to_sentence(self, label: str) -> None:
        before = self.sentence.sentence
        self.sentence.add(label)
        self._show_sentence()
        meaning = self.meanings.get(label) if label not in se.RESERVED_LABELS else None
        ur_text = self.sentence.urdu_text(label)
        if self.autospeak_chk.isChecked():
            if ur_text and not urdu.URDU_RE.fullmatch(ur_text):
                speak_text(ur_text)  # an Urdu word, e.g. شکریہ (single Urdu letters are spoken with the word)
            elif ur_text:
                pass
            elif meaning:
                speak_text(meaning.replace("/", ","))  # e.g. "Stop, Ruko, Don't go"
            elif len(label) > 1 and label not in se.RESERVED_LABELS:
                speak_text(label.lower())  # your own word sign, e.g. HELLO
            elif label == "SPACE" and before.strip() and not before.endswith(" "):
                speak_text(before.split()[-1])  # a fingerspelled word was just finished

    def _show_sentence(self) -> None:
        self._syncing_text = True
        self.sentence_edit.setPlainText(self.sentence.sentence)
        self.sentence_edit.moveCursor(self.sentence_edit.textCursor().MoveOperation.End)
        self._syncing_text = False

    def _sentence_edited(self) -> None:
        if not self._syncing_text:
            self.sentence.sentence = self.sentence_edit.toPlainText()
            self.sentence.capitalize_next = self.sentence.sentence.endswith(" ") or not self.sentence.sentence

    def clear_sentence(self) -> None:
        self.sentence.clear()
        self._show_sentence()

    def copy_sentence(self) -> None:
        QApplication.clipboard().setText(self.sentence.sentence)
        self.statusBar().showMessage("Sentence copied to clipboard", 3000)

    def export_sentence(self) -> None:
        path = self.sentence.export()
        self.statusBar().showMessage(f"Saved to {path}", 5000)

    # ---------- screenshot & recording ----------
    def save_screenshot(self) -> None:
        if self.last_image is None:
            self.statusBar().showMessage("Start the camera first", 3000)
            return
        path = os.path.join(se.SCREENSHOT_DIR, f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png")
        self.last_image.save(path)
        self.statusBar().showMessage(f"Screenshot saved: {path}", 5000)

    def toggle_recording(self, on: bool) -> None:
        if on:
            if self.worker is None:
                self.rec_btn.setChecked(False)
                self.statusBar().showMessage("Start the camera first", 3000)
                return
            path = os.path.join(se.RECORDING_DIR, f"recording_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
            self.worker.start_recording(path)
            self.rec_btn.setText("⏹  Stop rec")
            self.statusBar().showMessage(f"Recording to {path}")
        else:
            if self.worker is not None:
                self.worker.stop_recording()
                if self.worker.recording_path:
                    self.statusBar().showMessage(f"Recording saved: {self.worker.recording_path}", 6000)
            self.rec_btn.setText("⏺  Record")

    # ---------- settings ----------
    def _apply_settings(self) -> None:
        frames = self.hold_slider.value()
        self.hold_value.setText(f"{frames} frames")
        conf = self.conf_slider.value() / 100
        self.conf_value.setText(f"{conf:.0%}")
        sm = self.recognizer.smoother
        sm.stability_frames = frames
        sm.confidence_threshold = conf

    def _model_chosen(self, _index: int) -> None:
        key = self.model_combo.currentData()
        if key == "personal" and not self.recognizer.custom.ready:
            QMessageBox.information(self, APP_TITLE, "No trained model yet. Tick \"Training tools\" and use the Train tab first.")
            key = self.recognizer.key if self.recognizer.key != "personal" else "templates"
        self.recognizer.choose(key)
        self.recognizer.smoother.reset()
        self._update_mode_label()

    def _update_mode_label(self) -> None:
        self.mode_label.setText(f"Recogniser: {self.recognizer.mode}   ")
        index = self.model_combo.findData(self.recognizer.key)
        self.model_combo.setCurrentIndex(max(0, index))
        self._update_practice_pool()

    # ---------- practice ----------
    def _practice_pool(self):
        if self.recognizer.active is not None:
            pool = [l for l in self.recognizer.active.labels if len(l) == 1]
        else:
            pool = list(se.RULE_LETTERS)
        pool = pool or list(se.RULE_LETTERS)
        if self.child_mode:
            pool = [l for l in pool if l in CHILD_LETTERS] or pool
        return pool

    def _update_practice_pool(self) -> None:
        if hasattr(self, "practice_pool_label"):
            self.practice_pool_label.setText("Letters in this game: " + " ".join(self._practice_pool()))

    def next_practice_letter(self, skipped: bool = False) -> None:
        if skipped:
            self.practice_skipped += 1
            self.practice_streak = 0
            if self.session_id and self.practice_target:
                self.db.clinic.log_attempt(self.session_id, self.practice_target, None, False, skipped=True,
                                           seconds=time.time() - self.practice_target_at)
                self.session_modes.add("Practice")
        pool = [l for l in self._practice_pool() if l != self.practice_target] or self._practice_pool()
        self.practice_target = random.choice(pool)
        self.practice_letter.setText(self.practice_target)
        self.practice_feedback.setText("")
        self.practice_target_at = time.time()
        self._update_practice_stats()

    def check_practice(self, letter: str) -> None:
        if self.session_id and self.practice_target:
            self.db.clinic.log_attempt(self.session_id, self.practice_target, letter, letter == self.practice_target,
                                       seconds=time.time() - self.practice_target_at)
            self.session_modes.add("Practice")
        if letter == self.practice_target:
            self.practice_score += 1
            self.practice_streak += 1
            if self.child_mode:
                self.child_stars += 1
            self.practice_feedback.setText(
                random.choice(["⭐ Great job!", "⭐ Well done!", "⭐ Super!", "⭐ Amazing!"]) if self.child_mode else "✓ Correct!")
            self.practice_feedback.setStyleSheet(f"color:{GOOD}; font-size:16pt; font-weight:bold;")
            self._update_practice_stats()
            QTimer.singleShot(900, self.next_practice_letter)
        else:
            self.practice_streak = 0
            self.practice_feedback.setText(f"That looked like {letter} — try again")
            self.practice_feedback.setStyleSheet(f"color:{WARN}; font-size:16pt; font-weight:bold;")
            self._update_practice_stats()

    def reset_practice(self) -> None:
        self.practice_score = self.practice_streak = self.practice_skipped = 0
        self.next_practice_letter()

    def _update_practice_stats(self) -> None:
        text = f"Score {self.practice_score}   •   Streak {self.practice_streak}   •   Skipped {self.practice_skipped}"
        if self.child_mode:
            text = "⭐" * min(self.child_stars, 10) + (f" ×{self.child_stars}" if self.child_stars > 10 else "") + \
                   (f"\n{text}" if self.child_stars else text)
        self.practice_stats.setText(text)

    # ---------- training ----------
    def start_capture(self) -> None:
        if self.worker is None:
            QMessageBox.information(self, APP_TITLE, "Start the camera first (▶ Start).")
            return
        self.capture_label = None
        self._pending_label = self.train_label_combo.currentText()
        self.capture_total = self.capture_left = self.train_count_spin.value()
        self._countdown = 3
        self.capture_bar.setValue(0)
        self.record_samples_btn.setEnabled(False)
        self.capture_status.setText(f"Get ready to sign {self._pending_label}...  3")
        self._countdown_timer.start(1000)

    def _tick_capture_countdown(self) -> None:
        self._countdown -= 1
        if self._countdown > 0:
            self.capture_status.setText(f"Get ready to sign {self._pending_label}...  {self._countdown}")
            return
        self._countdown_timer.stop()
        self.capture_label = self._pending_label
        self.capture_hands = None   # set by the first frame recorded: 1 or 2 hands
        self.capture_start_at = time.time()
        self.capture_status.setText(f"Recording {self.capture_label}: hold the sign (one or both hands), move it a little")

    def _finish_capture(self) -> None:
        label = self.capture_label
        self.capture_label = None
        self.record_samples_btn.setEnabled(True)
        self.capture_status.setText(f"✓ Saved {self.capture_total} samples of {label}")
        self.refresh_counts()
        nxt = self.train_label_combo.currentIndex() + 1
        if nxt < self.train_label_combo.count():
            self.train_label_combo.setCurrentIndex(nxt)

    def _custom_signs(self, counts) -> list:
        return sorted((set(counts) | self._new_signs) - set(se.TRAINABLE_LABELS))

    def _sync_label_combo(self, custom: list) -> None:
        current = self.train_label_combo.currentText()
        wanted = custom + list(se.TRAINABLE_LABELS)  # your own signs first
        have = [self.train_label_combo.itemText(i) for i in range(self.train_label_combo.count())]
        if have != wanted:
            self.train_label_combo.blockSignals(True)
            self.train_label_combo.clear()
            self.train_label_combo.addItems(wanted)
            self.train_label_combo.setCurrentText(current if current in wanted else wanted[0])
            self.train_label_combo.blockSignals(False)

    def add_custom_sign(self) -> None:
        try:
            name = se.clean_sign_name(self.new_sign_edit.text())
        except ValueError as exc:
            QMessageBox.information(self, APP_TITLE, str(exc))
            return
        if name not in se.TRAINABLE_LABELS:
            self._new_signs.add(name)
        self.refresh_counts()
        self.train_label_combo.setCurrentText(name)
        self.new_sign_edit.clear()
        self.capture_status.setText(f"Added {name} — now press Record samples")

    def save_meaning(self) -> None:
        label = self.train_label_combo.currentText()
        if label in se.CONTROL_GESTURES:
            QMessageBox.information(self, APP_TITLE, f"{label} is a control gesture and can't have a meaning.")
            return
        text = self.meaning_edit.text().strip()
        if text and len(label) == 1:
            answer = QMessageBox.question(self, APP_TITLE,
                f"After this, the letter {label} will type \"{text}\" instead of the letter {label}, so you can't "
                f"spell words with {label} any more.\n\nTip: add a new sign (e.g. HELLO) for the phrase instead, "
                "with its own hand shape.\n\nGive the letter this meaning anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.meanings.set(label, text)
        self.refresh_counts()
        self.capture_status.setText(f"{label} now types and says: {text}" if text else f"{label} types its own name again")

    def refresh_counts(self) -> None:
        counts = self.store.counts()
        by_hands = self.store.hand_counts()   # sign -> {1: samples with one hand, 2: with two hands}
        custom = self._custom_signs(counts)
        self._sync_label_combo(custom)
        labels = custom + list(se.TRAINABLE_LABELS)
        self.counts_table.setRowCount(len(labels))
        for row, label in enumerate(labels):
            n = counts.get(label, 0)
            meaning = self.meanings.get(label)
            says = meaning or (urdu.tr("(space)") if label == "SPACE" else urdu.tr("(deletes)") if label == "DELETE"
                               else label if len(label) == 1 else label.lower())
            two = by_hands.get(label, {}).get(2, 0)
            shown = f"{n}  (both hands)" if two and two == n else f"{n}  ({two} with both hands)" if two else str(n)
            a, b, c = QTableWidgetItem(label), QTableWidgetItem(shown), QTableWidgetItem(says)
            color = QColor(GOOD) if n >= se.CustomClassifier.MIN_PER_LABEL else QColor("#8a8a99")
            for item in (a, b):
                item.setForeground(color)
            c.setForeground(QColor(ACCENT) if meaning else QColor("#8a8a99"))
            self.counts_table.setItem(row, 0, a)
            self.counts_table.setItem(row, 1, b)
            self.counts_table.setItem(row, 2, c)
            ur = urdu.urdu_for(label, self.urdu_meanings) if label not in se.RESERVED_LABELS else None
            d = QTableWidgetItem(ur or "–")
            d.setForeground(QColor(ACCENT) if self.urdu_meanings.get(label) else QColor("#8a8a99"))
            self.counts_table.setItem(row, 3, d)
        ready = sum(1 for l in labels if counts.get(l, 0) >= se.CustomClassifier.MIN_PER_LABEL)
        self.train_result.setText(
            f"{ready} sign(s) have enough samples."
            + (f" Current model: {self.recognizer.custom.accuracy:.0%} test accuracy on "
               f"{len(self.recognizer.custom.labels)} signs." if self.recognizer.custom.ready else
               (" Your saved model is from an older version: press Train model again." if self.recognizer.custom.needs_retrain
                else " No trained model yet.")))

    def import_dataset(self) -> None:
        import dataset_import
        dlg = dataset_import.DatasetImportDialog(self.store, self)
        dlg.exec()
        info = dlg.result_info
        if not info:
            return
        self.refresh_counts()
        self.psl_chart.rebuild()
        if info.get("removed"):
            self.statusBar().showMessage(f"Removed imported dataset {info['removed']}. Train the model again.", 10000)
            return
        self.statusBar().showMessage(f"Imported {info['samples']} samples of {info['signs']} signs", 10000)
        if info.get("train"):
            self.train_model()

    def train_model(self) -> None:
        if self.train_worker is not None:
            return
        self.train_btn.setEnabled(False)
        self.train_btn.setText("Training...")
        self.train_worker = TrainWorker(self.store, self.recognizer.custom)
        self.train_worker.done.connect(self._train_done)
        self.train_worker.failed.connect(self._train_failed)
        self.train_worker.start()

    def _train_done(self, result: dict) -> None:
        self.train_worker = None
        self.train_btn.setEnabled(True)
        self.train_btn.setText("🧠 Train model")
        self.recognizer.choose("personal")
        self.recognizer.smoother.reset()
        self._update_mode_label()
        self.refresh_counts()
        skipped = f" Skipped (too few samples): {', '.join(result['skipped'])}." if result["skipped"] else ""
        two = result.get("two_hand_signs") or []
        skipped += f"<br>Two-hand signs: {', '.join(two)}." if two else ""
        weakest = sorted(result["per_sign"].items(), key=lambda kv: kv[1])[:3]
        weak_text = ", ".join(f"{k} {v:.0%}" for k, v in weakest if v < 0.999)
        weak_text = f"<br>Weakest signs: {weak_text} (record more samples of these)." if weak_text else ""
        self.train_result.setText(
            f"<b>Trained on {result['samples']} samples, {len(result['labels'])} signs: "
            f"{result['accuracy']:.0%} test accuracy.</b> Now using your model.{skipped}{weak_text}"
            f"<br>Saved to the training history (Open data folder → training_log.csv).")

    def _train_failed(self, message: str) -> None:
        self.train_worker = None
        self.train_btn.setEnabled(True)
        self.train_btn.setText("🧠 Train model")
        QMessageBox.warning(self, APP_TITLE, message)

    def delete_label_samples(self) -> None:
        label = self.train_label_combo.currentText()
        if QMessageBox.question(self, APP_TITLE, f"Delete all samples of {label}?") == QMessageBox.StandardButton.Yes:
            self.store.delete(label)
            self._new_signs.discard(label)  # your own sign disappears from the list too
            self.refresh_counts()

    def delete_all_samples(self) -> None:
        if QMessageBox.question(self, APP_TITLE, "Delete ALL recorded samples?") == QMessageBox.StandardButton.Yes:
            self.store.delete()
            self._new_signs.clear()
            self.refresh_counts()

    def delete_model(self) -> None:
        if QMessageBox.question(self, APP_TITLE, "Delete your trained model? The app will go back to the standard model (or the built-in templates).") \
                == QMessageBox.StandardButton.Yes:
            self.recognizer.custom.delete()
            self.recognizer.choose("general")
            self._update_mode_label()
            self.refresh_counts()

    # ---------- patients and sessions ----------
    def _main_tab_changed(self, index: int) -> None:
        page = self.main_tabs.widget(index)
        if hasattr(page, "refresh"):
            page.refresh()

    def refresh_patient_combo(self) -> None:
        if self.user is None:
            return
        current = self.patient_combo.currentData()
        self.patient_combo.blockSignals(True)
        self.patient_combo.clear()
        self.patient_combo.addItem(urdu.tr("— choose a patient —"), None)
        for p in self.db.clinic.list_patients(self.user):
            self.patient_combo.addItem(f"{p['name']}  ({'Child' if p['age_group'] == 'child' else 'Adult'})", p["id"])
        idx = self.patient_combo.findData(current)
        self.patient_combo.setCurrentIndex(max(0, idx))
        self.patient_combo.blockSignals(False)

    def toggle_session(self) -> None:
        if self.session_id:
            self.end_session()
            return
        pid = self.patient_combo.currentData()
        if not pid:
            QMessageBox.information(self, APP_TITLE, "Choose a patient first, or add one in the Dashboard.")
            return
        self.start_session(pid)

    def start_session(self, patient_id: int) -> None:
        if self.session_id:
            self.end_session()
        try:
            info = self.db.clinic.get_patient(self.user, patient_id)
            self.session_id = self.db.clinic.start_session(self.user, patient_id)
        except AuthError as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return
        self.session_patient = info
        self.session_modes = set()
        self.session_started = time.time()
        self.break_shown = False
        self.patient_combo.setCurrentIndex(max(0, self.patient_combo.findData(patient_id)))
        self.patient_combo.setEnabled(False)
        self.session_btn.setText("■  End session")
        self.set_child_mode(info["age_group"] == "child")
        self.practice_score = self.practice_streak = self.practice_skipped = 0
        self._update_practice_stats()
        self.clear_sentence()
        self.main_tabs.setCurrentIndex(0)
        self._tick_session()
        if self.worker is None:
            self.start_camera()
        self.statusBar().showMessage(f"Session started for {info['full_name']}: signs and practice are being saved", 5000)

    def end_session(self) -> None:
        if not self.session_id:
            return
        sid, name = self.session_id, self.session_patient["full_name"]
        self.session_id = None
        self.db.clinic.end_session(self.user, sid, ", ".join(sorted(self.session_modes)))
        self.session_patient = None
        self.patient_combo.setEnabled(True)
        self.session_btn.setText("▶  Start session")
        self.session_label.setStyleSheet("")
        self.session_label.setText("  No session: nothing is being recorded")
        self.set_child_mode(False)
        if self.main_tabs.currentWidget() is self.dashboard:
            self.dashboard.refresh()
        self.statusBar().showMessage(f"Session for {name} saved. See it in the Dashboard.", 6000)

    def _tick_session(self) -> None:
        if not self.session_id:
            return
        secs = int(time.time() - self.session_started)
        who = self.session_patient
        group = "Child" if who["age_group"] == "child" else "Adult"
        self.session_label.setStyleSheet(f"color:{GOOD}; font-weight:bold;")
        self.session_label.setText(f"  ● Recording: {who['full_name']} ({group})  {secs // 60:02d}:{secs % 60:02d}")
        if self.child_mode and not self.break_shown and secs >= CHILD_BREAK_MINUTES * 60:
            self.break_shown = True
            self.practice_feedback.setText("🌟 Time for a short break!")
            self.practice_feedback.setStyleSheet(f"color:{ACCENT}; font-size:16pt; font-weight:bold;")
            self.statusBar().showMessage(f"{CHILD_BREAK_MINUTES} minutes so far: time for a short break", 10000)

    def set_child_mode(self, on: bool) -> None:
        self.child_mode = on
        self.child_stars = 0
        size = 150 if on else 110
        self.practice_letter.setStyleSheet(f"color:{ACCENT}; font-size:{size}pt; font-weight:bold; background:transparent;")
        self.practice_letter.setProperty("bigsize", size)
        self.child_banner.setVisible(on)
        self._update_practice_pool()
        self.next_practice_letter()

    # ---------- account ----------
    def change_password(self) -> None:
        if dash.ChangePasswordDialog(self.db, self.user, parent=self).exec():
            save_settings(remember_token="")
            self.statusBar().showMessage("Password changed", 4000)

    def _after_restore(self) -> None:
        """The data was replaced: the current account may not exist in the backup, so sign out without writing."""
        self.session_id = None   # the session belonged to the old data
        save_settings(remember_token="")
        self.logout_message = "Database restored from backup. Please sign in again."
        self.logout(restored=True)

    def logout(self, auto: bool = False, restored: bool = False) -> None:
        if self.logged_out or self.user is None:
            return
        self.logged_out = True
        if not restored:
            self.end_session()
        self.stop_camera()
        if not restored:
            token = load_settings().get("remember_token")
            if token:
                self.db.auth.revoke_token(token)
                save_settings(remember_token="")
            self.db.auth.logout(self.user, auto)
        self.idle.stop()
        self.close()
        self.logout_requested.emit(auto)

    def closeEvent(self, event) -> None:
        if self.user is not None and not self.logged_out:
            self.end_session()
            self.idle.stop()
            self.db.auth.logout(self.user)
        self.stop_camera()
        if self.train_worker is not None:
            self.train_worker.wait(10000)
        super().closeEvent(event)
        if self.user is not None and not self.logged_out:
            QApplication.instance().quit()


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
STYLE = f"""
QWidget {{ background: #15161c; color: #e8e8f0; font-size: 13px; }}
QToolBar {{ background: #1c1d25; border: none; padding: 6px; spacing: 6px; }}
QLabel#video {{ background: #0c0d11; color: #8a8a99; border-radius: 10px; font-size: 16px; }}
QLabel#muted {{ color: #9a9aab; }}
QFrame#card {{ background: #1f2029; border: 1px solid #2c2d38; border-radius: 12px; }}
QFrame#card QLabel {{ background: transparent; }}
QPushButton {{ background: #262733; border: 1px solid #353646; border-radius: 8px; padding: 7px 12px; }}
QPushButton:hover {{ background: #303142; }}
QPushButton:checked {{ background: #3a3b50; border-color: {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT}; color: #111; border: none; font-weight: bold; }}
QPushButton#primary:hover {{ background: #ffa033; }}
QPushButton#primary:disabled {{ background: #6b4a20; color: #333; }}
QPushButton#record:checked {{ background: #b3261e; color: white; border: none; }}
QTabWidget::pane {{ border: 1px solid #2c2d38; border-radius: 8px; padding: 6px; }}
QTabBar::tab {{ background: #1c1d25; padding: 8px 14px; border-top-left-radius: 8px; border-top-right-radius: 8px; }}
QTabBar::tab:selected {{ background: #262733; color: {ACCENT}; }}
QProgressBar {{ background: #262733; border: none; border-radius: 6px; height: 14px; text-align: center; color: #ddd; }}
QProgressBar::chunk {{ background: {WARN}; border-radius: 6px; }}
QProgressBar#hold::chunk {{ background: {GOOD}; }}
QPlainTextEdit#sentence {{ font-size: 18pt; }}
QPlainTextEdit, QComboBox, QSpinBox, QTableWidget {{ background: #1f2029; border: 1px solid #2f3040; border-radius: 8px; padding: 4px; }}
QGroupBox {{ border: 1px solid #2c2d38; border-radius: 10px; margin-top: 12px; padding: 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {ACCENT}; }}
QHeaderView::section {{ background: #262733; border: none; padding: 5px; }}
QStatusBar {{ background: #1c1d25; color: #9a9aab; }}
QSlider::groove:horizontal {{ height: 6px; background: #2f3040; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 16px; margin: -6px 0; border-radius: 8px; }}
"""


def make_app(argv=None) -> QApplication:
    app = QApplication.instance() or QApplication(argv or sys.argv)
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#15161c"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#1f2029"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#e8e8f0"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#e8e8f0"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    app.setPalette(pal)
    app.setStyleSheet(STYLE + dash.EXTRA_STYLE)
    return app


def restart_app() -> None:
    """Start a fresh copy of the app (used after changing the interface language), then quit."""
    from PySide6.QtCore import QProcess
    args = sys.argv[1:] if getattr(sys, "frozen", False) else [os.path.abspath(sys.argv[0])] + sys.argv[1:]
    QProcess.startDetached(sys.executable, args)
    QApplication.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--source", default="0", help="camera index (0, 1, ...) or a video file path")
    parser.add_argument("--demo", action="store_true", help="simulated hand, no camera needed")
    parser.add_argument("--autostart", action="store_true", help="start the camera immediately")
    parser.add_argument("--selftest", action="store_true", help="check that MediaPipe and the models load, then exit")
    args = parser.parse_args()
    if args.selftest:
        from mediapipe.tasks.python.core import mediapipe_c_bindings
        mediapipe_c_bindings.load_raw_library()
        rec = se.Recognizer()
        db = dbm.Database()
        report = (f"MediaPipe library: OK\nRecogniser: {rec.mode}\nDatabase: OK ({db.location}, "
                  f"{len(db.auth.list_users())} account(s))\nData folder: {se.DATA_DIR}\nOutput folder: {se.OUTPUT_DIR}\n")
        print(report)
        with open(os.path.join(se.DATA_DIR, "selftest.txt"), "w", encoding="utf-8") as f:
            f.write(report)
        return
    source = int(args.source) if args.source.isdigit() else args.source
    app = make_app()
    urdu.install(app, load_settings().get("language", "en"))   # English or اردو interface
    app.setQuitOnLastWindowClosed(False)   # signing out closes the window, then the sign-in screen comes back
    db = dbm.Database()
    db.clinic.close_open_sessions()        # in case the PC lost power during a session
    try:
        db.auto_backup()                   # one automatic backup per day, newest 7 kept
    except OSError:
        pass
    windows = []

    def sign_in(message: str = "") -> bool:
        user = None
        token = load_settings().get("remember_token")
        if token and not message:
            user = db.auth.login_with_token(token)
            if user is None:
                save_settings(remember_token="")
        if user is None:
            dlg = dash.AuthDialog(db, message)
            if not dlg.exec():
                return False
            user = dlg.user
            if dlg.remember:
                save_settings(remember_token=db.auth.create_token(user))
        if user.must_change_password:
            if not dash.ChangePasswordDialog(db, user, forced=True).exec():
                return False
            user = db.auth.get(user.id)
        win = MainWindow(source=source, demo=args.demo, db=db, user=user)
        win.logout_requested.connect(lambda auto: QTimer.singleShot(0, lambda: after_logout(auto, win.logout_message)))
        windows[:] = [win]
        win.show()
        if args.demo or args.autostart or load_settings().get("auto_start", True):
            QTimer.singleShot(600, win.start_camera)
        return True

    def after_logout(auto: bool, message: str = "") -> None:
        msg = message or (f"!You were signed out after {dbm.AUTO_LOGOUT_MINUTES} minutes without activity." if auto
                          else "You have signed out.")
        if not sign_in(msg):
            app.quit()

    if not sign_in():
        return
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
