"""
Sign language recognition engine (no GUI code).
Developed by Muhammad Talha.

Pieces:
    HandTracker        MediaPipe Hand Landmarker (21 points per hand, up to 2 hands, Tasks API)
    order_hands        Puts two hands in a fixed order (left of the picture first)
    hand_shape         Finger folds, thumb position, pinch and finger gap of a hand
    classify_rules     Built-in letters: the hand is compared with a template per letter
    CustomClassifier   Neural network (scikit-learn MLP) trained on YOUR hand
    SampleStore        Recorded training samples (data/samples.csv), one or two hands per row
    PredictionSmoother Fading scores + "hold steady" before a sign is typed
    SentenceBuilder    Builds the text (letters, word signs, space, delete)
    synthesize_hand    Simulated hand for demo mode and tests
"""

from __future__ import annotations

import csv
import glob
import math
import json
import os
import re
import sys
import threading
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# When packaged as an installed program (PyInstaller), the program files are read-only, so
# the user's own data goes to their AppData folder and saved files to their Documents folder.
FROZEN = bool(getattr(sys, "frozen", False))
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))   # program files
if FROZEN:
    USER_DIR = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "SignLanguageRecognition")
    OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Documents", "Sign Language Recognition")
else:
    USER_DIR = BASE_DIR
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
BUNDLED_MODEL_DIR = os.path.join(BASE_DIR, "models")   # files shipped with the program
MODEL_DIR = os.path.join(USER_DIR, "models")           # files the app writes (your trained model)
DATA_DIR = os.path.join(USER_DIR, "data")
SCREENSHOT_DIR = os.path.join(OUTPUT_DIR, "screenshots")
RECORDING_DIR = os.path.join(OUTPUT_DIR, "recordings")
EXPORT_DIR = os.path.join(OUTPUT_DIR, "sentences")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

HAND_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
BUNDLED_HAND_MODEL_PATH = os.path.join(BUNDLED_MODEL_DIR, "hand_landmarker.task")
GENERAL_MODEL_PATH = os.path.join(BUNDLED_MODEL_DIR, "general_model.joblib")  # standard model, trained on many signers
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
CUSTOM_MODEL_PATH = os.path.join(MODEL_DIR, "custom_classifier.joblib")
SAMPLES_PATH = os.path.join(DATA_DIR, "samples.csv")
TRAINING_LOG_PATH = os.path.join(DATA_DIR, "training_log.csv")   # one row per training run
MEANINGS_PATH = os.path.join(DATA_DIR, "sign_meanings.json")      # what each sign types and says

for _d in (MODEL_DIR, DATA_DIR, OUTPUT_DIR, SCREENSHOT_DIR, RECORDING_DIR, EXPORT_DIR):
    os.makedirs(_d, exist_ok=True)

LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
MOTION_LETTERS = {"J", "Z"}  # need movement: a single-frame classifier cannot see them
STATIC_LETTERS = [l for l in LETTERS if l not in MOTION_LETTERS]
CONTROL_GESTURES = ["SPACE", "DELETE"]  # can be trained in the Train tab
TRAINABLE_LABELS = STATIC_LETTERS + CONTROL_GESTURES
NON_TYPING = {"UNKNOWN", "NOTHING", "IDLE"}
RESERVED_LABELS = NON_TYPING | set(CONTROL_GESTURES)
_URDU_CHARS = "\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"
_SIGN_NAME_RE = re.compile(rf"^[A-Z0-9{_URDU_CHARS}][A-Z0-9{_URDU_CHARS} '\-]{{1,23}}$")   # English or Urdu names
_URDU_LETTER_RE = re.compile(rf"^[{_URDU_CHARS}]$")


def clean_sign_name(name: str) -> str:
    """Validate a user-made sign name (a word or short phrase such as HELLO or THANK YOU).

    Returns the cleaned upper-case name, or raises ValueError with a message for the user."""
    cleaned = " ".join(str(name).split()).upper()
    if len(cleaned) == 1 and cleaned in LETTERS:
        return cleaned  # an existing letter: fine, just re-record it
    if _URDU_LETTER_RE.match(cleaned):
        return cleaned  # a single Urdu letter, e.g. ب
    if cleaned in RESERVED_LABELS:
        raise ValueError(f"\"{cleaned}\" is a reserved name. Please choose another one.")
    if not _SIGN_NAME_RE.match(cleaned):
        raise ValueError("Use 2–24 characters: English or Urdu letters, numbers, spaces, ' or -  (for example HELLO, THANK YOU or شکریہ).")
    return cleaned

# 21-point hand skeleton (MediaPipe numbering)
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ---------------------------------------------------------------------------
# Hand landmark model
# ---------------------------------------------------------------------------
def ensure_hand_model(progress: Optional[Callable[[str], None]] = None) -> str:
    """Return the path of hand_landmarker.task: the copy shipped with the program if there is
    one, otherwise download it (~8 MB) the first time."""
    if os.path.exists(BUNDLED_HAND_MODEL_PATH) and os.path.getsize(BUNDLED_HAND_MODEL_PATH) > 1_000_000:
        return BUNDLED_HAND_MODEL_PATH
    if os.path.exists(HAND_MODEL_PATH) and os.path.getsize(HAND_MODEL_PATH) > 1_000_000:
        return HAND_MODEL_PATH
    if progress:
        progress("Downloading MediaPipe hand model (about 8 MB, first run only)...")
    tmp = HAND_MODEL_PATH + ".part"
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
        os.replace(tmp, HAND_MODEL_PATH)
    except Exception as exc:  # pragma: no cover - network dependent
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(
            "Could not download the hand model. Check your internet connection, or download it "
            f"manually from:\n{HAND_MODEL_URL}\nand save it as:\n{HAND_MODEL_PATH}\n\n({exc})"
        ) from exc
    return HAND_MODEL_PATH


@dataclass
class HandObservation:
    landmarks: np.ndarray  # (21, 3) normalised x, y in [0, 1], z relative depth
    handedness: str        # "Left" / "Right"
    score: float           # handedness confidence


class HandTracker:
    """Thin wrapper around MediaPipe HandLandmarker in VIDEO mode."""

    def __init__(self, num_hands: int = 2, min_detection: float = 0.6, min_tracking: float = 0.5,
                 progress: Optional[Callable[[str], None]] = None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = ensure_hand_model(progress)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_detection,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_rgb: np.ndarray) -> List[HandObservation]:
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts:  # timestamps must strictly increase
            ts = self._last_ts + 1
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        result = self._landmarker.detect_for_video(image, ts)
        hands: List[HandObservation] = []
        for i, lm_list in enumerate(result.hand_landmarks):
            pts = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
            label, score = "Unknown", 0.0
            if i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                label, score = cat.category_name or "Unknown", float(cat.score)
            hands.append(HandObservation(pts, label, score))
        return hands

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Two hands: fixed order and one array for both
# ---------------------------------------------------------------------------
MAX_HANDS = 2
HAND_POINTS = 21


def order_hands(hands: List["HandObservation"]) -> List["HandObservation"]:
    """At most two hands, sorted by where the wrist is in the picture (left of the picture first).

    The picture position is used instead of MediaPipe's Left/Right label because that label
    can flicker from frame to frame; the position of two hands does not."""
    return sorted(hands, key=lambda h: float(h.landmarks[WRIST][0]))[:MAX_HANDS]


def pack_hands(hand_landmarks: List[np.ndarray]) -> np.ndarray:
    """One (42, 3) array for up to two hands: rows 0-20 = first hand, rows 21-41 = second hand.
    With one hand the second half is NaN. The hands must already be in order (order_hands)."""
    out = np.full((MAX_HANDS * HAND_POINTS, 3), np.nan, np.float32)
    for i, lm in enumerate(hand_landmarks[:MAX_HANDS]):
        out[i * HAND_POINTS:(i + 1) * HAND_POINTS] = np.asarray(lm, np.float32).reshape(HAND_POINTS, 3)
    return out


def pack_observations(hands: List["HandObservation"]) -> np.ndarray:
    """order_hands + pack_hands in one step."""
    return pack_hands([h.landmarks for h in order_hands(hands)])


def pack_mediapipe_result(result) -> Optional[np.ndarray]:
    """Packed (42, 3) array from a MediaPipe HandLandmarker result (image mode), or None if no hand."""
    hands = [np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32) for lms in result.hand_landmarks]
    if not hands:
        return None
    hands.sort(key=lambda lm: float(lm[WRIST][0]))
    return pack_hands(hands)


def split_hands(landmarks: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """(first hand, second hand or None) from a (21, 3) one-hand array or a packed (42, 3) array."""
    lm = np.asarray(landmarks, np.float32).reshape(-1, 3)
    first = lm[:HAND_POINTS]
    if len(lm) < 2 * HAND_POINTS:
        return first, None
    second = lm[HAND_POINTS:2 * HAND_POINTS]
    return first, (None if np.isnan(second).any() else second)


def hand_count(landmarks: np.ndarray) -> int:
    return 1 + (split_hands(landmarks)[1] is not None)


# ---------------------------------------------------------------------------
# Hand shape, built-in letters and features
# ---------------------------------------------------------------------------
WRIST = 0  # landmark numbers follow the MediaPipe hand model
FINGER_CHAINS = {          # root, joint, joint, tip
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FOUR_FINGERS = ("index", "middle", "ring", "pinky")
PALM_POINTS = (0, 5, 9, 13, 17)


# ---------------------------------------------------------------------------
# Shape measurements
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    return v / (float(np.linalg.norm(v)) + 1e-6)


def _turn(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees between two direction vectors (0 = same direction)."""
    return math.degrees(math.acos(float(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0))))


def joint_turns(lm: np.ndarray) -> Dict[str, Tuple[float, float, float]]:
    """How much each finger turns at its three joints (degrees)."""
    out = {}
    for name, (r, j1, j2, tip) in FINGER_CHAINS.items():
        before = lm[r] - lm[WRIST]
        out[name] = (_turn(before, lm[j1] - lm[r]), _turn(lm[j1] - lm[r], lm[j2] - lm[j1]),
                     _turn(lm[j2] - lm[j1], lm[tip] - lm[j2]))
    return out


def palm_size(lm: np.ndarray) -> float:
    length = float(np.linalg.norm(lm[9] - lm[WRIST]))
    width = float(np.linalg.norm(lm[17] - lm[5]))
    return 0.5 * (length + width / 0.55) + 1e-6


def hand_shape(landmarks: np.ndarray) -> Dict:
    """Simple, readable description of a hand pose used by the built-in templates."""
    lm = np.asarray(landmarks, np.float32).reshape(21, 3)
    size = palm_size(lm)
    turns = joint_turns(lm)
    fold = {f: float(np.clip(sum(turns[f]) / 210.0, 0.0, 1.0)) for f in FOUR_FINGERS}

    across_axis = _unit(lm[17] - lm[5])                     # index knuckle -> pinky knuckle
    thumb_tip = lm[4]
    reach = float(np.dot(thumb_tip - lm[5], across_axis)) / size
    if reach > 0.10:
        thumb = "across"
    elif reach < -0.38:
        thumb = "out"
    else:
        thumb = "side"

    return {
        "fold": fold,
        "thumb": thumb,
        "pinch": float(np.linalg.norm(thumb_tip - lm[8])) / size < 0.28,
        "gap": float(np.linalg.norm(lm[8] - lm[12])) / size,   # index tip to middle tip
    }


# ---------------------------------------------------------------------------
# Built-in letters: each one is a template the measured shape is compared with
# ---------------------------------------------------------------------------
S, H, F = 0.08, 0.64, 0.98   # straight, half bent, folded
LETTER_TEMPLATES: Dict[str, Dict] = {
    #        index, middle, ring, pinky        thumb            extra checks
    "A": {"fold": (F, F, F, F), "thumb": "side"},
    "B": {"fold": (S, S, S, S), "thumb": "across"},
    "C": {"fold": (H, H, H, H), "thumb": "side", "pinch": False},
    "D": {"fold": (S, F, F, F), "thumb": "across"},
    "E": {"fold": (0.84, 0.84, 0.84, 0.84), "thumb": "across"},
    "F": {"fold": (H, S, S, S), "pinch": True},
    "I": {"fold": (F, F, F, S), "thumb": "across"},
    "K": {"fold": (S, S, F, F), "thumb": "side"},
    "L": {"fold": (S, F, F, F), "thumb": "out"},
    "O": {"fold": (H, H, H, H), "pinch": True},
    "R": {"fold": (S, S, F, F), "thumb": "across", "gap": (0.0, 0.25)},
    "S": {"fold": (F, F, F, F), "thumb": "across"},
    "U": {"fold": (S, S, F, F), "thumb": "across", "gap": (0.25, 0.38)},
    "V": {"fold": (S, S, F, F), "thumb": "across", "gap": (0.38, 9.0)},
    "W": {"fold": (S, S, S, F), "thumb": "across"},
    "X": {"fold": (H, F, F, F), "thumb": "across", "pinch": False},
    "Y": {"fold": (F, F, F, S), "thumb": "out"},
    "NOTHING": {"fold": (S, S, S, S), "thumb": "out"},  # relaxed open hand
}
RULE_LETTERS = sorted(k for k in LETTER_TEMPLATES if len(k) == 1)


def template_score(shape: Dict, template: Dict) -> float:
    folds = np.array([shape["fold"][f] for f in FOUR_FINGERS])
    target = np.array(template["fold"])
    score = 1.0 - 1.6 * float(np.mean(np.abs(folds - target)))
    if "thumb" in template and template["thumb"] != shape["thumb"]:
        score -= 0.30
    if "pinch" in template and template["pinch"] != shape["pinch"]:
        score -= 0.35
    if "gap" in template:
        lo, hi = template["gap"]
        if not lo <= shape["gap"] < hi:
            score -= 0.25
    return score


def classify_rules(landmarks: np.ndarray) -> Tuple[str, float]:
    """Compare the hand with every letter template and return the closest one.
    The templates are one-hand letters, so with two hands only the first hand is used."""
    shape = hand_shape(split_hands(landmarks)[0])
    ranked = sorted(((template_score(shape, t), name) for name, t in LETTER_TEMPLATES.items()), reverse=True)
    best_score, best = ranked[0]
    runner_up = ranked[1][0]
    if best_score < 0.55:
        return "UNKNOWN", 0.25
    margin = best_score - runner_up
    confidence = float(np.clip(0.45 + 0.5 * best_score + 0.6 * margin, 0.0, 0.98))
    return best, confidence


# ---------------------------------------------------------------------------
# Feature vectors for the trainable model
#   version 2: one hand, 93 values               (models made before two-hand support)
#   version 3: one or two hands, 194 values      (93 + 93 + 2 + 6)
# ---------------------------------------------------------------------------
FEATURE_VERSION = 3
HAND_FEATURES = 93
RELATION_FEATURES = 6
TWO_HAND_FEATURES = 2 * HAND_FEATURES + 2 + RELATION_FEATURES   # 194


def extract_feature_vector(landmarks: np.ndarray) -> np.ndarray:
    """93 numbers describing a hand, independent of where it is and how big it is:
    63  landmark positions relative to the palm centre, divided by palm size
    15  joint turn angles (3 per finger), divided by 180
     5  fingertip distances from the palm centre
     4  thumb-tip distances to the other four fingertips
     6  palm direction: index->pinky knuckle axis and wrist->middle knuckle axis
    """
    lm = np.asarray(landmarks, np.float32).reshape(21, 3)
    size = palm_size(lm)
    centre = lm[list(PALM_POINTS)].mean(axis=0)
    positions = ((lm - centre) / size).reshape(-1)
    turns = joint_turns(lm)
    angles = np.array([a / 180.0 for f in FINGER_CHAINS for a in turns[f]], np.float32)
    tips = [FINGER_CHAINS[f][3] for f in FINGER_CHAINS]
    tip_reach = np.array([np.linalg.norm(lm[t] - centre) / size for t in tips], np.float32)
    thumb_gaps = np.array([np.linalg.norm(lm[4] - lm[t]) / size for t in tips[1:]], np.float32)
    axes = np.concatenate([_unit(lm[17] - lm[5]), _unit(lm[9] - lm[WRIST])]).astype(np.float32)
    return np.concatenate([positions, angles, tip_reach, thumb_gaps, axes]).astype(np.float32)


def hand_relation(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """6 numbers describing where the second hand is compared with the first, in "palm sizes":
    3  palm-centre offset (x, y, z)
    1  distance between the palm centres
    1  closest fingertip-to-fingertip distance (are the hands touching?)
    1  size of the second palm compared with the first (one hand nearer the camera?)
    """
    size = 0.5 * (palm_size(first) + palm_size(second))
    c1 = first[list(PALM_POINTS)].mean(axis=0)
    c2 = second[list(PALM_POINTS)].mean(axis=0)
    offset = (c2 - c1) / size
    tips = [FINGER_CHAINS[f][3] for f in FINGER_CHAINS]
    touch = min(float(np.linalg.norm(first[a] - second[b])) for a in tips for b in tips) / size
    ratio = palm_size(second) / palm_size(first)
    return np.array([*offset, float(np.linalg.norm(offset)), touch, ratio], np.float32)


def extract_two_hand_features(landmarks: np.ndarray) -> np.ndarray:
    """194 numbers for one OR two hands, so letters (one hand) and word signs (two hands)
    go through the same model:
      93  first hand   (extract_feature_vector)
      93  second hand  (zeros when there is only one hand)
       2  which hands are present (1/0, 1/0)
       6  where the second hand is compared with the first (zeros with one hand)
    """
    first, second = split_hands(landmarks)
    f1 = extract_feature_vector(first)
    if second is None:
        f2 = np.zeros(HAND_FEATURES, np.float32)
        present = np.array([1.0, 0.0], np.float32)
        rel = np.zeros(RELATION_FEATURES, np.float32)
    else:
        f2 = extract_feature_vector(second)
        present = np.array([1.0, 1.0], np.float32)
        rel = hand_relation(first, second)
    return np.concatenate([f1, f2, present, rel]).astype(np.float32)


def aspect_correct(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """MediaPipe gives x as a fraction of the frame width and y of the height, so on a
    16:9 camera a hand looks stretched sideways. Rescale x to real proportions.
    Works for one hand (21, 3) or a packed pair (42, 3)."""
    lm = np.array(landmarks, dtype=np.float32).reshape(-1, 3).copy()
    lm[:, 0] *= width / float(height)
    return lm


def mirror_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Mirror the picture: a right hand becomes a left hand (used to double the training data).
    With two hands, they also swap places, so the first hand is still the one on the left."""
    first, second = split_hands(landmarks)
    flip = lambda lm: np.column_stack([1.0 - lm[:, 0], lm[:, 1], lm[:, 2]]).astype(np.float32)
    if second is None:
        out = flip(first)
        return out if np.asarray(landmarks).reshape(-1, 3).shape[0] == HAND_POINTS else pack_hands([out])
    return pack_hands([flip(second), flip(first)])


# ---------------------------------------------------------------------------
# Your own trained classifier
# ---------------------------------------------------------------------------
ONE_HAND_ROW = 1 + HAND_POINTS * 3            # label + 63 values  (the original format)
TWO_HAND_ROW = 1 + MAX_HANDS * HAND_POINTS * 3  # label + 126 values (first hand, then second hand)


def parse_sample_row(row: List[str]) -> Optional[Tuple[str, np.ndarray]]:
    """(label, packed (42, 3) landmarks) from one CSV row of either format, or None if the row is broken."""
    if len(row) not in (ONE_HAND_ROW, TWO_HAND_ROW):
        return None
    try:
        values = np.array(row[1:], dtype=np.float32).reshape(-1, HAND_POINTS, 3)
    except ValueError:
        return None
    return row[0], pack_hands(list(values))


class SampleStore:
    """Training samples: one CSV row per frame.
    One hand:  label + 63 raw landmark values  (same as before two-hand support, so old files still load)
    Two hands: label + 126 values: the first hand (left of the picture), then the second hand.

    Your own recordings are in samples.csv. Imported datasets each have their own file in imported/
    (e.g. imported/psl.csv), so importing again replaces only that dataset and never your recordings.
    load(), counts() and training read all of them together."""

    HEADER = ["label"] + [f"{a}{i}" for i in range(MAX_HANDS * HAND_POINTS) for a in "xyz"]

    def __init__(self, path: str = SAMPLES_PATH, imported_dir: Optional[str] = None):
        self.path = path
        self.imported_dir = imported_dir or os.path.join(os.path.dirname(path) or ".", "imported")
        self._lock = threading.Lock()

    @staticmethod
    def _row(label: str, landmarks: np.ndarray) -> list:
        first, second = split_hands(landmarks)
        values = first.reshape(-1) if second is None else np.concatenate([first.reshape(-1), second.reshape(-1)])
        return [label] + [f"{v:.5f}" for v in values]

    def files(self) -> List[str]:
        """samples.csv first, then each imported dataset."""
        extra = sorted(glob.glob(os.path.join(self.imported_dir, "*.csv"))) if os.path.isdir(self.imported_dir) else []
        return [self.path] + extra

    def add(self, label: str, landmarks: np.ndarray) -> None:
        row = self._row(label, landmarks)
        with self._lock:
            new = not os.path.exists(self.path)
            with open(self.path, "a", newline="", encoding="utf-8") as f:   # UTF-8: Urdu sign names
                w = csv.writer(f)
                if new:
                    w.writerow(self.HEADER)
                w.writerow(row)

    def write_import(self, name: str, items) -> str:
        """Save an imported dataset as imported/<name>.csv, replacing an earlier import of the same name."""
        os.makedirs(self.imported_dir, exist_ok=True)
        path = os.path.join(self.imported_dir, f"{name}.csv")
        with self._lock:
            with open(path + ".part", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(self.HEADER)
                for label, landmarks in items:
                    w.writerow(self._row(label, landmarks))
            os.replace(path + ".part", path)
        return path

    def imports(self) -> Dict[str, int]:
        """Imported datasets and how many samples each holds."""
        out = {}
        for path in self.files()[1:]:
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                out[os.path.splitext(os.path.basename(path))[0]] = max(0, sum(1 for _ in f) - 1)
        return out

    def remove_import(self, name: str) -> None:
        path = os.path.join(self.imported_dir, f"{name}.csv")
        if os.path.exists(path):
            os.remove(path)

    def load(self) -> Tuple[List[str], np.ndarray]:
        """Labels and an (N, 42, 3) array; for one-hand samples rows 21-41 are NaN."""
        labels: List[str] = []
        rows: List[np.ndarray] = []
        empty = np.empty((0, MAX_HANDS * HAND_POINTS, 3), np.float32)
        with self._lock:
            for path in self.files():
                if not os.path.exists(path):
                    continue
                with open(path, newline="", encoding="utf-8", errors="replace") as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for r in reader:
                        parsed = parse_sample_row(r)
                        if parsed:
                            labels.append(parsed[0])
                            rows.append(parsed[1])
        return labels, (np.stack(rows) if rows else empty)

    def hand_counts(self) -> Dict[str, Counter]:
        """For each sign: how many samples were recorded with 1 hand and with 2 hands."""
        labels, lms = self.load()
        out: Dict[str, Counter] = {}
        for l, x in zip(labels, lms):
            out.setdefault(l, Counter())[hand_count(x)] += 1
        return out

    def counts(self) -> Counter:
        return Counter(self.load()[0])

    def delete(self, label: Optional[str] = None) -> None:
        """Delete one label's samples (from your recordings and imports), or everything when label is None."""
        with self._lock:
            for path in self.files():
                if not os.path.exists(path):
                    continue
                if label is None:
                    os.remove(path)
                    continue
                with open(path, newline="", encoding="utf-8", errors="replace") as f:
                    rows = list(csv.reader(f))
                body = [r for r in rows[1:] if r and r[0] != label]
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(rows[0] if rows else self.HEADER)
                    w.writerows(body)


def log_training(result: Dict) -> None:
    """Add one row to data/training_log.csv: when, how many samples and signs, overall and
    per-sign test accuracy. Opens in Excel; the newest run is the last row."""
    new = not os.path.exists(TRAINING_LOG_PATH)
    per_sign = "; ".join(f"{k} {v:.0%}" for k, v in sorted(result["per_sign"].items()))
    with open(TRAINING_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date_time", "samples", "signs", "test_accuracy", "per_sign_accuracy", "skipped"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), result["samples"], len(result["labels"]),
                    f"{result['accuracy']:.1%}", per_sign, " ".join(result["skipped"])])


class CustomClassifier:
    """Small neural network (scikit-learn MLP) trained on your own recorded samples."""

    MIN_PER_LABEL = 20

    def __init__(self, path: str = CUSTOM_MODEL_PATH):
        self.path = path
        self.model = None
        self.labels: List[str] = []
        self.accuracy: Optional[float] = None
        self.needs_retrain = False
        self.features = FEATURE_VERSION   # feature version the loaded model was trained with
        self.load()

    @property
    def ready(self) -> bool:
        return self.model is not None

    @property
    def two_hand(self) -> bool:
        """True if this model understands two-hand signs (trained after two-hand support was added)."""
        return self.features >= 3

    def load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            import joblib
            data = joblib.load(self.path)
            version = data.get("features")
            if version not in (2, FEATURE_VERSION):
                self.needs_retrain = True  # made by a much older version of the app: train again
                return
            self.model, self.labels, self.accuracy = data["model"], data["labels"], data.get("accuracy")
            self.features = version
            # A version-2 model (one hand only) still works for letters; train again to add two-hand signs.
            self.needs_retrain = version != FEATURE_VERSION
        except Exception:
            self.model = None

    def features_for(self, landmarks: np.ndarray) -> np.ndarray:
        """The feature vector this model expects (one hand for old models, one or two hands for new ones)."""
        if self.features >= 3:
            return extract_two_hand_features(landmarks)
        return extract_feature_vector(split_hands(landmarks)[0])

    def train(self, labels: List[str], landmarks: np.ndarray) -> Dict:
        from sklearn.model_selection import train_test_split
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        import joblib

        counts = Counter(labels)
        usable = sorted(l for l, n in counts.items() if n >= self.MIN_PER_LABEL)
        if len(usable) < 2:
            raise ValueError(f"Record at least {self.MIN_PER_LABEL} samples for at least 2 letters first.")
        keep = [i for i, l in enumerate(labels) if l in usable]
        kept_labels = [labels[i] for i in keep]
        # Split the recorded samples FIRST, then add each sample's mirror image (the other hand)
        # on the same side, so a sample and its mirror never end up one in training, one in testing.
        tr_idx, va_idx = train_test_split(keep, test_size=0.2, random_state=42, stratify=kept_labels)

        def features(indices):
            X, y = [], []
            for i in indices:
                X.append(extract_two_hand_features(landmarks[i])); y.append(labels[i])
                X.append(extract_two_hand_features(mirror_landmarks(landmarks[i]))); y.append(labels[i])
            return np.array(X), np.array(y)

        x_tr, y_tr = features(tr_idx)
        x_va, y_va = features(va_idx)
        X, y = np.concatenate([x_tr, x_va]), np.concatenate([y_tr, y_va])
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800, early_stopping=True,
                          n_iter_no_change=25, random_state=42),
        )
        model.fit(x_tr, y_tr)
        predicted = model.predict(x_va)
        accuracy = float(np.mean(predicted == y_va))
        per_sign = {l: float(np.mean(predicted[y_va == l] == l)) for l in usable}
        model.fit(X, y)  # final model uses all data
        joblib.dump({"model": model, "labels": usable, "accuracy": accuracy, "features": FEATURE_VERSION}, self.path)
        self.needs_retrain = False
        self.features = FEATURE_VERSION
        self.model, self.labels, self.accuracy = model, usable, accuracy
        skipped = sorted(l for l, n in counts.items() if n < self.MIN_PER_LABEL)
        two_hand_signs = sorted({labels[i] for i in keep if hand_count(landmarks[i]) == 2})
        result = {"accuracy": accuracy, "labels": usable, "skipped": skipped, "samples": len(keep),
                  "per_sign": per_sign, "two_hand_signs": two_hand_signs}
        if self.path == CUSTOM_MODEL_PATH:
            log_training(result)
        return result

    def predict(self, landmarks: np.ndarray, alphabet: str = "both") -> Tuple[str, float]:
        """landmarks: one hand (21, 3) or a packed pair (42, 3) from pack_observations().
        alphabet: "both", "asl" (no PSL signs) or "psl" (only PSL signs, plus SPACE/DELETE)."""
        probs = self.model.predict_proba(self.features_for(landmarks).reshape(1, -1))[0]
        if alphabet != "both":
            keep = np.array([sign_allowed(str(c), alphabet) for c in self.model.classes_])
            if not keep.any():
                return "UNKNOWN", 0.0
            probs = np.where(keep, probs, 0.0)
            probs = probs / max(probs.sum(), 1e-9)
        i = int(np.argmax(probs))
        return str(self.model.classes_[i]), float(probs[i])

    def has_alphabet(self, alphabet: str) -> bool:
        return self.ready and any(sign_allowed(str(c), alphabet) and c not in RESERVED_LABELS
                                  for c in self.model.classes_)

    def delete(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)
        self.model, self.labels, self.accuracy = None, [], None


# ---------------------------------------------------------------------------
# Smoothing & sentence
# ---------------------------------------------------------------------------
class PredictionSmoother:
    """Decides when a sign has been held long enough to type it.

    Every frame, each sign's score fades a little and the sign just seen gains its
    confidence. The sign with the highest score is the "leader". Once the same leader
    has stayed in front for ``stability_frames`` frames, it is committed once; it can
    only be committed again after the hand changes to something else.
    """

    FADE = 0.8           # how much of the old scores is kept each frame
    MIN_SHARE = 0.6      # leader must own this share of all scores to count as steady

    def __init__(self, confidence_threshold: float = 0.5, stability_frames: int = 10):
        self.confidence_threshold = confidence_threshold
        self.stability_frames = stability_frames
        self.reset()

    def reset(self) -> None:
        self.scores: Dict[str, float] = {}
        self.leader: Optional[str] = None
        self.frames_in_front = 0
        self.typed_this_hold = False

    def update(self, label: str, confidence: float) -> Tuple[str, float, float, Optional[str]]:
        """Returns (current leader, steadiness 0-1, hold progress 0-1, sign to type or None)."""
        seen = label if confidence >= self.confidence_threshold else "UNKNOWN"
        for key in list(self.scores):
            self.scores[key] *= self.FADE
            if self.scores[key] < 0.01:
                del self.scores[key]
        self.scores[seen] = self.scores.get(seen, 0.0) + max(confidence, 0.3)

        front = max(self.scores, key=self.scores.get)
        share = self.scores[front] / sum(self.scores.values())
        if front != self.leader:
            self.leader, self.frames_in_front, self.typed_this_hold = front, 0, False
        if share >= self.MIN_SHARE:
            self.frames_in_front += 1

        typing = front not in NON_TYPING
        progress = min(1.0, self.frames_in_front / max(1, self.stability_frames)) if typing else 0.0
        to_type = None
        if typing and not self.typed_this_hold and self.frames_in_front >= self.stability_frames:
            to_type, self.typed_this_hold = front, True
        if self.typed_this_hold:
            progress = 1.0
        return front, share, progress, to_type


class MeaningStore:
    """What a sign types and says when it is recognised, e.g. STOP -> "Stop, Ruko, Don't go".
    Signs without a meaning type their own name (a letter, or a word sign such as HELLO)."""

    def __init__(self, path: str = MEANINGS_PATH):
        self.path = path
        self._data: Dict[str, str] = {}
        try:
            with open(path, encoding="utf-8") as f:
                self._data = {str(k): str(v) for k, v in json.load(f).items() if str(v).strip()}
        except (OSError, ValueError):
            self._data = {}

    def get(self, sign: str) -> Optional[str]:
        return self._data.get(sign)

    def set(self, sign: str, meaning: str) -> None:
        meaning = " ".join(meaning.split())
        if meaning:
            self._data[sign] = meaning
        else:
            self._data.pop(sign, None)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def remove(self, sign: str) -> None:
        if sign in self._data:
            self.set(sign, "")


class SentenceBuilder:
    """Turns typed signs into readable text.

    Letters join into words, SPACE ends a word, DELETE removes the last character,
    and your own word signs (e.g. HELLO) are inserted as whole words. The first word
    of the text is capitalised, as is the first letter after each space.
    """

    def __init__(self, meanings: Optional["MeaningStore"] = None, urdu_meanings=None):
        self.meanings = meanings
        self.urdu_meanings = urdu_meanings   # urdu.UrduMeaningStore: your own Urdu text for signs
        self.language = "en"                  # "ur": signs type Urdu words (see urdu.urdu_for)
        self._text = ""
        self.capitalize_next = True
        self.history: deque = deque(maxlen=200)

    @property
    def sentence(self) -> str:
        return self._text

    @sentence.setter
    def sentence(self, value: str) -> None:
        self._text = value

    def _end_word(self) -> None:
        if self._text and not self._text.endswith(" "):
            self._text += " "

    def urdu_text(self, sign: str) -> Optional[str]:
        """What the sign types in Urdu mode, or None to fall back to the English behaviour."""
        if self.language != "ur" or sign in RESERVED_LABELS:
            return None
        import urdu
        return urdu.urdu_for(sign, self.urdu_meanings)

    def add(self, sign: str) -> None:
        text = self.urdu_text(sign)
        if text:
            if _URDU_LETTER_RE.match(text):     # an Urdu letter joins the word being spelled, like a letter
                self._text += text
            else:
                self._end_word()
                self._text += text + " "
            self.capitalize_next = False
            self.history.append((sign, time.time()))
            return
        meaning = self.meanings.get(sign) if self.meanings and sign not in RESERVED_LABELS else None
        if meaning:  # the sign has a meaning of its own, e.g. STOP -> "Stop, Ruko, Don't go"
            self._end_word()
            self._text += meaning + " "
            self.capitalize_next = False
            self.history.append((sign, time.time()))
            return
        if sign == "SPACE":
            self._end_word()
            self.capitalize_next = True
        elif sign == "DELETE":
            self._text = self._text[:-1]
        elif len(sign) == 1 and sign.isalpha():
            self._text += sign.upper() if self.capitalize_next else sign.lower()
            self.capitalize_next = False
        elif len(sign) > 1 and sign not in RESERVED_LABELS:
            words = ["I" if w == "i" else w for w in sign.lower().split()]
            if self.capitalize_next and not self._text.strip():
                words[0] = words[0][:1].upper() + words[0][1:]
            self._end_word()
            self._text += " ".join(words) + " "
            self.capitalize_next = False
        self.history.append((sign, time.time()))

    def clear(self) -> None:
        self._text = ""
        self.capitalize_next = True

    def export(self) -> str:
        name = time.strftime("sentence_%Y%m%d_%H%M%S.txt")
        path = os.path.join(EXPORT_DIR, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self._text)
        return path


def is_psl_label(label: str) -> bool:
    """PSL signs are named "PSL ..." or written in Urdu."""
    return label.upper().startswith("PSL ") or bool(re.search(f"[{_URDU_CHARS}]", label))


def sign_allowed(label: str, alphabet: str) -> bool:
    if alphabet == "both" or label in RESERVED_LABELS:
        return True
    return is_psl_label(label) == (alphabet == "psl")


class Recognizer:
    """Chooses the classifier and smooths results. Order of preference:
    your own trained model, then the standard model shipped with the app, then the
    built-in letter templates (which always work, with no model at all)."""

    def __init__(self):
        self.custom = CustomClassifier()                       # trained in the Train tab
        self.general = CustomClassifier(GENERAL_MODEL_PATH)    # shipped with the app (may be absent)
        self.use_custom = self.custom.ready
        self.use_general = True
        self.alphabet = "both"      # "asl", "psl" or "both": which signs may be recognised
        self.smoother = PredictionSmoother()

    @property
    def active(self) -> Optional["CustomClassifier"]:
        if self.use_custom and self.custom.ready:
            return self.custom
        if self.use_general and self.general.ready:
            return self.general
        return None

    @property
    def key(self) -> str:
        model = self.active
        return "templates" if model is None else ("personal" if model is self.custom else "general")

    def choose(self, key: str) -> None:
        self.use_custom = key == "personal"
        self.use_general = key == "general"

    @property
    def mode(self) -> str:
        model = self.active
        if model is None:
            return "Built-in templates"
        acc = f" ({model.accuracy:.0%} test accuracy)" if model.accuracy is not None else ""
        hands = "" if model.two_hand else " · one hand only, train again for two-hand signs"
        only = {"psl": " · PSL only", "asl": " · ASL only"}.get(self.alphabet, "")
        return ("Your trained model" if model is self.custom else "Standard model") + acc + hands + only

    @property
    def alphabet_ready(self) -> bool:
        """False when the chosen sign language has no signs to recognise (e.g. PSL before any PSL training)."""
        model = self.active
        if self.alphabet == "both":
            return True
        if model is None:
            return self.alphabet == "asl"      # the built-in templates are ASL letters
        return model.has_alphabet(self.alphabet)

    def classify(self, landmarks: np.ndarray) -> Tuple[str, float]:
        """landmarks: one hand (21, 3) or both hands packed (42, 3)."""
        model = self.active
        if model is not None:
            return model.predict(landmarks, self.alphabet)
        if self.alphabet == "psl":
            return "UNKNOWN", 0.0              # the built-in templates only know ASL letters
        return classify_rules(landmarks)


# ---------------------------------------------------------------------------
# Simulated hand (demo mode and tests)
# ---------------------------------------------------------------------------
# Hand drawn palm-towards-camera: x to the right (towards the pinky), y downwards
# (image style), z negative towards the camera.
_ROOTS = {  # knuckle position relative to the wrist, in "palm lengths"
    "thumb": (-0.30, -0.22), "index": (-0.20, -0.92), "middle": (0.0, -1.0),
    "ring": (0.18, -0.94), "pinky": (0.34, -0.80),
}
_BONES = {  # three bone lengths per finger, palm lengths
    "thumb": (0.40, 0.32, 0.27), "index": (0.42, 0.25, 0.21), "middle": (0.47, 0.29, 0.22),
    "ring": (0.44, 0.27, 0.21), "pinky": (0.34, 0.20, 0.18),
}
_POINTING = {"index": -8.0, "middle": 0.0, "ring": 7.0, "pinky": 15.0}  # degrees from straight up
_JOINT_MAX = (75.0, 100.0, 70.0)   # how far each joint folds at curl = 1 (degrees)


def _rot_z(v: np.ndarray, deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]], np.float32)


def synthesize_hand(curls: List[float], spread: float = 0.0, rotation: float = 0.0, scale: float = 1.0,
                    center: Tuple[float, float] = (0.5, 0.62), noise: float = 0.004,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Build a plausible 21-point hand.

    curls  : five numbers, thumb first. Fingers: 0 = straight, 1 = folded into the palm.
             Thumb: 0 = sticking out sideways, 0.5 = resting beside the index finger,
             1 = folded across the palm.
    spread : 0 = fingers together, 1 = wide apart (negative values lean them towards each other).
    rotation (radians), scale and center place the hand in normalised image space.
    """
    rng = rng or np.random.default_rng()
    pts = np.zeros((21, 3), np.float32)
    palm_len = 0.26 * scale

    for name, chain in FINGER_CHAINS.items():
        root = np.array([*_ROOTS[name], 0.0], np.float32)
        curl = float(np.clip(curls[0 if name == "thumb" else FOUR_FINGERS.index(name) + 1], 0.0, 1.0))
        if name == "thumb":
            # swing from pointing out to the left (-75 deg) towards the pinky side (+70 deg)
            heading = -75.0 + 145.0 * curl
            direction = _rot_z(np.array([0.0, -1.0, 0.0], np.float32), heading)
            bends = (10.0 + 25.0 * curl, 15.0 + 35.0 * curl, 0.0)
        else:
            heading = _POINTING[name] * (0.4 + 1.6 * spread)
            direction = _rot_z(np.array([0.0, -1.0, 0.0], np.float32), heading)
            bends = tuple(m * curl for m in _JOINT_MAX)

        pos = root.copy()
        pts[chain[0]] = pos
        pitch = 0.0  # accumulated fold towards the camera
        for bone, length in enumerate(_BONES[name]):
            if name == "thumb":
                pitch += bends[bone]
                step = direction * math.cos(math.radians(pitch))
                step = step + np.array([0, 0, -math.sin(math.radians(pitch))], np.float32)
            else:
                pitch += bends[bone]
                p = math.radians(pitch)
                step = direction * math.cos(p) + np.array([0, 0, -math.sin(p)], np.float32)
                step[1] += 0.55 * math.sin(p) * (1 if pitch > 90 else 0.6)  # fold downwards on screen
            pos = pos + step * length
            pts[chain[bone + 1]] = pos

    # place in image space
    out = pts.copy()
    c, s = math.cos(rotation), math.sin(rotation)
    xy = out[:, :2] @ np.array([[c, s], [-s, c]], np.float32)
    out[:, 0] = center[0] + xy[:, 0] * palm_len
    out[:, 1] = center[1] + xy[:, 1] * palm_len + 0.06 * scale
    out[:, 2] = out[:, 2] * palm_len
    if noise:
        out += rng.normal(0.0, noise, out.shape).astype(np.float32)
    return out


def synthesize_two_hands(first_curls: List[float], second_curls: List[float], spread: float = 0.2,
                         gap: float = 0.30, height: float = 0.0, tilt: float = 0.0, scale: float = 0.8,
                         center: Tuple[float, float] = (0.5, 0.62), noise: float = 0.004,
                         rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Two simulated hands side by side, packed (42, 3). The second hand is a mirror image (the
    other hand). gap = distance between the wrists; height = how much higher the second hand is;
    tilt (radians) turns both hands towards each other."""
    rng = rng or np.random.default_rng()
    a = synthesize_hand(first_curls, spread, rotation=tilt, scale=scale,
                        center=(center[0] - gap / 2, center[1]), noise=noise, rng=rng)
    b = synthesize_hand(second_curls, spread, rotation=tilt, scale=scale,
                        center=(center[0] - gap / 2, center[1] - height), noise=noise, rng=rng)
    b[:, 0] = 2 * center[0] - b[:, 0]          # mirror: becomes the other hand, on the right
    return pack_hands(sorted([a, b], key=lambda lm: float(lm[WRIST][0])))
