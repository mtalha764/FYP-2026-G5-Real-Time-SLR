"""
PSL chart: a picture of every Pakistan Sign Language sign the app knows, drawn from real recorded
hand landmarks (your Train-tab recordings or an imported PSL dataset), labelled with its Urdu letter.

For each sign the app picks its most typical recording (the one closest to the average shape) and
draws that hand skeleton. The Urdu alphabet comes first, in Urdu order, then PSL words.
You can also show your own chart picture instead (Use my own chart image...).

Developed by Muhammad Talha.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QLabel, QMessageBox, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

import sign_engine as se
import urdu

URDU_ORDER = ["ا", "آ", "ب", "پ", "ت", "ٹ", "ث", "ج", "چ", "ح", "خ", "د", "ڈ", "ذ", "ر", "ڑ", "ز", "ژ", "س", "ش",
              "ص", "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ک", "گ", "ل", "م", "ن", "ں", "و", "ہ", "ھ", "ء", "ی", "ے"]
OWN_CHART = os.path.join(se.DATA_DIR, "psl_chart.png")
HAND_COLOURS = [QColor(255, 140, 0), QColor(40, 150, 255)]
BG, TILE, TEXT, MUTED = QColor("#15161c"), QColor("#1f2029"), QColor("#f5f5fa"), QColor("#8a8a99")


def is_psl(label: str) -> bool:
    return label.upper().startswith("PSL ") or urdu.is_urdu(label)


def chart_entries(store: "se.SampleStore", urdu_meanings=None, max_per_sign: int = 150
                  ) -> List[Tuple[str, str, np.ndarray, int]]:
    """[(sign, Urdu text, typical landmarks (42, 3), number of samples)]: alphabet first, then words."""
    labels, landmarks = store.load()
    by_sign = {}
    for lab, lm in zip(labels, landmarks):
        if is_psl(lab):
            by_sign.setdefault(lab, []).append(lm)
    rng = np.random.default_rng(0)
    entries = []
    for sign, samples in by_sign.items():
        pick = samples if len(samples) <= max_per_sign else [samples[i] for i in rng.choice(len(samples), max_per_sign, replace=False)]
        feats = np.stack([se.extract_two_hand_features(s) for s in pick])
        typical = pick[int(np.argmin(np.linalg.norm(feats - feats.mean(axis=0), axis=1)))]
        text = urdu.urdu_for(sign, urdu_meanings) or sign
        entries.append((sign, text, typical, len(samples)))

    def order(e):
        text = e[1]
        if text in URDU_ORDER:
            return (0, URDU_ORDER.index(text), "")
        return (1, 0, e[0])
    return sorted(entries, key=order)


def _draw_skeleton(p: QPainter, landmarks: np.ndarray, box: QRectF) -> None:
    first, second = se.split_hands(landmarks)
    hands = [h for h in (first, second) if h is not None]
    pts = np.concatenate([h[:, :2] for h in hands])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = max(float((hi - lo).max()), 1e-6)
    scale = min(box.width(), box.height()) / span
    off_x = box.left() + (box.width() - (hi[0] - lo[0]) * scale) / 2
    off_y = box.top() + (box.height() - (hi[1] - lo[1]) * scale) / 2

    def xy(pt):
        return QPointF(off_x + (pt[0] - lo[0]) * scale, off_y + (pt[1] - lo[1]) * scale)

    for i, hand in enumerate(hands):
        p.setPen(QPen(HAND_COLOURS[i], 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b in se.HAND_CONNECTIONS:
            p.drawLine(xy(hand[a]), xy(hand[b]))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255))
        for j, pt in enumerate(hand):
            r = 4.2 if j in (4, 8, 12, 16, 20) else 3.0
            p.drawEllipse(xy(pt), r, r)


def render_chart(entries, columns: int = 6, tile_w: int = 220, tile_h: int = 270, title: str = "") -> QImage:
    rows = max(1, (len(entries) + columns - 1) // columns)
    head = 70 if title else 10
    img = QImage(columns * tile_w + 20, head + rows * tile_h + 10, QImage.Format.Format_RGB32)
    img.fill(BG)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    family = urdu.urdu_font_family()
    nastaliq = urdu.urdu_font_family(nastaliq=True)
    if title:
        p.setPen(TEXT)
        p.setFont(QFont(family or "Arial", 20, QFont.Weight.Bold))
        p.drawText(QRectF(0, 0, img.width(), head), Qt.AlignmentFlag.AlignCenter, title)
    for k, (sign, text, lm, n) in enumerate(entries):
        col = columns - 1 - (k % columns)        # Urdu reads right to left: first sign at the top right
        x, y = 10 + col * tile_w, head + (k // columns) * tile_h
        tile = QRectF(x + 6, y + 6, tile_w - 12, tile_h - 12)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(TILE)
        p.drawRoundedRect(tile, 14, 14)
        _draw_skeleton(p, lm, QRectF(tile.left() + 22, tile.top() + 70, tile.width() - 44, tile.height() - 110))
        p.setPen(TEXT)
        letter = len(text) <= 2
        # single letters in a plain (Naskh) font: clearest isolated shapes; words in Nastaliq when available
        p.setFont(QFont((family if letter else nastaliq or family) or "Arial", 32 if letter else 18))
        p.drawText(QRectF(tile.left(), tile.top() + 4, tile.width(), 62), Qt.AlignmentFlag.AlignCenter, text)
        p.setPen(MUTED)
        p.setFont(QFont(family or "Arial", 9))
        name = sign[4:] if sign.upper().startswith("PSL ") else sign
        two = "  ✋✋" if se.hand_count(lm) == 2 else ""
        p.drawText(QRectF(tile.left(), tile.bottom() - 34, tile.width(), 28), Qt.AlignmentFlag.AlignCenter,
                   f"{name} · {n}{two}")
    p.end()
    return img


class PslChartView(QWidget):
    """The PSL Chart tab."""

    def __init__(self, store: "se.SampleStore", urdu_meanings=None):
        super().__init__()
        self.store, self.urdu_meanings = store, urdu_meanings
        self.image: Optional[QImage] = None
        lay = QVBoxLayout(self)
        bar = QGridLayout()          # 2 x 2: short labels fit the narrow side panel, in English and Urdu
        b_rebuild = QPushButton("🔄 Rebuild")
        b_rebuild.setToolTip("Draw the chart again from your recorded and imported samples")
        b_rebuild.clicked.connect(self.rebuild)
        b_own = QPushButton("🖼 My image...")
        b_own.setToolTip("Show a PSL chart picture of your own (one you are allowed to use) instead")
        b_own.clicked.connect(self.use_own_image)
        self.b_generated = QPushButton("↩ Drawn chart")
        self.b_generated.setToolTip("Go back to the chart drawn from your samples")
        self.b_generated.clicked.connect(self.use_generated)
        b_save = QPushButton("💾 Save PNG...")
        b_save.setToolTip("Save the chart as a picture, e.g. for your report or booklet")
        b_save.clicked.connect(self.save_png)
        for i, b in enumerate((b_rebuild, b_own, b_save, self.b_generated)):
            bar.addWidget(b, i // 2, i % 2)
        self.info = QLabel()
        self.info.setObjectName("muted")
        self.info.setWordWrap(True)
        lay.addLayout(bar)
        lay.addWidget(self.info)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.label.setWordWrap(True)
        self.scroll.setWidget(self.label)
        lay.addWidget(self.scroll, 1)
        self._built = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._built:
            self.rebuild()

    def rebuild(self) -> None:
        self._built = True
        self.b_generated.setVisible(os.path.exists(OWN_CHART))
        if os.path.exists(OWN_CHART):
            self.image = QImage(OWN_CHART)
            self.info.setText("Showing your own chart image.")
        else:
            entries = chart_entries(self.store, self.urdu_meanings)
            if not entries:
                self.image = None
                self.label.setPixmap(QPixmap())
                self.label.setText("No PSL signs yet. In the Train tab, press Import Data and choose PSL, "
                                   "or record signs named PSL ... or in Urdu. Then press Rebuild.")
                self.info.setText("")
                return
            letters = sum(1 for e in entries if e[1] in URDU_ORDER)
            self.image = render_chart(entries, title="Pakistan Sign Language · پاکستانی اشاروں کی زبان")
            self.info.setText(f"Drawn from your recorded samples: {letters} letters and {len(entries) - letters} words. "
                              "Each picture is the most typical recording of that sign.")
        self._show()

    def _show(self) -> None:
        if self.image is None or self.image.isNull():
            return
        width = max(300, self.scroll.viewport().width() - 8)
        pm = QPixmap.fromImage(self.image)
        self.label.setPixmap(pm.scaledToWidth(min(width, pm.width() * 2), Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._show()

    def use_own_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a PSL chart image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        if QImage(path).isNull():
            QMessageBox.warning(self, "PSL Chart", "That file is not a picture the app can open.")
            return
        QImage(path).save(OWN_CHART)        # kept in the data folder as PNG
        self.rebuild()

    def use_generated(self) -> None:
        if os.path.exists(OWN_CHART):
            os.remove(OWN_CHART)
        self.rebuild()

    def save_png(self) -> None:
        if self.image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save chart as PNG", os.path.join(se.EXPORT_DIR, "psl_chart.png"),
                                              "PNG (*.png)")
        if path:
            self.image.save(path)
