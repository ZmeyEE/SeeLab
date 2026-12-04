"""The technique advisor window: shows what the target looks like in numbers and the techniques ranked by how well they survived the test (core/advisor.py).

Each technique is a card: its name, a score bar, why it fits (or why it does not), a preview of what its flow finds on the picture, and an "Apply" button that adds its
flow to the canvas, already connected to the source the target was sampled from. Techniques that cannot work on this target are listed at the end, greyed, with the reason.
"""
import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from ..core.i18n import T
from . import theme


def _pixmap(img: np.ndarray, width: int = 220) -> QPixmap:
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qi = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qi).scaledToWidth(width, Qt.TransformationMode.SmoothTransformation)


class AdvisorDialog(QDialog):
    apply_requested = pyqtSignal(object)         # a Suggestion: the main window inserts its flow

    def __init__(self, parent, prof: dict, suggestions: list):
        super().__init__(parent)
        self.setWindowTitle(T("技術建議"))
        self.resize(760, 640)
        lay = QVBoxLayout(self)
        lay.addWidget(self._summary(prof))
        note = QLabel(T("分數是在原圖與四種變化（變暗、縮小、旋轉、雜訊加模糊）上試跑的平均：框在目標上得分，框在別處扣分。"))
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {theme.MUTED};")
        lay.addWidget(note)
        body = QWidget()
        bl = QVBoxLayout(body)
        self.cards = []
        for s in suggestions:
            card = self._card(s)
            self.cards.append(card)
            bl.addWidget(card)
        bl.addStretch()
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(body)
        lay.addWidget(sa, 1)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _summary(self, p: dict) -> QLabel:
        parts = [T("目標 {0}×{1} 像素，占畫面 {2:.1%}", p["w"], p["h"], p["frac"]),
                 T("形狀：圓度 {0:.2f}、實心度 {1:.2f}、{2} 個角、長寬比 {3:.1f}", p["circularity"], p["solidity"], p["corners"], p["aspect"]),
                 T("紋理：目標內 {0} 個特徵點、背景 {1} 個；與背景亮度差 {2:.0f}", p["kp_inside"], p["kp_outside"], p["contrast"])]
        if p.get("is_color"):
            parts.insert(1, T("顏色：涵蓋率 {0:.0%}，背景誤中 {1:.1%}", p["color_recall"], p["color_fpr"]))
        lbl = QLabel("<br>".join(parts))
        lbl.setWordWrap(True)
        return lbl

    def _card(self, s) -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.Shape.StyledPanel)
        row = QHBoxLayout(f)
        text = QVBoxLayout()
        title = QLabel(f"<b>{s.title}</b>")
        text.addWidget(title)
        if s.evaluated:
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(int(round(s.score * 100)))
            bar.setTextVisible(False)                                          # the text on a green bar is hard to read: it goes next to it
            line = QHBoxLayout()
            line.addWidget(bar, 1)
            line.addWidget(QLabel(T("分數 {0}", f"{s.score:.2f}") + (T("　平均 {0:.0f} ms", s.ms) if s.ms else "")))
            text.addLayout(line)
        reason = QLabel(s.reason)
        reason.setWordWrap(True)
        text.addWidget(reason)
        row.addLayout(text, 1)
        if s.preview is not None:
            pic = QLabel()
            pic.setPixmap(_pixmap(s.preview))
            row.addWidget(pic)
        if s.fragment is not None:
            btn = QPushButton(T("套用此流程") if s.evaluated else T("加入節點"))
            btn.setObjectName("primary" if s is not None and s.evaluated and s.score >= 0.7 else "")
            btn.clicked.connect(lambda _c=False, sug=s: self._apply(sug))
            row.addWidget(btn, 0, Qt.AlignmentFlag.AlignTop)
        else:
            f.setEnabled(False)                                                  # cannot work on this target: greyed
        return f

    def _apply(self, s):
        self.apply_requested.emit(s)
        self.accept()
