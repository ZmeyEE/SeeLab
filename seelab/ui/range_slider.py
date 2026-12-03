"""Range slider: draws a real histogram in the background, has two draggable handles, and hue can wrap around.

The old version drew only a fake histogram and a fixed mask, and dragging was unfinished; this completes it.
Usage:
    drag a handle, or fine-tune with the Min / Max number boxes above.
    wrap=True (hue): the lower bound may be larger than the upper bound, meaning [lower, maximum] plus [0, upper] (used for red), and the selection is drawn as two segments.
The changed(lo, hi) signal is emitted only on user actions; a program call to set_range emits nothing, which avoids feedback loops.
"""
import numpy as np
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget

from . import theme

HANDLE_HIT = 9   # How close the mouse must be to a handle to grab it (pixels)


class RangeSlider(QWidget):
    changed = pyqtSignal(int, int)

    def __init__(self, title: str, max_val: int, wrap: bool = False, parent=None, min_val: int = 0):
        super().__init__(parent)
        self.max_val, self.min_val, self.wrap = max_val, min_val, wrap       # min_val < 0 is needed by Lab's a* and b*
        self.lo, self.hi = min_val, max_val
        self.hist = None
        self._drag = None            # "lo" / "hi" / None
        self.setMinimumHeight(150)

        self.spin_min, self.spin_max = QSpinBox(), QSpinBox()
        for s in (self.spin_min, self.spin_max):
            s.setRange(min_val, max_val)
        self.spin_max.setValue(max_val)
        self.spin_min.valueChanged.connect(lambda v: self._user_set(v, self.hi))
        self.spin_max.valueChanged.connect(lambda v: self._user_set(self.lo, v))

        # Title and Min / Max on two rows: the right panel is narrow and the number boxes get clipped when everything is on one row
        row = QHBoxLayout()
        row.addWidget(QLabel("Min:")); row.addWidget(self.spin_min)
        row.addWidget(QLabel("Max:")); row.addWidget(self.spin_max)
        row.addStretch()
        self._head = QWidget()
        head = QVBoxLayout(self._head)
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(QLabel(title))
        head.addLayout(row)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(5, 5, 5, 5)
        lay.addWidget(self._head)
        lay.addStretch()

    # ---------- Public interface ----------
    def set_range(self, lo: int, hi: int):
        """Set the range from code (no signal is emitted)."""
        self.lo, self.hi = lo, hi
        for s, v in ((self.spin_min, lo), (self.spin_max, hi)):
            s.blockSignals(True); s.setValue(v); s.blockSignals(False)
        self.update()

    def set_histogram(self, hist):
        self.hist = None if hist is None else np.asarray(hist, dtype=float)
        self.update()

    # ---------- Internals ----------
    def _user_set(self, lo: int, hi: int):
        if not self.wrap and lo > hi:         # Without wrap the two handles cannot cross: the one being pushed moves along
            if self._drag == "lo" or self.sender() is self.spin_min:
                hi = lo
            else:
                lo = hi
        self.set_range(lo, hi)
        self.changed.emit(lo, hi)

    def _plot_rect(self) -> QRectF:
        top = self._head.geometry().bottom() + 6
        return QRectF(8, top, self.width() - 16, max(30, self.height() - top - 8))

    def _x(self, v: int) -> float:
        r = self._plot_rect()
        return r.left() + (v - self.min_val + 0.5) / (self.max_val - self.min_val + 1) * r.width()

    def _value_at(self, x: float) -> int:
        r = self._plot_rect()
        v = self.min_val + int((x - r.left()) / r.width() * (self.max_val - self.min_val + 1))
        return max(self.min_val, min(self.max_val, v))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._plot_rect()
        p.setPen(QPen(QColor(theme.BORDER_STRONG), 1))
        p.setBrush(QColor(theme.SURFACE2))
        p.drawRoundedRect(r, 6, 6)

        if self.hist is not None and self.hist.max() > 0:
            h = np.sqrt(self.hist)                    # Square-root compression: a few very tall bars do not flatten the rest
            h = h / h.max()
            w = r.width() / len(h)
            p.setPen(Qt.PenStyle.NoPen)
            hc = QColor(theme.MUTED)
            hc.setAlpha(110)
            p.setBrush(hc)
            for i, v in enumerate(h):
                p.drawRect(QRectF(r.left() + i * w, r.bottom() - v * r.height() * 0.92, w + 0.5, v * r.height() * 0.92))

        sel = QColor(theme.ACCENT)
        sel.setAlpha(70)
        p.setBrush(sel); p.setPen(Qt.PenStyle.NoPen)
        x_lo, x_hi = self._x(self.lo), self._x(self.hi)
        if self.lo <= self.hi:
            p.drawRect(QRectF(x_lo, r.top(), x_hi - x_lo, r.height()))
        else:                                         # Wrap-around: two segments
            p.drawRect(QRectF(x_lo, r.top(), r.right() - x_lo, r.height()))
            p.drawRect(QRectF(r.left(), r.top(), x_hi - r.left(), r.height()))

        p.setPen(QPen(QColor(theme.ACCENT), 2))
        for x in (x_lo, x_hi):
            p.drawLine(int(x), int(r.top()), int(x), int(r.bottom()))
            p.setBrush(QColor(theme.ACCENT))
            p.drawEllipse(QRectF(x - 4, r.top() - 4, 8, 8))
        p.end()

    def mousePressEvent(self, e):
        x = e.position().x()
        d_lo, d_hi = abs(x - self._x(self.lo)), abs(x - self._x(self.hi))
        if min(d_lo, d_hi) <= HANDLE_HIT:
            self._drag = "lo" if d_lo <= d_hi else "hi"

    def mouseMoveEvent(self, e):
        if self._drag:
            v = self._value_at(e.position().x())
            self._user_set(*((v, self.hi) if self._drag == "lo" else (self.lo, v)))

    def mouseReleaseEvent(self, _):
        self._drag = None
