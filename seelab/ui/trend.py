"""Trend chart: a small line chart of "time" and "count" of the selected node over frames, placed below the parameter panel.

Why: during continuous recognition a single number jumps around and you cannot tell whether it is stable. The lines show at a glance whether the detection count fluctuates and whether the time suddenly gets slower.
    push(ms, count)   called once per frame; when count is None (the node has no "count") the second line is not drawn
    clear()           clears it when the node or the flow changes
Only the latest MAXLEN frames are kept, so memory does not grow with use.
"""
from collections import deque

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from . import theme
from ..core.i18n import T

MAXLEN = 150
ORANGE = "#F0A04B"


class TrendView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(round(190 * theme.SCALE))
        self.ms: deque = deque(maxlen=MAXLEN)
        self.count: deque = deque(maxlen=MAXLEN)     # Elements are float or None

    def clear(self):
        self.ms.clear()
        self.count.clear()
        self.update()

    def push(self, ms, count):
        self.ms.append(ms)
        self.count.append(None if count is None else float(count))
        self.update()

    @staticmethod
    def stats(series) -> tuple[float, float, float] | None:
        """(now, average, maximum); None when there is no value at all."""
        vals = [v for v in series if v is not None]
        return (vals[-1], sum(vals) / len(vals), max(vals)) if vals else None

    def _plot(self, p: QPainter, rect: QRectF, series, color: str, title: str, fmt: str, step: bool):
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.setBrush(QColor(theme.SURFACE2))
        p.drawRoundedRect(rect, 6, 6)
        st = self.stats(series)
        p.setPen(QColor(theme.MUTED))
        p.setFont(theme.qfont(0.85))
        hh = p.fontMetrics().height() + 2                 # header line height follows the font
        head = title if st is None else T("{0}　現在 {1}　平均 {2}　最大 {3}", title, fmt % st[0], fmt % st[1], fmt % st[2])
        p.drawText(QRectF(rect.x() + 6, rect.y() + 2, rect.width() - 12, hh), Qt.AlignmentFlag.AlignLeft, head)
        vals = list(series)
        if st is None or len(vals) < 2:
            return
        top = max(st[2], 1e-9) * 1.1
        area = QRectF(rect.x() + 4, rect.y() + hh + 6, rect.width() - 8, rect.height() - hh - 12)
        span = MAXLEN - 1 if len(vals) >= MAXLEN else max(len(vals) - 1, 1)
        pts = []
        for i, v in enumerate(vals):
            if v is None:
                continue
            x = area.x() + area.width() * i / span
            y = area.bottom() - area.height() * v / top
            if step and pts:
                pts.append(QPointF(x, pts[-1].y()))          # Step line: a step plot is more honest for integer counts
            pts.append(QPointF(x, y))
        p.setPen(QPen(QColor(color), 2))
        p.drawPolyline(QPolygonF(pts))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.SURFACE))
        half = (self.height() - 6) / 2
        self._plot(p, QRectF(2, 2, self.width() - 4, half), self.ms, theme.ACCENT, T("耗時 ms"), "%.1f", step=False)
        label = T("數量") if any(v is not None for v in self.count) else T("數量（此節點沒有）")
        self._plot(p, QRectF(2, 4 + half, self.width() - 4, half), self.count, theme.type_color("boxes"), label, "%.0f", step=True)
