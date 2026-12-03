"""Preview window: shows the output image of the selected node, with zoom, pan, pixel inspection and box sampling.

    set_image(ndarray)  show a BGR or single-channel image (scaled to fit the window by default)
    wheel               zoom around the cursor (1x = fit the window, up to 32x; zoomed in it uses nearest neighbor so single pixels are visible)
    left / middle drag  pan (in sampling mode the left button draws a box, so panning needs the middle button)
    double-click        back to fit-to-window
    hover_info(str)     emitted while the cursor is over the image: "coordinates and pixel value (BGR, HSV or gray)", shown in the status bar by the main window;
                        when tuning an HSV range, move the cursor onto the target and read the numbers, much faster than guessing the range
    sample_mode = True  left drag draws a box; on release roi_selected(x0, y0, x1, y1) is emitted in "original image pixels"; a single click counts as a small 5x5 box
Coordinate conversion: screen <-> original image coordinates both go through _target (the rectangle where the image is currently drawn in the window); zoom and pan only change _target, the conversion formulas stay the same.
"""
import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from . import theme
from ..core.i18n import T

MAX_ZOOM = 32.0


class PreviewView(QWidget):
    roi_selected = pyqtSignal(int, int, int, int)
    hover_info = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self._qimg: QImage | None = None
        self._raw: np.ndarray | None = None
        self._img_shape = None
        self._target = QRect()
        self._zoom = 1.0
        self._pan = QPointF(0, 0)               # Offset of the image center from the window center (pixels)
        self._drag_from: QPoint | None = None   # While panning: the previous mouse position
        self.caption = T("選擇節點以顯示影像")
        self.sample_mode = False
        self._rb_start: QPoint | None = None
        self._rb_end: QPoint | None = None

    # ---------- Image ----------
    def set_image(self, img: np.ndarray | None):
        if img is None:
            self._qimg, self._raw, self._img_shape = None, None, None
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if self._img_shape != (h, w):               # Size changed (for example another node): go back to fit-to-window so the view does not stay somewhere nothing is visible
                self.reset_view()
            # QImage does not copy the data; .copy() gives it its own memory, otherwise the program crashes once the array is freed
            self._qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._raw, self._img_shape = img, (h, w)
        self.update()

    def set_sample_mode(self, on: bool):
        self.sample_mode = on
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def reset_view(self):
        self._zoom, self._pan = 1.0, QPointF(0, 0)
        self.update()

    # ---------- Geometry ----------
    def _fit_size(self) -> tuple[float, float]:
        """Image size when fitted to the window (aspect ratio kept)."""
        h, w = self._img_shape
        s = min(self.width() / w, self.height() / h)
        return w * s, h * s

    def _compute_target(self, zoom: float, pan: QPointF) -> QRectF:
        fw, fh = self._fit_size()
        tw, th = fw * zoom, fh * zoom
        cx, cy = self.width() / 2 + pan.x(), self.height() / 2 + pan.y()
        return QRectF(cx - tw / 2, cy - th / 2, tw, th)

    def _to_image(self, pt: QPoint) -> tuple[int, int]:
        t, (h, w) = self._target, self._img_shape
        x = (pt.x() - t.x()) / max(t.width(), 1) * w
        y = (pt.y() - t.y()) / max(t.height(), 1) * h
        return max(0, min(w - 1, int(x))), max(0, min(h - 1, int(y)))

    # ---------- Drawing ----------
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.PREVIEW))
        if self._qimg is None:
            p.setPen(QColor("#E3E7EC"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.caption)
            return
        tf = self._compute_target(self._zoom, self._pan)
        self._target = tf.toRect()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom <= 2.0)   # No smoothing at high zoom, so single pixels are visible
        p.drawImage(tf, self._qimg)
        if self.caption:                                  # Dark strip behind the text: text written directly on a white image is hard to read
            bh = self.fontMetrics().height() + 10
            bar = QRect(0, self.height() - bh, self.width(), bh)
            p.fillRect(bar, QColor(0, 0, 0, 160))
            p.setPen(QColor("#E3E7EC"))
            zoom_txt = T("　{0:.1f}x", self._zoom) if self._zoom != 1.0 else ""
            p.drawText(bar.adjusted(8, 0, -4, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       self.caption + zoom_txt)
        if self._rb_start is not None and self._rb_end is not None:
            p.setPen(QPen(QColor(theme.type_color("boxes")), 2, Qt.PenStyle.DashLine))
            p.drawRect(QRect(self._rb_start, self._rb_end).normalized())

    # ---------- Mouse ----------
    def wheelEvent(self, e):
        if self._qimg is None:
            return
        z0 = self._zoom
        z1 = max(1.0, min(MAX_ZOOM, z0 * (1.25 if e.angleDelta().y() > 0 else 0.8)))
        if z1 == z0:
            return
        pt = e.position()
        t = self._compute_target(z0, self._pan)
        u, v = (pt.x() - t.x()) / t.width(), (pt.y() - t.y()) / t.height()      # Relative position of the image under the cursor; it must stay in place after zooming
        fw, fh = self._fit_size()
        tw, th = fw * z1, fh * z1
        left, top = pt.x() - u * tw, pt.y() - v * th
        self._zoom = z1
        self._pan = QPointF(left + tw / 2 - self.width() / 2, top + th / 2 - self.height() / 2)
        if z1 == 1.0:
            self._pan = QPointF(0, 0)
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.reset_view()

    def mousePressEvent(self, e):
        if self._qimg is None:
            return
        pan_button = e.button() == Qt.MouseButton.MiddleButton or (e.button() == Qt.MouseButton.LeftButton and not self.sample_mode)
        if pan_button:
            self._drag_from = e.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self.sample_mode and e.button() == Qt.MouseButton.LeftButton:
            self._rb_start = self._rb_end = e.position().toPoint()

    def mouseMoveEvent(self, e):
        pt = e.position().toPoint()
        if self._drag_from is not None:
            d = pt - self._drag_from
            self._drag_from = pt
            self._pan += QPointF(d.x(), d.y())
            self.update()
        elif self._rb_start is not None:
            self._rb_end = pt
            self.update()
        self._emit_hover(pt)

    def leaveEvent(self, _):
        self.hover_info.emit("")

    def mouseReleaseEvent(self, e):
        if self._drag_from is not None:
            self._drag_from = None
            self.setCursor(Qt.CursorShape.CrossCursor if self.sample_mode else Qt.CursorShape.ArrowCursor)
            return
        if self._rb_start is None:
            return
        a, b = self._to_image(self._rb_start), self._to_image(e.position().toPoint())
        self._rb_start = self._rb_end = None
        self.update()
        x0, x1 = sorted((a[0], b[0])); y0, y1 = sorted((a[1], b[1]))
        if x1 - x0 < 3 and y1 - y0 < 3:                       # Single click: take a 5x5 box
            x0, y0, x1, y1 = x0 - 2, y0 - 2, x1 + 2, y1 + 2
        self.roi_selected.emit(x0, y0, x1, y1)

    def _emit_hover(self, pt: QPoint):
        if self._raw is None or not self._target.contains(pt):
            self.hover_info.emit("")
            return
        x, y = self._to_image(pt)
        v = self._raw[y, x]
        if self._raw.ndim == 2:
            self.hover_info.emit(T("({0}, {1})　灰階 {2}", x, y, int(v)))
            return
        b, g, r = (int(c) for c in v[:3])
        h, s, val = cv2.cvtColor(np.array([[[b, g, r]]], np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
        self.hover_info.emit(T("({0}, {1})　BGR {2},{3},{4}　HSV {5},{6},{7}", x, y, b, g, r, int(h), int(s), int(val)))
