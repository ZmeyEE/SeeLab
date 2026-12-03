"""Icons drawn in code with QPainter: toolbar icons, the arrows and check mark used by the style sheet, and the SeeLab application icon.

Why drawn in code: no image files to ship or to lose, every icon takes the color of the current theme, and the same drawing makes the .ico of the exe
(tools/make_icon.py) so the window, the taskbar and the exe all show the same picture.
Toolbar icons are drawn on a 24 x 24 grid; the application icon on a 256 x 256 grid with fewer details at small sizes, because a 16-pixel icon cannot carry them.
"""
import struct

from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PyQt6.QtGui import (QBrush, QColor, QIcon, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient)


def _image(size: int) -> tuple[QImage, QPainter]:
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    return img, p


def _pen(color: str, width: float) -> QPen:
    pen = QPen(QColor(color), width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


# ----------------------------------------------------------------------------- toolbar icons (24 x 24 grid)
def _draw_ui(name: str, p: QPainter, color: str) -> None:
    fill, line = QBrush(QColor(color)), _pen(color, 1.9)
    p.setBrush(Qt.BrushStyle.NoBrush)
    if name == "play":
        path = QPainterPath()
        path.moveTo(8, 5.5); path.lineTo(19, 12); path.lineTo(8, 18.5); path.closeSubpath()
        p.setPen(_pen(color, 1.6)); p.setBrush(fill); p.drawPath(path)
    elif name == "step":
        p.setPen(_pen(color, 1.6)); p.setBrush(fill)
        p.drawRoundedRect(QRectF(5, 5.5, 3, 13), 1.2, 1.2)
        path = QPainterPath()
        path.moveTo(11, 5.5); path.lineTo(20, 12); path.lineTo(11, 18.5); path.closeSubpath()
        p.drawPath(path)
    elif name == "stop":
        p.setPen(_pen(color, 1.4)); p.setBrush(fill)
        p.drawRoundedRect(QRectF(6, 6, 12, 12), 2.6, 2.6)
    elif name == "freeze":                                     # snowflake: three crossing lines with small ticks at the ends
        p.setPen(line)
        import math
        for k in range(3):
            a = math.radians(90 + 60 * k)
            dx, dy = math.cos(a) * 8.5, math.sin(a) * 8.5
            p.drawLine(QPointF(12 - dx, 12 - dy), QPointF(12 + dx, 12 + dy))
            for sgn in (1, -1):
                ex, ey = 12 + sgn * dx, 12 + sgn * dy
                for off in (-0.7, 0.7):
                    b = a + (math.pi if sgn < 0 else 0) + off + math.pi
                    p.drawLine(QPointF(ex, ey), QPointF(ex + math.cos(b) * 2.6, ey + math.sin(b) * 2.6))
    elif name == "arrange":                                    # a small flow: one box feeding two boxes
        p.setPen(line)
        p.drawRoundedRect(QRectF(3.5, 9, 6, 6), 1.6, 1.6)
        p.drawRoundedRect(QRectF(14.5, 3.5, 6, 5.5), 1.6, 1.6)
        p.drawRoundedRect(QRectF(14.5, 15, 6, 5.5), 1.6, 1.6)
        path = QPainterPath(QPointF(9.5, 12)); path.cubicTo(12, 12, 12, 6.2, 14.5, 6.2)
        path.moveTo(9.5, 12); path.cubicTo(12, 12, 12, 17.8, 14.5, 17.8)
        p.drawPath(path)
    elif name == "sample":                                     # crosshair
        p.setPen(line)
        p.drawEllipse(QPointF(12, 12), 5.6, 5.6)
        for a, b in (((12, 2.8), (12, 6.4)), ((12, 17.6), (12, 21.2)), ((2.8, 12), (6.4, 12)), ((17.6, 12), (21.2, 12))):
            p.drawLine(QPointF(*a), QPointF(*b))


def icon(name: str, color: str, disabled_color: str | None = None, size: int = 18) -> QIcon:
    """A toolbar icon in the given color (and another color for the disabled state), crisp on normal and high-DPI screens."""
    out = QIcon()
    for mode, col in ((QIcon.Mode.Normal, color), (QIcon.Mode.Disabled, disabled_color or color)):
        for scale in (1, 2):
            s = size * scale
            img, p = _image(s)
            p.scale(s / 24, s / 24)
            _draw_ui(name, p, col)
            p.end()
            out.addPixmap(QPixmap.fromImage(img), mode)
    return out


# ----------------------------------------------------------------------------- images used by the style sheet
def draw_asset(name: str, path: str, tokens: dict) -> None:
    """Write one small PNG (arrow or check mark) used by the style sheet; 40 x 40 pixels, shown at about 10 x 10."""
    img, p = _image(40)
    p.scale(2, 2)                                              # 20 x 20 grid
    if name == "check":
        p.setPen(_pen(tokens["on_accent"], 2.6))
        p.drawPolyline([QPointF(4.5, 10.5), QPointF(8.5, 14.5), QPointF(15.5, 6)])
    else:
        p.setPen(_pen(tokens["muted"], 2.2))
        pts = {"chevron-down": [(5, 8), (10, 13), (15, 8)], "chevron-up": [(5, 12), (10, 7), (15, 12)], "chevron-right": [(8, 5), (13, 10), (8, 15)]}[name]
        p.drawPolyline([QPointF(*q) for q in pts])
    p.end()
    img.save(path, "PNG")


# ----------------------------------------------------------------------------- the SeeLab icon
BRAND_TOP, BRAND_BOTTOM = "#4BB39F", "#25705F"            # a calm sage teal (no blue-black), saturation about 45 %
BRAND_PINK_LIGHT, BRAND_PINK = "#F2BCC8", "#CF6A83"
BRAND_INK = "#16232B"


def brand_image(size: int) -> QImage:
    """The application icon: an eye (see) whose iris is the pink of the theme, above a three-node pipeline (lab: nodes wired together).
    Under 40 pixels the pipeline is dropped and the eye is enlarged, because details smaller than a pixel only make mush."""
    img, p = _image(size)
    p.scale(size / 256, size / 256)
    small = size < 40
    g = QLinearGradient(0, 0, 256, 256)
    g.setColorAt(0, QColor(BRAND_TOP)); g.setColorAt(1, QColor(BRAND_BOTTOM))
    p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(g))
    p.drawRoundedRect(QRectF(6, 6, 244, 244), 58, 58)
    cy = 128 if small else 112
    k = 1.12 if small else 1.0                                                 # the eye is larger in the small versions
    half_w, half_h = 98 * k, 60 * k
    eye = QPainterPath()
    eye.moveTo(128 - half_w, cy)
    eye.cubicTo(128 - half_w * 0.55, cy - half_h * 1.45, 128 + half_w * 0.55, cy - half_h * 1.45, 128 + half_w, cy)
    eye.cubicTo(128 + half_w * 0.55, cy + half_h * 1.45, 128 - half_w * 0.55, cy + half_h * 1.45, 128 - half_w, cy)
    eye.closeSubpath()
    p.setBrush(QColor("#F8FAFB")); p.drawPath(eye)
    iris_r = 50 * k
    rg = QRadialGradient(QPointF(128, cy), iris_r)
    rg.setColorAt(0, QColor(BRAND_PINK_LIGHT)); rg.setColorAt(1, QColor(BRAND_PINK))
    p.setBrush(QBrush(rg)); p.drawEllipse(QPointF(128, cy), iris_r, iris_r)
    p.setBrush(QColor(BRAND_INK)); p.drawEllipse(QPointF(128, cy), 25 * k, 25 * k)
    p.setBrush(QColor(255, 255, 255, 235)); p.drawEllipse(QPointF(128 - 10 * k, cy - 11 * k), 8.5 * k, 8.5 * k)
    if not small:
        ys = 206
        p.setPen(_pen("#FFFFFF", 6)); p.setBrush(Qt.BrushStyle.NoBrush)
        pen = _pen("#FFFFFF", 6); pen.setColor(QColor(255, 255, 255, 190)); p.setPen(pen)
        p.drawLine(QPointF(70, ys), QPointF(186, ys))
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor("#FFFFFF"))
        for x in (64, 128, 192):
            p.drawEllipse(QPointF(x, ys), 12.5, 12.5)
    p.end()
    return img


def app_icon() -> QIcon:
    out = QIcon()
    for s in (16, 20, 24, 32, 40, 48, 64, 96, 128, 256):
        out.addPixmap(QPixmap.fromImage(brand_image(s)))
    return out


def png_bytes(img: QImage) -> bytes:
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(ba)


def ico_bytes(sizes=(16, 20, 24, 32, 40, 48, 64, 128, 256)) -> bytes:
    """A Windows .ico with one PNG-compressed image per size (supported since Windows Vista); each size is drawn natively, not scaled."""
    images = [(s, png_bytes(brand_image(s))) for s in sizes]
    head = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries, blobs = b"", b""
    for s, data in images:
        entries += struct.pack("<BBBBHHII", 0 if s >= 256 else s, 0 if s >= 256 else s, 0, 0, 1, 32, len(data), offset + len(blobs))
        blobs += data
    return head + entries + blobs
