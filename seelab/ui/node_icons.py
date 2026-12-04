"""Icons for nodes: one small picture per node, in the library, the quick-add list and the title of every node on the canvas.

Two kinds of icon:
    built-in nodes      a vector drawing on a 24 x 24 grid (GLYPHS below), drawn with QPainter in the theme colors on a rounded square tinted with the
                        color of the node's category. No image files: the icons follow the theme and any screen scale, and a test checks that
                        every registered node has a drawing, so a new node cannot be added without one.
    custom modules      a pixel icon the user paints (32 x 32, 16 colors, see plugins/icons.py and icon_editor.py), the way LabVIEW lets you draw
                        the icon of a VI. A custom module without one gets the puzzle-piece drawing.

Drawing language (glyph = list of ops, coordinates on the 24 x 24 grid, strokes 1.7 wide with round ends):
    ("l", x1, y1, x2, y2)      line                       ("p", x1, y1, x2, y2, ...)   open polyline
    ("r", x, y, w, h)          outlined rounded rectangle ("R", x, y, w, h)            filled rectangle
    ("c", cx, cy, r)           outlined circle            ("C", cx, cy, r)             filled circle
    ("g", x1, y1, x2, y2, ...) filled polygon             ("a", x, y, w, h, start, span)  arc (degrees, counter-clockwise from 3 o'clock)
    ("t", "R")                 a bold letter in the middle (used to tell apart nodes that share a drawing)
shortcut: the drawings are simple on purpose (they must read at 16 to 24 px); a node that needs a better one only needs its entry changed here.
"""
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF

from ..core.node import NODE_TYPES
from . import theme

# --- shared pieces -------------------------------------------------------------------------------------------------------------------------------------
_FACE = [("c", 12, 12, 8), ("C", 9, 10, 1), ("C", 15, 10, 1), ("p", 8.5, 15, 12, 17, 15.5, 15)]
_HAND = [("p", 7, 20, 5, 12, 7, 9, 9, 13), ("p", 9, 13, 9, 4, 11, 4, 11, 12), ("p", 11, 12, 11, 3, 13, 3, 13, 12), ("p", 13, 12, 13, 4, 15, 4, 15, 13),
         ("p", 15, 13, 15, 7, 17, 7, 17, 15, 14, 20, 7, 20)]
_FUNNEL = [("p", 4, 5, 20, 5, 14, 12, 14, 19, 10, 17, 10, 12, 4, 5)]
_NET = [("C", 5, 7, 1.8), ("C", 5, 17, 1.8), ("C", 12, 5, 1.8), ("C", 12, 12, 1.8), ("C", 12, 19, 1.8), ("C", 19, 12, 1.8),
        ("l", 5, 7, 12, 5), ("l", 5, 7, 12, 12), ("l", 5, 17, 12, 12), ("l", 5, 17, 12, 19), ("l", 12, 5, 19, 12), ("l", 12, 12, 19, 12), ("l", 12, 19, 19, 12)]
_BARS = [("R", 4, 13, 3, 7), ("R", 9, 7, 3, 13), ("R", 14, 10, 3, 10), ("R", 19, 15, 2, 5)]


def _with(base, *more):
    return list(base) + list(more)


GLYPHS: dict[str, list] = {
    # sources
    "camera": [("r", 3, 7, 18, 12), ("p", 8, 7, 9.5, 4.5, 14.5, 4.5, 16, 7), ("c", 12, 13, 3.5)],
    "file": [("p", 6, 3, 14, 3, 19, 8, 19, 21, 6, 21, 6, 3), ("p", 14, 3, 14, 8, 19, 8), ("p", 8, 18, 11, 13, 13, 16, 15, 14, 17, 18)],
    "folder": [("p", 3, 6, 9, 6, 11, 8, 21, 8, 21, 19, 3, 19, 3, 6), ("p", 7, 14, 10, 12, 12, 15, 15, 12, 18, 16)],
    "screen": [("r", 3, 5, 18, 12), ("l", 12, 17, 12, 20), ("l", 8, 20, 16, 20), ("p", 6, 14, 9, 10, 12, 13, 15, 8, 18, 14)],
    # color
    "wheel": [("c", 12, 12, 8), ("C", 12, 7, 1.7), ("C", 16.5, 14, 1.7), ("C", 7.5, 14, 1.7)],
    "swap": [("p", 5, 9, 17, 9), ("p", 14, 6, 17, 9, 14, 12), ("p", 19, 15, 7, 15), ("p", 10, 12, 7, 15, 10, 18)],
    "channels": [("R", 4, 5, 4, 14), ("R", 10, 5, 4, 14), ("R", 16, 5, 4, 14), ("l", 4, 20, 20, 20)],
    "range": [("p", 8, 5, 5, 5, 5, 19, 8, 19), ("p", 16, 5, 19, 5, 19, 19, 16, 19), ("R", 9.5, 9, 5, 6)],
    "equalize": [("R", 4, 11, 3, 8), ("R", 8, 8, 3, 11), ("R", 12, 10, 3, 9), ("R", 16, 6, 3, 13), ("p", 3, 5, 21, 5)],
    "clahe": [("r", 4, 4, 16, 16), ("l", 12, 4, 12, 20), ("l", 4, 12, 20, 12), ("R", 6, 14, 3, 4), ("R", 15, 7, 3, 4)],
    "sun": [("c", 12, 12, 4), ("l", 12, 3, 12, 6), ("l", 12, 18, 12, 21), ("l", 3, 12, 6, 12), ("l", 18, 12, 21, 12),
            ("l", 5.6, 5.6, 7.7, 7.7), ("l", 16.3, 16.3, 18.4, 18.4), ("l", 5.6, 18.4, 7.7, 16.3), ("l", 16.3, 7.7, 18.4, 5.6)],
    "normalize": [("l", 4, 4, 4, 20), ("l", 20, 4, 20, 20), ("p", 8, 12, 16, 12), ("p", 11, 9, 8, 12, 11, 15), ("p", 13, 9, 16, 12, 13, 15)],
    "invert": [("c", 12, 12, 8), ("g", 12, 4, 12, 20, 15, 19.3, 18.5, 17, 20, 12, 18.5, 7, 15, 4.7)],
    "balance": [("l", 12, 4, 12, 20), ("l", 6, 20, 18, 20), ("l", 4, 8, 20, 8), ("p", 4, 8, 2, 14, 8, 14, 4, 8), ("p", 20, 8, 18, 14, 22, 14, 20, 8)],
    "clusters": [("C", 6, 7, 1.7), ("C", 9, 9, 1.7), ("C", 7, 11, 1.7), ("c", 7.5, 9, 5), ("C", 17, 15, 1.7), ("C", 15, 17, 1.7), ("C", 18, 18, 1.7), ("c", 16.5, 16.5, 5)],
    "colorfilter": _FUNNEL,
    "colordist": [("C", 6, 12, 2.5), ("c", 18, 12, 2.5), ("p", 9, 12, 15, 12), ("p", 12, 9, 15, 12, 12, 15)],
    # filters
    "blur": [("c", 12, 12, 3), ("c", 12, 12, 6), ("c", 12, 12, 9)],
    "bilateral": [("a", 4, 4, 16, 16, 90, 180), ("l", 12, 4, 12, 20), ("p", 15, 8, 18, 8), ("p", 15, 12, 19, 12), ("p", 15, 16, 18, 16)],
    "sharpen": [("g", 12, 3, 20, 19, 4, 19), ("l", 12, 9, 12, 14)],
    "nlmeans": [("R", 4, 4, 5, 5), ("R", 15, 4, 5, 5), ("R", 4, 15, 5, 5), ("R", 15, 15, 5, 5), ("r", 9.5, 9.5, 5, 5)],
    "meanshift": [("C", 6, 8, 1.4), ("C", 9, 11, 1.4), ("C", 7, 14, 1.4), ("p", 10, 14, 17, 14), ("p", 14, 11, 17, 14, 14, 17), ("c", 18, 14, 3)],
    "kernel": [("r", 4, 4, 16, 16), ("l", 9.3, 4, 9.3, 20), ("l", 14.7, 4, 14.7, 20), ("l", 4, 9.3, 20, 9.3), ("l", 4, 14.7, 20, 14.7), ("R", 9.8, 9.8, 4.4, 4.4)],
    # morphology
    "morph": [("r", 9, 9, 6, 6), ("r", 4, 4, 16, 16), ("p", 3, 12, 1.5, 12), ("p", 21, 12, 22.5, 12)],
    "distance": [("c", 12, 12, 3), ("c", 12, 12, 6.5), ("c", 12, 12, 10)],
    "skeleton": [("l", 12, 4, 12, 20), ("l", 12, 12, 6, 7), ("l", 12, 12, 18, 7), ("l", 12, 16, 7, 19), ("l", 12, 16, 17, 19)],
    # threshold
    "threshold": [("p", 3, 18, 10, 18, 10, 6, 21, 6), ("l", 3, 21, 21, 21)],
    "adaptive": [("p", 3, 18, 7, 18, 7, 9, 12, 9, 12, 17, 15, 17, 15, 6, 21, 6), ("l", 3, 21, 21, 21)],
    # edges
    "canny": [("p", 4, 17, 8, 8, 13, 13, 17, 5, 20, 12)],
    "sobel": [("R", 4, 4, 5, 16), ("l", 12, 6, 20, 6), ("l", 12, 11, 20, 11), ("l", 12, 16, 20, 16), ("p", 17, 4, 20, 6, 17, 8)],
    "laplacian": [("p", 3, 12, 6, 12, 8, 5, 11, 19, 14, 5, 16, 12, 21, 12)],
    "lsd": [("l", 4, 18, 11, 6), ("l", 13, 18, 20, 9), ("l", 5, 8, 9, 5)],
    "vessel": [("p", 12, 20, 12, 12, 7, 6), ("p", 12, 12, 17, 6), ("p", 12, 15, 17, 13), ("p", 12, 17, 7, 16)],
    # geometry
    "resize": [("r", 4, 4, 16, 16), ("p", 9, 15, 15, 9), ("p", 11, 9, 15, 9, 15, 13), ("p", 13, 15, 9, 15, 9, 11)],
    "rotate": [("a", 4, 4, 16, 16, 60, 270), ("p", 17, 3, 19, 8, 14, 8)],
    "crop": [("p", 7, 3, 7, 17, 21, 17), ("p", 3, 7, 17, 7, 17, 21)],
    "cropbox": [("r", 6, 6, 12, 12), ("R", 4, 4, 4, 4), ("R", 16, 4, 4, 4), ("R", 4, 16, 4, 4), ("R", 16, 16, 4, 4)],
    "perspective": [("g", 8, 5, 16, 5, 21, 19, 3, 19)],
    # shapes
    "contours": [("p", 5, 14, 4, 8, 9, 4, 15, 6, 20, 10, 18, 17, 12, 20, 7, 18, 5, 14)],
    "shapes": [("c", 8, 8, 4), ("r", 12, 12, 8, 8), ("p", 3, 20, 6, 14, 9, 20, 3, 20)],
    "hull": [("C", 6, 7, 1.5), ("C", 18, 6, 1.5), ("C", 20, 15, 1.5), ("C", 11, 20, 1.5), ("C", 12, 12, 1.5), ("p", 6, 7, 18, 6, 20, 15, 11, 20, 6, 7)],
    "minrect": [("p", 6, 4, 20, 9, 16, 20, 2, 15, 6, 4)],
    "houghcircles": [("c", 12, 12, 8), ("C", 12, 12, 1.5), ("l", 12, 12, 19, 9)],
    "houghlines": [("l", 4, 19, 20, 5), ("C", 8, 15, 1.4), ("C", 12, 11, 1.4), ("C", 16, 7, 1.4)],
    "components": [("r", 4, 4, 7, 7), ("r", 13, 4, 7, 7), ("r", 4, 13, 7, 7), ("C", 16.5, 16.5, 3.5)],
    "watershed": [("p", 3, 9, 6, 6, 9, 9, 12, 6, 15, 9, 18, 6, 21, 9), ("p", 3, 15, 6, 12, 9, 15, 12, 12, 15, 15, 18, 12, 21, 15), ("p", 3, 20, 21, 20)],
    "blob": [("C", 8, 9, 3.5), ("C", 16, 8, 2.5), ("C", 14, 16, 4)],
    "mser": [("r", 3, 3, 18, 18), ("r", 7, 7, 10, 10), ("r", 10, 10, 4, 4)],
    "slic": [("r", 4, 4, 16, 16), ("p", 4, 10, 9, 8, 14, 12, 20, 10), ("p", 9, 4, 9, 8), ("p", 14, 12, 14, 20), ("p", 12, 20, 12, 16)],
    "felz": [("C", 6, 7, 1.8), ("C", 17, 6, 1.8), ("C", 12, 12, 1.8), ("C", 7, 18, 1.8), ("C", 18, 17, 1.8), ("l", 6, 7, 12, 12), ("l", 17, 6, 12, 12), ("l", 12, 12, 7, 18), ("l", 12, 12, 18, 17)],
    # features
    "keypoints": [("l", 6, 7, 10, 7), ("l", 8, 5, 8, 9), ("l", 15, 14, 19, 14), ("l", 17, 12, 17, 16), ("l", 6, 17, 10, 17), ("l", 8, 15, 8, 19), ("c", 17, 6, 2)],
    "featurematch": [("r", 3, 7, 7, 10), ("r", 14, 7, 7, 10), ("l", 10, 9, 14, 9), ("l", 10, 12, 14, 15), ("C", 6.5, 12, 1.4), ("C", 17.5, 12, 1.4)],
    "template": [("r", 3, 3, 12, 12), ("c", 15, 15, 4), ("l", 18, 18, 21, 21)],
    "lbp": [("C", 6, 6, 1.5), ("c", 12, 6, 1.5), ("C", 18, 6, 1.5), ("c", 6, 12, 1.5), ("C", 12, 12, 2), ("C", 18, 12, 1.5), ("C", 6, 18, 1.5), ("c", 12, 18, 1.5), ("c", 18, 18, 1.5)],
    "hogviz": [("l", 5, 7, 9, 5), ("l", 12, 6, 12, 10), ("l", 15, 9, 19, 7), ("l", 5, 15, 9, 15), ("l", 12, 14, 14, 18), ("l", 16, 15, 19, 18)],
    # detection
    "haar": [("r", 4, 4, 16, 16), ("R", 4, 4, 8, 16), ("R", 12, 4, 4, 8)],
    "hog": [("r", 4, 4, 16, 16), ("l", 8, 14, 11, 8), ("l", 12, 15, 14, 10), ("l", 15, 14, 17, 9)],
    "qr": [("r", 3, 3, 7, 7), ("r", 14, 3, 7, 7), ("r", 3, 14, 7, 7), ("R", 5, 5, 3, 3), ("R", 16, 5, 3, 3), ("R", 5, 16, 3, 3), ("R", 14, 14, 3, 3), ("R", 18, 18, 3, 3), ("R", 14, 19, 2, 2)],
    "barcode": [("R", 4, 5, 2, 14), ("R", 8, 5, 1.5, 14), ("R", 11, 5, 3, 14), ("R", 16, 5, 1.5, 14), ("R", 19, 5, 1.5, 14)],
    "aruco": [("R", 4, 4, 16, 16), ("R", 7, 7, 4, 4), ("R", 13, 7, 4, 4), ("R", 7, 13, 4, 4)],
    "face": _FACE,
    "facebox": _with(_FACE, ("r", 2, 2, 20, 20)),
    "objectbox": [("r", 3, 6, 18, 14), ("R", 3, 3, 8, 3), ("p", 7, 17, 11, 12, 14, 15, 17, 11)],
    "ocr": [("r", 3, 4, 18, 16), ("p", 6, 15, 9, 7, 12, 15), ("l", 7, 12.5, 11, 12.5), ("p", 14, 8, 17, 8), ("p", 14, 12, 17, 12), ("p", 14, 15, 17, 15)],
    # motion
    "framediff": [("r", 3, 5, 11, 14), ("r", 10, 8, 11, 14)],
    "bgsub": [("r", 4, 4, 16, 16), ("C", 12, 12, 3.5)],
    "flow": [("l", 4, 7, 11, 7), ("p", 9, 5, 11, 7, 9, 9), ("l", 4, 13, 14, 13), ("p", 12, 11, 14, 13, 12, 15), ("l", 4, 19, 9, 19), ("p", 7, 17, 9, 19, 7, 21)],
    "runavg": [("p", 3, 14, 6, 8, 9, 15, 12, 7, 15, 16, 18, 9, 21, 13), ("p", 3, 12, 21, 12)],
    "tracker": [("r", 11, 4, 9, 9), ("C", 7, 17, 1.2), ("C", 4, 19, 1.2), ("p", 4, 19, 7, 17, 11, 13)],
    "trackboxes": [("r", 3, 4, 9, 8), ("r", 12, 11, 9, 8), ("p", 9, 12, 14, 11)],
    # deep learning
    "neural": _NET,
    "yolo": [("r", 3, 5, 18, 14), ("R", 3, 5, 9, 3), ("C", 13, 13, 2), ("p", 7, 17, 10, 11, 13, 17)],
    "globe": [("c", 12, 12, 8), ("a", 8, 4, 8, 16, 0, 360), ("l", 4, 12, 20, 12)],
    "segment": [("p", 5, 14, 4, 8, 9, 4, 15, 6, 20, 10, 18, 17, 12, 20, 7, 18, 5, 14), ("g", 9, 9, 15, 9, 15, 15, 9, 15)],
    "hand": _HAND,
    "pose": [("C", 12, 5, 2.4), ("l", 12, 8, 12, 15), ("l", 12, 10, 6, 13), ("l", 12, 10, 18, 13), ("l", 12, 15, 8, 21), ("l", 12, 15, 16, 21)],
    "facemesh": _with(_FACE, ("l", 8, 10, 15, 10), ("l", 12, 6, 12, 17)),
    "gesture": _with(_HAND, ("C", 19, 5, 1.4)),
    "tag": [("g", 4, 4, 13, 4, 20, 11, 13, 20, 4, 11)],
    "person": [("c", 12, 7, 3.5), ("p", 5, 20, 5, 15, 8, 12, 16, 12, 19, 15, 19, 20, 5, 20)],
    "eye": [("p", 3, 12, 8, 7, 16, 7, 21, 12, 16, 17, 8, 17, 3, 12), ("c", 12, 12, 2.7)],
    "depth": [("g", 3, 17, 12, 21, 21, 17, 12, 13), ("p", 3, 12, 12, 16, 21, 12, 12, 8, 3, 12), ("p", 3, 7, 12, 11, 21, 7, 12, 3, 3, 7)],
    "clip": [("r", 3, 4, 9, 9), ("p", 5, 12, 6, 10, 8, 12, 10, 9), ("p", 14, 12, 21, 12), ("p", 14, 16, 21, 16), ("p", 14, 20, 19, 20), ("p", 8, 13, 8, 19, 12, 19)],
    # operations
    "blend": [("c", 9, 12, 6), ("c", 15, 12, 6)],
    "absdiff": [("r", 3, 7, 12, 12), ("r", 9, 7, 12, 12), ("R", 9, 7.5, 6, 11)],
    "maskop": [("r", 3, 3, 18, 18), ("C", 12, 12, 5)],
    "applymask": [("r", 3, 3, 18, 18), ("g", 7, 17, 11, 8, 14, 13, 16, 10, 19, 17)],
    "stack": [("p", 12, 4, 21, 8, 12, 12, 3, 8, 12, 4), ("p", 3, 12, 12, 16, 21, 12), ("p", 3, 16, 12, 20, 21, 16)],
    "histogram": _BARS,
    "fft": [("l", 4, 20, 20, 20), ("l", 6, 20, 6, 8), ("l", 10, 20, 10, 14), ("l", 14, 20, 14, 5), ("l", 18, 20, 18, 12)],
    "quality": [("c", 12, 10, 6), ("p", 9, 10, 11, 12, 15, 8), ("p", 8, 15, 6, 21, 12, 18, 18, 21, 16, 15)],
    "similarity": [("r", 3, 8, 7, 8), ("c", 17, 12, 4), ("l", 10, 10, 13, 10), ("l", 10, 14, 13, 14)],
    "hash": [("l", 8, 4, 6, 20), ("l", 16, 4, 14, 20), ("l", 4, 9, 20, 9), ("l", 3, 15, 19, 15)],
    # draw and output
    "drawboxes": [("r", 3, 5, 14, 11), ("p", 14, 21, 14, 17, 20, 11, 22, 13, 16, 19, 14, 21)],
    "drawpoints": [("C", 6, 7, 2), ("C", 16, 6, 2), ("C", 10, 14, 2), ("C", 19, 16, 2), ("C", 5, 19, 1.5)],
    "drawcontours": [("p", 5, 14, 4, 8, 9, 4, 15, 6, 20, 10, 18, 17, 12, 20, 7, 18, 5, 14), ("C", 12, 12, 1.6)],
    "drawlines": [("l", 4, 18, 18, 4), ("p", 14, 20, 20, 14, 22, 16, 16, 22, 14, 20)],
    "filterboxes": [("p", 3, 4, 21, 4, 14, 12, 14, 20, 10, 18, 10, 12, 3, 4), ("r", 15, 14, 6, 6)],
    "count": [("p", 6, 6, 9, 4, 9, 11), ("p", 13, 6, 18, 6, 18, 9, 13, 11, 13, 14, 18, 14), ("p", 6, 15, 6, 15), ("p", 6, 19, 12, 19, 12, 15, 6, 15, 6, 19)],
    "text": [("p", 5, 6, 19, 6), ("l", 12, 6, 12, 19), ("l", 9, 19, 15, 19)],
    "record": [("c", 12, 12, 8), ("C", 12, 12, 3.5)],
    "zonecount": [("p", 4, 8, 12, 4, 20, 9, 18, 19, 7, 19, 4, 8), ("p", 9, 13, 11, 15, 15, 11)],
    "linecross": [("l", 3, 12, 21, 12), ("p", 12, 20, 12, 5), ("p", 9, 8, 12, 5, 15, 8)],
    "dataset": [("r", 3, 7, 14, 12), ("p", 17, 5, 21, 5, 21, 15), ("C", 10, 13, 2), ("p", 5, 17, 8, 12, 11, 17), ("p", 12, 3, 12, 6), ("p", 10.5, 4.5, 13.5, 4.5)],
    "target": [("r", 4, 4, 16, 16), ("c", 12, 12, 4), ("l", 12, 1.5, 12, 6), ("l", 12, 18, 12, 22.5), ("l", 1.5, 12, 6, 12), ("l", 18, 12, 22.5, 12)],
    # custom module (flow fragment)
    "puzzle": [("p", 5, 8, 10, 8, 10, 6, 12, 4, 14, 6, 14, 8, 19, 8, 19, 13, 21, 14, 21, 17, 19, 18, 19, 20, 5, 20, 5, 8)],
}

# node type -> (glyph name, letter badge or "")
NODE_GLYPH: dict[str, tuple[str, str]] = {
    "camera": ("camera", ""), "file": ("file", ""), "folder": ("folder", ""), "screen": ("screen", ""),
    "hsv": ("wheel", ""), "cvtcolor": ("swap", ""), "split": ("channels", ""), "inrange": ("range", ""), "equalize": ("equalize", ""),
    "clahe": ("clahe", ""), "brightness": ("sun", ""), "normalize": ("normalize", ""), "invert": ("invert", ""), "whitebalance": ("balance", ""),
    "kmeans": ("clusters", ""), "rgbfilter": ("colorfilter", "R"), "hslfilter": ("colorfilter", "H"), "labfilter": ("colorfilter", "L"),
    "oklchfilter": ("colorfilter", "O"), "cmykfilter": ("colorfilter", "K"), "colordist": ("colordist", ""),
    "blur": ("blur", ""), "bilateral": ("bilateral", ""), "sharpen": ("sharpen", ""), "nlmeans": ("nlmeans", ""), "meanshift": ("meanshift", ""),
    "filter2d": ("kernel", ""),
    "morph": ("morph", ""), "distance": ("distance", ""), "skeleton": ("skeleton", ""),
    "threshold": ("threshold", ""), "adaptive": ("adaptive", ""),
    "canny": ("canny", ""), "sobel": ("sobel", ""), "laplacian": ("laplacian", ""), "lsd": ("lsd", ""), "frangi": ("vessel", ""),
    "resize": ("resize", ""), "rotate": ("rotate", ""), "crop": ("crop", ""), "cropbox": ("cropbox", ""), "perspective": ("perspective", ""),
    "contours": ("contours", ""), "shapes": ("shapes", ""), "hull": ("hull", ""), "minrect": ("minrect", ""), "houghcircles": ("houghcircles", ""),
    "houghlines": ("houghlines", ""), "components": ("components", ""), "watershed": ("watershed", ""), "blob": ("blob", ""), "mser": ("mser", ""),
    "slic": ("slic", ""), "felzenszwalb": ("felz", ""),
    "keypoints": ("keypoints", ""), "featurematch": ("featurematch", ""), "template": ("template", ""), "lbp": ("lbp", ""), "hogviz": ("hogviz", ""),
    "haar": ("haar", ""), "hog": ("hog", ""), "qr": ("qr", ""), "barcode": ("barcode", ""), "aruco": ("aruco", ""), "yunet": ("face", ""),
    "mp_facedetect": ("facebox", ""), "mp_object": ("objectbox", ""), "ocr": ("ocr", ""), "zxing": ("barcode", "Z"),
    "framediff": ("framediff", ""), "bgsub": ("bgsub", ""), "opticalflow": ("flow", ""), "runningavg": ("runavg", ""), "tracker": ("tracker", ""),
    "trackboxes": ("trackboxes", ""),
    "yolo": ("yolo", ""), "yoloonnx": ("yolo", "O"), "yoloworld": ("globe", ""), "sam": ("segment", ""), "mp_hands": ("hand", ""), "mp_pose": ("pose", ""),
    "mp_facemesh": ("facemesh", ""), "mp_gesture": ("gesture", ""), "mp_classify": ("tag", ""), "mp_segment": ("person", ""), "hf_detect": ("neural", "D"),
    "hf_owl": ("eye", ""), "hf_depth": ("depth", ""), "hf_segment": ("segment", "H"), "hf_clip": ("clip", ""),
    "blend": ("blend", ""), "absdiff": ("absdiff", ""), "maskop": ("maskop", ""), "applymask": ("applymask", ""), "stack": ("stack", ""),
    "histogram": ("histogram", ""), "fft": ("fft", ""), "quality": ("quality", ""), "similarity": ("similarity", ""), "imagehash": ("hash", ""),
    "drawboxes": ("drawboxes", ""), "drawpoints": ("drawpoints", ""), "drawcontours": ("drawcontours", ""), "drawlines": ("drawlines", ""),
    "filterboxes": ("filterboxes", ""), "count": ("count", ""), "text": ("text", ""), "recorder": ("record", ""), "zonecount": ("zonecount", ""),
    "linecross": ("linecross", ""), "collector": ("dataset", ""), "trained_target": ("target", ""),
}

CUSTOM_GLYPH = ("puzzle", "")
CUSTOM_CATEGORY = "自訂模組"                 # the category key of custom modules (same value as in plugins/modules.py)
_cache: dict = {}


def glyph_for(type_: str) -> tuple[str, str]:
    """(glyph name, badge letter) for a node type; custom nodes written in code get the puzzle piece."""
    return NODE_GLYPH.get(type_, CUSTOM_GLYPH)


def _draw_glyph(p: QPainter, ops: list, fg: QColor, badge: str) -> None:
    """Paint the ops on the 24 x 24 grid (the painter is already scaled to it)."""
    pen = QPen(fg, 1.7)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    for op in ops:
        k, a = op[0], op[1:]
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if k == "l":
            p.drawLine(QPointF(a[0], a[1]), QPointF(a[2], a[3]))
        elif k in ("p", "g"):
            pts = QPolygonF([QPointF(a[i], a[i + 1]) for i in range(0, len(a), 2)])
            if k == "g":
                p.setBrush(fg)
                p.drawPolygon(pts)
            else:
                p.drawPolyline(pts)
        elif k in ("r", "R"):
            if k == "R":
                p.setBrush(fg)
                p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(a[0], a[1], a[2], a[3]), 1.2, 1.2)
        elif k in ("c", "C"):
            if k == "C":
                p.setBrush(fg)
                p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(a[0], a[1]), a[2], a[2])
        elif k == "a":
            p.drawArc(QRectF(a[0], a[1], a[2], a[3]), int(a[4] * 16), int(a[5] * 16))
    if badge:                                                        # a letter in the lower right corner on a small disc of the background color
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.SURFACE))
        p.drawEllipse(QPointF(18.2, 18.2), 5.2, 5.2)
        f = QFont()
        f.setBold(True)
        f.setPixelSize(8)
        p.setFont(f)
        p.setPen(fg)
        p.drawText(QRectF(13, 13, 10.4, 10.4), Qt.AlignmentFlag.AlignCenter, badge)


def builtin_pixmap(type_: str, category: str, size: int, ratio: float = 2.0) -> QPixmap:
    """The drawing of a node type on a rounded square tinted with its category color, `size` logical pixels square (rendered at `ratio` times that)."""
    key = ("b", type_, category, size, ratio, theme.name())
    if key in _cache:
        return _cache[key]
    px = int(size * ratio)
    img = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    tint = QColor(theme.category_tint(category))
    tint.setAlpha(110 if theme.name() == "light" else 90)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(tint)
    p.drawRoundedRect(QRectF(0.5, 0.5, px - 1, px - 1), px * 0.22, px * 0.22)
    name, badge = glyph_for(type_)
    pad = px * 0.12
    p.translate(pad, pad)
    p.scale((px - 2 * pad) / 24, (px - 2 * pad) / 24)
    _draw_glyph(p, GLYPHS[name], QColor(theme.TEXT), badge)
    p.end()
    pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(ratio)
    _cache[key] = pm
    return pm


def custom_pixmap(grid: list[str], size: int, ratio: float = 2.0) -> QPixmap:
    """A user-painted pixel icon (see plugins/icons.py) at `size` logical pixels square."""
    from ..plugins import icons as icon_store
    key = ("c", tuple(grid), size, ratio)
    if key in _cache:
        return _cache[key]
    n = icon_store.SIZE
    img = QImage(n, n, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            c = icon_store.color_of(ch)
            if c is not None:
                img.setPixelColor(x, y, QColor(c))
    px = int(size * ratio)
    pm = QPixmap.fromImage(img.scaled(px, px, Qt.AspectRatioMode.IgnoreAspectRatio,
                                      Qt.TransformationMode.FastTransformation if px % n == 0 else Qt.TransformationMode.SmoothTransformation))
    pm.setDevicePixelRatio(ratio)
    _cache[key] = pm
    return pm


def pixmap_for(type_: str, size: int = 20, ratio: float = 2.0) -> QPixmap:
    """The icon of a node type or of a custom module ("fragment:<file name>"): the user's pixel icon when there is one, otherwise the drawing."""
    from ..plugins import icons as icon_store
    if type_.startswith("fragment:"):
        grid = icon_store.load(type_)
        return custom_pixmap(grid, size, ratio) if grid else builtin_pixmap("", CUSTOM_CATEGORY, size, ratio)
    cls = NODE_TYPES.get(type_)
    if cls is None:
        return builtin_pixmap("", CUSTOM_CATEGORY, size, ratio)
    if type_ not in NODE_GLYPH:                                        # a node written in code: its own pixel icon, or the puzzle piece
        grid = icon_store.load(type_)
        if grid:
            return custom_pixmap(grid, size, ratio)
    return builtin_pixmap(type_, cls.CATEGORY, size, ratio)


def icon_for(type_: str, size: int = 20) -> QIcon:
    return QIcon(pixmap_for(type_, size))


def glyph_icon(ops: list, size: int = 18, color: str | None = None, ratio: float = 2.0) -> QIcon:
    """An icon from a drawing in the glyph language (see the top of this file), in the theme text color: for tool buttons that are not nodes."""
    key = ("g", id(ops), size, ratio, color, theme.name())
    if key not in _cache:
        px = int(size * ratio)
        img = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(px / 24, px / 24)
        _draw_glyph(p, ops, QColor(color or theme.TEXT), "")
        p.end()
        pm = QPixmap.fromImage(img)
        pm.setDevicePixelRatio(ratio)
        _cache[key] = QIcon(pm)
    return _cache[key]


def clear_cache() -> None:
    """After the theme changed or a custom icon was saved."""
    _cache.clear()
