"""Favourite nodes ("star" a node to keep it at the top of the library and of the quick-add search).

The list is stored in the settings file (key "favorites"): node TYPE strings, or "fragment:<file name>" for a custom module. Everything that shows
a star (the library tree, the quick-add window) reads it from here and registers a callback, so a star set in one place shows in the other at once.
This module also draws the star itself (a vector shape, so it needs no font or image file).
"""
import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF

from ..core import appdata
from . import theme

STAR_W = 24                    # width of the star column, in pixels, at the left of a row (the row text starts after it)
_LISTENERS: list = []


def items() -> list[str]:
    raw = appdata.get("favorites")
    return [t for t in raw if isinstance(t, str)] if isinstance(raw, list) else []


def is_fav(type_: str) -> bool:
    return type_ in items()


def toggle(type_: str) -> bool:
    """Add or remove a favourite; returns True when it is a favourite now. New ones go to the end of the list."""
    cur = items()
    if type_ in cur:
        cur.remove(type_)
    else:
        cur.append(type_)
    appdata.set("favorites", cur)
    for cb in list(_LISTENERS):
        try:
            cb()
        except RuntimeError:                       # the widget behind the callback has been deleted
            _LISTENERS.remove(cb)
    return type_ in cur


def on_change(callback) -> None:
    _LISTENERS.append(callback)


def star_polygon(rect: QRectF) -> QPolygonF:
    cx, cy = rect.center().x(), rect.center().y()
    r_out = min(rect.width(), rect.height()) / 2
    r_in = r_out * 0.45
    pts = []
    for i in range(10):
        r = r_out if i % 2 == 0 else r_in
        a = -math.pi / 2 + i * math.pi / 5
        pts.append(QPointF(cx + r * math.cos(a), cy + r * math.sin(a)))
    return QPolygonF(pts)


def paint_star(painter: QPainter, cell: QRectF, filled: bool, hot: bool = False) -> None:
    """Draw a star in the middle of cell: filled yellow for a favourite, an outline otherwise."""
    t = theme.tokens()
    box = QRectF(0, 0, 14, 14)
    box.moveCenter(cell.center())
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if filled:
        painter.setBrush(QColor("#e6a817"))
        painter.setPen(QPen(QColor("#b57f00"), 1))
    else:
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(t["accent"] if hot else t["muted"]), 1.3))
    painter.drawPolygon(star_polygon(box))
    painter.restore()
