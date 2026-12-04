"""Quick-action bar: a small floating icon toolbar over the flow canvas, shown while two or more nodes are selected.

Why: wiring and tidying several nodes used to mean dragging every wire by hand. Select the nodes (Ctrl+click, or drag a rectangle) and the bar offers
what you usually want next. Every action is one icon; hover it to see the name, the key and what it does (a small help box drawn by the bar itself,
not Qt's tooltip: that one is not shown when the window is not the active one, e.g. a floating canvas panel, and it waits a moment).

    Daisy chain / Star     connect the selected nodes one after another in the order they were selected / the first one feeds all the others
    Disconnect, Disable, Duplicate, Delete, Save as custom module
    Arrange selected / Arrange all   (like LabVIEW: tidy only the picked nodes, or the whole flow)
    Align top / left, Distribute horizontally / vertically

Placement: drag the grip (the dots at one end) anywhere; on release the bar snaps to the nearest edge of the canvas (left, right, top or bottom) and lays
itself out as a column (left / right) or a row (top / bottom). Edge and position along the edge are remembered in the settings file.

The bar only calls the canvas methods that the keys call too (see canvas.py); it holds no logic of its own. It is a child of the canvas, so it floats over
the flow, and it keeps itself on its edge when the canvas is resized.

Icons are drawn with QPainter (no image files), so they follow the theme colors and any screen scale.
"""
import html

from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QBoxLayout, QFrame, QLabel, QPushButton, QWidget

from ..core import appdata
from ..core.i18n import T
from . import theme

EDGES = ("left", "right", "top", "bottom")
MARGIN = 10          # gap between the bar and the canvas edge


def _c(p: QPainter, x: float, y: float, r: float = 2.4):
    p.drawEllipse(QPointF(x, y), r, r)


def _box(p: QPainter, x: float, y: float, w: float, h: float, fill: bool = False):
    if fill:
        p.save()
        p.setBrush(p.pen().color())
        p.drawRoundedRect(QRectF(x, y, w, h), 1.2, 1.2)
        p.restore()
    else:
        p.drawRoundedRect(QRectF(x, y, w, h), 1.2, 1.2)


# Icon drawings on a 24 x 24 grid. Each takes the painter (pen already set, no brush).
def _icon_chain(p):
    p.drawLine(QPointF(7.4, 12), QPointF(9.6, 12)); p.drawLine(QPointF(14.4, 12), QPointF(16.6, 12))
    for x in (5, 12, 19):
        _c(p, x, 12)


def _icon_star(p):
    for y in (5, 12, 19):
        p.drawLine(QPointF(8, 12), QPointF(16.2, y)); _c(p, 18.5, y)
    _c(p, 5.5, 12)


def _icon_unlink(p):
    _c(p, 4.5, 12); _c(p, 19.5, 12)
    p.drawLine(QPointF(7, 12), QPointF(9.5, 12)); p.drawLine(QPointF(14.5, 12), QPointF(17, 12))
    p.drawLine(QPointF(10.5, 7.5), QPointF(13.5, 16.5))


def _icon_bypass(p):
    p.drawArc(QRectF(5, 6, 14, 14), 120 * 16, -300 * 16)         # power symbol: a ring open at the top ...
    p.drawLine(QPointF(12, 3.5), QPointF(12, 12))                  # ... with a bar


def _icon_copy(p):
    _box(p, 8.5, 8.5, 12, 12); _box(p, 3.5, 3.5, 12, 12)


def _icon_delete(p):
    p.drawLine(QPointF(4.5, 6.5), QPointF(19.5, 6.5)); p.drawLine(QPointF(9.5, 6.5), QPointF(9.5, 4))
    p.drawLine(QPointF(9.5, 4), QPointF(14.5, 4)); p.drawLine(QPointF(14.5, 4), QPointF(14.5, 6.5))
    p.drawPolyline([QPointF(6.5, 6.5), QPointF(7.5, 20), QPointF(16.5, 20), QPointF(17.5, 6.5)])
    p.drawLine(QPointF(10.5, 10), QPointF(10.8, 16.5)); p.drawLine(QPointF(13.5, 10), QPointF(13.2, 16.5))


def _icon_arrange_selected(p):
    pen = p.pen(); dash = QPen(pen); dash.setStyle(Qt.PenStyle.DashLine); dash.setWidthF(1.2)
    p.setPen(dash); p.drawRoundedRect(QRectF(2.5, 2.5, 19, 19), 2, 2); p.setPen(pen)
    _box(p, 6, 6, 5, 5, True); _box(p, 13, 6, 5, 5, True); _box(p, 6, 13, 5, 5, True); _box(p, 13, 13, 5, 5)


def _icon_arrange_all(p):
    for x in (3.5, 13.5):
        for y in (3.5, 13.5):
            _box(p, x, y, 7, 7, True)


def _icon_module(p):
    _box(p, 3.5, 6.5, 17, 14)
    p.drawLine(QPointF(12, 3), QPointF(12, 14)); p.drawLine(QPointF(8.5, 10.5), QPointF(12, 14)); p.drawLine(QPointF(15.5, 10.5), QPointF(12, 14))


def _icon_align_top(p):
    p.drawLine(QPointF(3, 4), QPointF(21, 4)); _box(p, 5, 6, 5, 13); _box(p, 14, 6, 5, 8)


def _icon_align_left(p):
    p.drawLine(QPointF(4, 3), QPointF(4, 21)); _box(p, 6, 5, 13, 5); _box(p, 6, 14, 8, 5)


def _icon_dist_h(p):
    p.drawLine(QPointF(3.5, 3), QPointF(3.5, 21)); p.drawLine(QPointF(20.5, 3), QPointF(20.5, 21)); _box(p, 9.5, 7, 5, 10)


def _icon_dist_v(p):
    p.drawLine(QPointF(3, 3.5), QPointF(21, 3.5)); p.drawLine(QPointF(3, 20.5), QPointF(21, 20.5)); _box(p, 7, 9.5, 10, 5)


ICONS = {"chain": _icon_chain, "star": _icon_star, "unlink": _icon_unlink, "bypass": _icon_bypass, "copy": _icon_copy, "delete": _icon_delete,
         "arrange_sel": _icon_arrange_selected, "arrange_all": _icon_arrange_all, "module": _icon_module,
         "align_top": _icon_align_top, "align_left": _icon_align_left, "dist_h": _icon_dist_h, "dist_v": _icon_dist_v}


class IconButton(QPushButton):
    """A flat square button that draws one of ICONS. The stylesheet draws the hover background, paintEvent the drawing."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.setObjectName("selbtn")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)               # clicking must not take the keyboard away from the canvas

    def paintEvent(self, event):
        super().paintEvent(event)                                 # hover background (no text of its own)
        t = theme.tokens()
        color = QColor(t["accent"] if self.underMouse() and self.isEnabled() else t["text"] if self.isEnabled() else t["muted"])
        if not self.isEnabled():
            color.setAlphaF(0.5)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height()) * 0.64
        p.translate((self.width() - side) / 2, (self.height() - side) / 2)
        p.scale(side / 24, side / 24)
        pen = QPen(color, 1.7)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap); pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        ICONS[self.kind](p)
        p.end()


class Grip(QWidget):
    """The drag handle: a few dots. Moving it moves the whole bar; on release the bar snaps to an edge."""

    def __init__(self, bar):
        super().__init__()
        self.bar = bar
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self._off = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.tokens()["muted"]))
        cx, cy = self.width() / 2, self.height() / 2
        horizontal = self.width() >= self.height()                  # the bar is a column: dots lie in a row
        for k in (-1, 0, 1):
            p.drawEllipse(QPointF(cx + (k * 5 if horizontal else 0), cy + (0 if horizontal else k * 5)), 1.5, 1.5)
        p.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._off = e.globalPosition().toPoint() - self.bar.pos()
            self.bar.begin_drag()

    def mouseMoveEvent(self, e):
        if self._off is not None:
            self.bar.drag_to(e.globalPosition().toPoint() - self._off)

    def mouseReleaseEvent(self, e):
        if self._off is not None:
            self._off = None
            self.bar.snap(self.bar.parentWidget().mapFromGlobal(e.globalPosition().toPoint()))


class SelectionBar(QFrame):
    def __init__(self, canvas, extra_actions=None):
        """canvas: the GraphCanvas it floats over. extra_actions: [(icon, label, key text, tooltip, min nodes, callback)] inserted after the built-in
        editing actions (the main window adds the ones that need the window, such as arranging and saving a custom module)."""
        super().__init__(canvas)
        self.canvas = canvas
        self.setObjectName("selbar")
        t = theme.tokens()
        self.setStyleSheet(
            f"QFrame#selbar {{ background-color: {t['surface']}; border: 1px solid {t['border_strong']}; border-radius: 12px; }}"
            f"QPushButton#selbtn {{ background: transparent; border: none; border-radius: 8px; padding: 0; }}"
            f"QPushButton#selbtn:hover {{ background-color: {t['accent_soft']}; }}"
            f"QPushButton#selbtn:disabled {{ background: transparent; }}"
            f"QLabel#selcount {{ color: {t['muted']}; background: transparent; }}")
        self._muted = t["muted"]
        c = canvas
        self.entries = [
            ("chain", T("串接（依選取順序）"), "C", T("依選取的先後順序一個接一個：第一個 → 第二個 → 第三個…"), 2, c.chain_selected),
            ("star", T("星形連接"), "Shift+C", T("第一個選取的節點接到其他所有選取的節點"), 2, c.star_selected),
            ("unlink", T("斷開連線"), "U", T("斷開選取節點之間的連線（和沒選的節點之間的連線保留）"), 2, c.unlink_selected),
            ("bypass", T("停用／啟用"), "B", T("略過這些節點，影像原樣傳給下游；再按一次恢復"), 1, c.toggle_bypass_selected),
            ("copy", T("複製"), "Ctrl+D", T("複製選取的節點（含參數，不含連線）"), 1, c.duplicate_selected),
            ("delete", T("刪除"), "Del", T("刪除選取的節點與它們的連線"), 1, c.delete_selected),
        ] + list(extra_actions or []) + [
            ("align_top", T("對齊上緣"), "Alt+T", T("選取的節點頂端對齊；會互相錯開，不會疊在一起"), 2, lambda: c.align_selected("top")),
            ("align_left", T("對齊左緣"), "Alt+L", T("選取的節點左邊對齊；會上下錯開，不會疊在一起"), 2, lambda: c.align_selected("left")),
            ("dist_h", T("水平等距"), "Alt+H", T("讓選取的節點左右排開，節點之間的空隙一樣大，不會重疊"), 2, lambda: c.distribute_selected("h")),
            ("dist_v", T("垂直等距"), "Alt+V", T("讓選取的節點上下排開，節點之間的空隙一樣大，不會重疊"), 2, lambda: c.distribute_selected("v")),
        ]
        self.grip = Grip(self)
        self.grip.help_text = ""
        self.count = QLabel("")
        self.count.setObjectName("selcount")
        self.count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.count.help_text = ""
        self.grip.installEventFilter(self)
        self.count.installEventFilter(self)
        self.help = QLabel(canvas)                                    # the hover help box: a child of the canvas, so it floats over the flow
        self.help.setObjectName("selhelp")
        self.help.setWordWrap(True)
        self.help.setTextFormat(Qt.TextFormat.RichText)
        self.help.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)      # it must never take the hover away from the button under it
        self.help.setStyleSheet(f"QLabel#selhelp {{ background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border_strong']};"
                                f" border-radius: 8px; padding: {theme.px(6)}px {theme.px(10)}px; }}")
        self.help.hide()
        self.lay = QBoxLayout(QBoxLayout.Direction.TopToBottom, self)
        self.lay.setContentsMargins(5, 5, 5, 5)
        self.lay.setSpacing(2)
        self.lay.addWidget(self.grip)
        self.lay.addWidget(self.count)
        self.buttons: list[tuple[IconButton, int]] = []
        for icon, label, key, tip, need, fn in self.entries:
            b = IconButton(icon)
            need_note = T("（至少要選 {0} 個節點）", need) if need > 1 else ""
            b.help_text = (f"<b>{html.escape(label)}</b>  <span style='color:{self._muted}'>[{html.escape(key)}]</span><br>{html.escape(tip)}"
                           + (f"<br><span style='color:{self._muted}'>{html.escape(need_note)}</span>" if need_note else ""))
            b.installEventFilter(self)
            b.clicked.connect(lambda _checked=False, f=fn: f())
            self.lay.addWidget(b)
            self.buttons.append((b, need))
        place = appdata.get("selbar_place")
        self.edge, self.frac = "left", 0.5
        if isinstance(place, dict) and place.get("edge") in EDGES:
            self.edge = place["edge"]
            self.frac = min(max(float(place.get("pos", 0.5)), 0.0), 1.0) if isinstance(place.get("pos", 0.5), (int, float)) else 0.5
        self._dragging = False
        canvas.installEventFilter(self)                               # follow the canvas size
        canvas.selection_changed.connect(self.on_selection)
        self.hide()

    def on_selection(self, ids: list):
        """Show the bar for two or more selected nodes; grey out what needs more nodes than are selected."""
        n = len(ids)
        self.count.setText(str(n))
        note = f"<b>{html.escape(T('已選 {0} 個節點', n))}</b><br>{html.escape(T('拖曳這裡，可以把工具列貼到上下左右任一邊'))}"
        self.grip.help_text = self.count.help_text = note
        for b, need in self.buttons:
            b.setEnabled(n >= need)
        self.setVisible(n >= 2)
        if n >= 2:
            self.reposition()

    # ---------- layout and placement ----------
    def _layout_for(self, edge: str):
        """Column on the left / right edge, row on the top / bottom edge. Buttons shrink (down to 16 px) when the canvas is too small to hold them all."""
        vertical = edge in ("left", "right")
        self.lay.setDirection(QBoxLayout.Direction.TopToBottom if vertical else QBoxLayout.Direction.LeftToRight)
        n = len(self.buttons)
        room = (self.canvas.height() if vertical else self.canvas.width()) - 2 * MARGIN
        side = max(16, min(theme.px(32), (room - 10 - 2 * (n + 1) - theme.px(16) - theme.px(22)) // n))
        for b, _need in self.buttons:
            b.setFixedSize(side, side)
        self.grip.setFixedSize(side, theme.px(16)) if vertical else self.grip.setFixedSize(theme.px(16), side)
        self.count.setFixedSize(side, theme.px(22)) if vertical else self.count.setFixedSize(theme.px(22), side)
        self.lay.activate()
        self.resize(self.lay.sizeHint())

    def reposition(self):
        """Put the bar on its edge, at the remembered position along it."""
        if self._dragging:
            return
        W, H = self.canvas.width(), self.canvas.height()
        self._layout_for(self.edge)
        w, h = self.width(), self.height()
        if self.edge in ("left", "right"):
            x = MARGIN if self.edge == "left" else W - w - MARGIN
            y = int(self.frac * H - h / 2)
            y = min(max(y, MARGIN), max(H - h - MARGIN, MARGIN))
        else:
            y = MARGIN if self.edge == "top" else H - h - MARGIN
            x = int(self.frac * W - w / 2)
            x = min(max(x, MARGIN), max(W - w - MARGIN, MARGIN))
        self.move(x, y)
        self.raise_()

    # ---------- dragging (called by the grip) ----------
    def begin_drag(self):
        self._dragging = True
        self.help.hide()
        self.raise_()

    def drag_to(self, top_left):
        """Follow the mouse freely (top_left is in canvas coordinates), but stay inside the canvas."""
        p = top_left
        x = min(max(p.x(), 0), max(self.canvas.width() - self.width(), 0))
        y = min(max(p.y(), 0), max(self.canvas.height() - self.height(), 0))
        self.move(x, y)

    def snap(self, cursor):
        """Mouse released at `cursor` (canvas coordinates): stick to the edge nearest to the cursor and remember where. The cursor, not the bar's
        center, decides: a long row dragged by its grip toward the right edge should go to the right edge even if its middle is still far from it."""
        self._dragging = False
        W, H = max(self.canvas.width(), 1), max(self.canvas.height(), 1)
        cx, cy = min(max(cursor.x(), 0), W), min(max(cursor.y(), 0), H)
        dist = {"left": cx, "right": W - cx, "top": cy, "bottom": H - cy}
        self.edge = min(EDGES, key=lambda e: dist[e])
        self.frac = (cy / H) if self.edge in ("left", "right") else (cx / W)
        appdata.set("selbar_place", {"edge": self.edge, "pos": round(self.frac, 3)})
        self.reposition()

    # ---------- hover help ----------
    def show_help(self, w: QWidget):
        """Show the help box for widget w on the side of the bar that faces the middle of the canvas, clamped inside the canvas."""
        text = getattr(w, "help_text", "")
        if not text:
            return
        h = self.help
        h.setText(text)
        h.setFixedWidth(min(theme.px(340), max(theme.px(160), h.sizeHint().width())))
        h.setFixedHeight(h.heightForWidth(h.width()))
        wr = QRect(w.mapTo(self.canvas, QPoint(0, 0)), w.size())
        gap = 8
        if self.edge == "left":
            x, y = wr.right() + gap, wr.center().y() - h.height() // 2
        elif self.edge == "right":
            x, y = wr.left() - gap - h.width(), wr.center().y() - h.height() // 2
        elif self.edge == "top":
            x, y = wr.center().x() - h.width() // 2, wr.bottom() + gap
        else:
            x, y = wr.center().x() - h.width() // 2, wr.top() - gap - h.height()
        x = min(max(x, 4), max(self.canvas.width() - h.width() - 4, 4))
        y = min(max(y, 4), max(self.canvas.height() - h.height() - 4, 4))
        h.move(x, y)
        h.show()
        h.raise_()

    def eventFilter(self, obj: QObject, event) -> bool:
        t = event.type()
        if obj is self.canvas and t == QEvent.Type.Resize and self.isVisible():
            self.reposition()
        elif t == QEvent.Type.Enter and hasattr(obj, "help_text") and not self._dragging:
            self.show_help(obj)
        elif t in (QEvent.Type.Leave, QEvent.Type.MouseButtonPress, QEvent.Type.Hide) and hasattr(obj, "help_text"):
            self.help.hide()
        return False

    def hideEvent(self, ev):
        self.help.hide()
        super().hideEvent(ev)
