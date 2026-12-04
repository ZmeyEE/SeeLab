"""Icon editor: paint the icon of a custom module pixel by pixel (32 x 32, 16 colors), the way LabVIEW lets you draw the icon of a VI.

    tools      pencil, eraser, fill, line, rectangle and ellipse (outline or filled), eyedropper; brush size 1 to 4 pixels; mirror painting (left-right symmetry)
    palette    the 16 fixed colors of plugins/icons.py; the eraser paints transparent
    help       "start from the default picture" (the puzzle piece), "import a picture" (any image, scaled to 32 x 32 and snapped to the palette), clear
    preview    the icon at the sizes it is shown at (16, 24 and 32 pixels)
    undo       Undo / Redo buttons and Ctrl+Z / Ctrl+Y while the picture has the keyboard focus (a modal dialog would otherwise hand those keys to the flow's undo)

IconEditor edits one icon and returns the rows; ModuleInfoDialog is the "save as custom module" dialog (name plus icon); edit_icon(parent, key) opens the
editor for a stored icon and saves the result. The drawing algorithms (Bresenham line, midpoint-free ellipse by equation, flood fill) are plain Python on a
list of lists, so they are easy to test without a screen.
"""
from PyQt6.QtCore import QEvent, QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                             QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..core.i18n import T
from ..plugins import icons as store
from . import node_icons, theme

N = store.SIZE
TOOL_KEYS = ["pencil", "eraser", "fill", "line", "rect", "rectf", "ellipse", "ellipsef", "picker"]


# ---------- Drawing on a grid of characters (no Qt) ----------
def line_points(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Bresenham line."""
    pts, dx, dy = [], abs(x1 - x0), -abs(y1 - y0)
    sx, sy, err = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1), dx + dy
    while True:
        pts.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return pts
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def rect_points(x0: int, y0: int, x1: int, y1: int, filled: bool) -> list[tuple[int, int]]:
    xa, xb, ya, yb = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    return [(x, y) for y in range(ya, yb + 1) for x in range(xa, xb + 1) if filled or x in (xa, xb) or y in (ya, yb)]


def ellipse_points(x0: int, y0: int, x1: int, y1: int, filled: bool) -> list[tuple[int, int]]:
    """Cells of the ellipse that fits the box (outline = cells inside whose 4-neighbours are not all inside)."""
    xa, xb, ya, yb = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    cx, cy, rx, ry = (xa + xb) / 2, (ya + yb) / 2, (xb - xa + 1) / 2, (yb - ya + 1) / 2

    def inside(x, y):
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
    cells = {(x, y) for y in range(ya, yb + 1) for x in range(xa, xb + 1) if inside(x, y)}
    if filled:
        return sorted(cells)
    return sorted(c for c in cells if not all((c[0] + dx, c[1] + dy) in cells for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))))


def flood_points(cells: list[list[str]], x: int, y: int) -> list[tuple[int, int]]:
    """The connected area (4-neighbours) of the same character as the cell at x, y."""
    target, seen, stack = cells[y][x], set(), [(x, y)]
    while stack:
        cx, cy = stack.pop()
        if (cx, cy) in seen or not (0 <= cx < N and 0 <= cy < N) or cells[cy][cx] != target:
            continue
        seen.add((cx, cy))
        stack.extend(((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)))
    return sorted(seen)


def quantize(image: QImage) -> list[str]:
    """Any image -> icon rows: scaled to 32 x 32 (keeping the shape, centered) and every pixel snapped to the nearest palette color; mostly transparent pixels stay transparent."""
    img = image.convertToFormat(QImage.Format.Format_ARGB32).scaled(N, N, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    pal = [QColor(c) for c in store.PALETTE]
    rows = [[store.TRANSPARENT] * N for _ in range(N)]
    ox, oy = (N - img.width()) // 2, (N - img.height()) // 2
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.alpha() < 128:
                continue
            best = min(range(len(pal)), key=lambda i: (pal[i].red() - c.red()) ** 2 + (pal[i].green() - c.green()) ** 2 + (pal[i].blue() - c.blue()) ** 2)
            rows[oy + y][ox + x] = "0123456789abcdef"[best]
    return ["".join(r) for r in rows]


# ---------- The painting area ----------
class PixelCanvas(QWidget):
    changed = pyqtSignal()
    picked = pyqtSignal(str)                  # the eyedropper took a color character (or "." for transparent)

    def __init__(self, rows: list[str], cell: int = 14):
        super().__init__()
        self.cell = cell
        self.cells = [list(r) for r in rows]
        self.tool, self.char, self.brush, self.mirror = "pencil", "0", 1, False
        self._undo: list[list[str]] = []
        self._redo: list[list[str]] = []
        self._start: tuple[int, int] | None = None
        self._preview: list[tuple[int, int]] = []
        self._last: tuple[int, int] | None = None
        self.setFixedSize(N * cell, N * cell)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def rows(self) -> list[str]:
        return ["".join(r) for r in self.cells]

    def set_rows(self, rows: list[str], remember: bool = True):
        if remember:
            self._push()
        self.cells = [list(r) for r in rows]
        self.update()
        self.changed.emit()

    # --- undo ---
    def _push(self):
        self._undo.append([r[:] for r in self.cells])
        del self._undo[:-100]
        self._redo.clear()

    def undo(self):
        if self._undo:
            self._redo.append([r[:] for r in self.cells])
            self.cells = self._undo.pop()
            self.update()
            self.changed.emit()

    def redo(self):
        if self._redo:
            self._undo.append([r[:] for r in self.cells])
            self.cells = self._redo.pop()
            self.update()
            self.changed.emit()

    # --- painting ---
    def _cell_at(self, pos: QPoint) -> tuple[int, int]:
        return min(max(pos.x() // self.cell, 0), N - 1), min(max(pos.y() // self.cell, 0), N - 1)

    def _stamp(self, x: int, y: int, ch: str, into: list | None = None):
        """Paint a brush-size square around x, y (and its mirror image when mirror painting is on) into the cells, or collect the cells in `into`."""
        lo = -(self.brush // 2)
        for ddy in range(self.brush):
            for ddx in range(self.brush):
                for px in ((x + lo + ddx), (N - 1 - (x + lo + ddx))) if self.mirror else (x + lo + ddx,):
                    py = y + lo + ddy
                    if 0 <= px < N and 0 <= py < N:
                        if into is None:
                            self.cells[py][px] = ch
                        else:
                            into.append((px, py))

    def _paint_cells(self, pts, ch: str):
        for x, y in pts:
            self._stamp(x, y, ch)

    def _shape(self, a, b) -> list[tuple[int, int]]:
        t = self.tool
        if t == "line":
            return line_points(*a, *b)
        if t in ("rect", "rectf"):
            return rect_points(*a, *b, t == "rectf")
        return ellipse_points(*a, *b, t == "ellipsef")

    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() != Qt.MouseButton.LeftButton and e.button() != Qt.MouseButton.RightButton:
            return
        x, y = self._cell_at(e.position().toPoint())
        ch = store.TRANSPARENT if (self.tool == "eraser" or e.button() == Qt.MouseButton.RightButton) else self.char
        if self.tool == "picker":
            self.picked.emit(self.cells[y][x])
            return
        self._push()
        if self.tool == "fill":
            self._paint_cells(flood_points(self.cells, x, y) if self.cells[y][x] != ch else [], ch)
        elif self.tool in ("pencil", "eraser"):
            self._stamp(x, y, ch)
            self._last = (x, y)
        else:
            self._start = (x, y)
            self._preview = self._shape((x, y), (x, y))
        self._drawing_char = ch
        self.update()

    def mouseMoveEvent(self, e):
        x, y = self._cell_at(e.position().toPoint())
        self._hover = (x, y)
        if e.buttons() & (Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton):
            if self.tool in ("pencil", "eraser") and self._last is not None:
                for px, py in line_points(*self._last, x, y):
                    self._stamp(px, py, self._drawing_char)
                self._last = (x, y)
            elif self._start is not None:
                self._preview = self._shape(self._start, (x, y))
        self.update()

    def mouseReleaseEvent(self, e):
        if self._start is not None:
            x, y = self._cell_at(e.position().toPoint())
            for px, py in self._shape(self._start, (x, y)):
                self._stamp(px, py, self._drawing_char)
        self._start, self._preview, self._last = None, [], None
        self.update()
        self.changed.emit()

    def leaveEvent(self, e):
        self._hover = None
        self.update()

    _hover = None
    _drawing_char = "0"

    def event(self, ev):
        """Take Ctrl+Z / Ctrl+Y for ourselves (the Edit menu's shortcuts are application-wide and would undo the flow behind this dialog)."""
        if ev.type() == QEvent.Type.ShortcutOverride and ev.modifiers() == Qt.KeyboardModifier.ControlModifier and ev.key() in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            ev.accept()
            return True
        if ev.type() == QEvent.Type.KeyPress and ev.modifiers() == Qt.KeyboardModifier.ControlModifier and ev.key() in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            self.undo() if ev.key() == Qt.Key.Key_Z else self.redo()
            return True
        return super().event(ev)

    def paintEvent(self, ev):
        p = QPainter(self)
        t = theme.tokens()
        c = self.cell
        light, dark = QColor(t["surface"]), QColor(t["surface2"])
        over = dict.fromkeys(self._preview, self._drawing_char)
        for y in range(N):
            for x in range(N):
                r = QRect(x * c, y * c, c, c)
                p.fillRect(r, light if (x + y) % 2 == 0 else dark)                       # checkerboard = transparent
                ch = over.get((x, y), self.cells[y][x])
                col = store.color_of(ch)
                if col:
                    p.fillRect(r, QColor(col))
        p.setPen(QPen(QColor(t["border"]), 1))
        for i in range(0, N + 1, 8):                                                   # a stronger line every 8 pixels: easy to count
            p.drawLine(i * c, 0, i * c, N * c)
            p.drawLine(0, i * c, N * c, i * c)
        if self._hover and self.tool not in ("fill", "picker"):
            hx, hy = self._hover
            p.setPen(QPen(QColor(t["accent"]), 2))
            lo = -(self.brush // 2)
            p.drawRect(QRect((hx + lo) * c, (hy + lo) * c, self.brush * c, self.brush * c))
        p.end()


# ---------- The dialog ----------
class IconEditor(QDialog):
    def __init__(self, parent=None, rows: list[str] | None = None, title: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title or T("編輯圖示"))
        self.canvas = PixelCanvas(rows if rows and store.is_valid(rows) else store.blank())
        side = QVBoxLayout()
        grid = QGridLayout()
        grid.setSpacing(4)
        self.tool_group = QButtonGroup(self)
        labels = {"pencil": T("畫筆"), "eraser": T("橡皮擦"), "fill": T("填滿"), "line": T("直線"), "rect": T("方框"), "rectf": T("實心方框"),
                  "ellipse": T("橢圓"), "ellipsef": T("實心橢圓"), "picker": T("取色")}
        for i, key in enumerate(TOOL_KEYS):
            label = labels[key]
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setChecked(key == "pencil")
            b.setProperty("tool", key)
            self.tool_group.addButton(b)
            b.clicked.connect(lambda _c=False, k=key: self._set_tool(k))
            grid.addWidget(b, i // 3, i % 3)
        side.addLayout(grid)
        row = QHBoxLayout()
        row.addWidget(QLabel(T("筆刷大小")))
        self.spin = QSpinBox()
        self.spin.setRange(1, 4)
        self.spin.valueChanged.connect(lambda v: setattr(self.canvas, "brush", v))
        row.addWidget(self.spin)
        row.addStretch()
        side.addLayout(row)
        self.chk_mirror = QCheckBox(T("左右對稱"))
        self.chk_mirror.toggled.connect(lambda on: setattr(self.canvas, "mirror", on))
        side.addWidget(self.chk_mirror)
        pal = QGridLayout()
        pal.setSpacing(3)
        self.swatches = []
        for i, col in enumerate(store.PALETTE):
            b = QPushButton()
            b.setFixedSize(26, 26)
            b.setCheckable(True)
            b.setToolTip(col)
            b.setStyleSheet(f"QPushButton {{ background-color: {col}; border: 1px solid #888; border-radius: 4px; }}"
                            f"QPushButton:checked {{ border: 3px solid {theme.tokens()['accent']}; }}")
            b.clicked.connect(lambda _c=False, k="0123456789abcdef"[i]: self._set_char(k))
            pal.addWidget(b, i // 4, i % 4)
            self.swatches.append(b)
        self.swatches[0].setChecked(True)
        side.addLayout(pal)
        self.preview = QLabel()
        prow = QHBoxLayout()
        prow.addWidget(QLabel(T("預覽")))
        prow.addWidget(self.preview)
        prow.addStretch()
        side.addLayout(prow)
        for text, fn in ((T("復原"), lambda: self.canvas.undo()), (T("取消復原"), lambda: self.canvas.redo()), (T("清除"), self._clear),
                         (T("用預設圖當底"), self._from_default), (T("匯入圖片…"), self._import)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, f=fn: f())
            side.addWidget(b)
        side.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        body = QHBoxLayout()
        body.addWidget(self.canvas)
        body.addLayout(side)
        lay = QVBoxLayout(self)
        lay.addLayout(body)
        hint = QLabel(T("32 × 32 像素、16 色。左鍵畫、右鍵擦；Ctrl+Z 復原。"))
        hint.setStyleSheet(f"color: {theme.MUTED};")
        lay.addWidget(hint)
        lay.addWidget(buttons)
        self.canvas.changed.connect(self._update_preview)
        self.canvas.picked.connect(self._picked)
        self._update_preview()

    def _set_tool(self, key: str):
        self.canvas.tool = key

    def _set_char(self, ch: str):
        self.canvas.char = ch
        for i, b in enumerate(self.swatches):
            b.setChecked("0123456789abcdef"[i] == ch)
        if self.canvas.tool in ("eraser", "picker"):                     # choosing a color means painting with it
            self.canvas.tool = "pencil"
            for b in self.tool_group.buttons():
                b.setChecked(b.property("tool") == "pencil")

    def _picked(self, ch: str):
        if ch != store.TRANSPARENT:
            self._set_char(ch)

    def _clear(self):
        self.canvas.set_rows(store.blank())

    def _from_default(self):
        """The puzzle-piece drawing as a starting point: painted at 32 x 32 and snapped to the palette."""
        pm = node_icons.builtin_pixmap("", node_icons.CUSTOM_CATEGORY, N, 1.0)
        self.canvas.set_rows(quantize(pm.toImage()))

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, T("匯入圖片…"), "", "Images (*.png *.jpg *.jpeg *.bmp *.gif *.ico)")
        if path:
            img = QImage(path)
            if not img.isNull():
                self.canvas.set_rows(quantize(img))

    def _update_preview(self):
        from PyQt6.QtGui import QPixmap
        rows = self.canvas.rows()
        w = 16 + 24 + 32 + 24
        out = QPixmap(w, 34)
        out.fill(Qt.GlobalColor.transparent)
        p = QPainter(out)
        x = 0
        for s in (16, 24, 32):
            p.drawPixmap(x, 0, node_icons.custom_pixmap(rows, s, 1.0))
            x += s + 8
        p.end()
        self.preview.setPixmap(out)

    def rows(self) -> list[str]:
        return self.canvas.rows()


class ModuleInfoDialog(QDialog):
    """"Save as custom module": the name and, if wanted, an icon."""

    def __init__(self, parent=None, name: str = ""):
        super().__init__(parent)
        self.setWindowTitle(T("存成自訂模組"))
        self.rows: list[str] | None = None
        self.edit = QLineEdit(name)
        self.btn = QPushButton()
        self.btn.setFixedSize(72, 72)
        self.btn.setToolTip(T("按一下畫這個模組的圖示（可以不畫）"))
        self.btn.clicked.connect(self._edit_icon)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(T("模組名稱：")))
        lay.addWidget(self.edit)
        row = QHBoxLayout()
        row.addWidget(QLabel(T("圖示：")))
        row.addWidget(self.btn)
        row.addStretch()
        lay.addLayout(row)
        lay.addWidget(buttons)
        self._show_icon()

    def _show_icon(self):
        from PyQt6.QtGui import QIcon
        pm = node_icons.custom_pixmap(self.rows, 64, 1.0) if self.rows else node_icons.builtin_pixmap("", node_icons.CUSTOM_CATEGORY, 64, 1.0)
        self.btn.setIcon(QIcon(pm))
        self.btn.setIconSize(pm.size())

    def _edit_icon(self):
        dlg = IconEditor(self, self.rows)
        if dlg.exec():
            self.rows = dlg.rows() if any(set(r) != {store.TRANSPARENT} for r in dlg.rows()) else None
            self._show_icon()


def edit_icon(parent, key: str) -> bool:
    """Open the editor for the stored icon of `key` (a node type or "fragment:<file>") and save the result. True when it was changed."""
    dlg = IconEditor(parent, store.load(key))
    if not dlg.exec():
        return False
    store.save(key, dlg.rows())
    node_icons.clear_cache()
    return True
