"""Quick-action bar: a small floating list at the left edge of the flow canvas, shown while two or more nodes are selected.

Why: wiring and tidying several nodes used to mean dragging every wire by hand. Select the nodes (Ctrl+click, or drag a rectangle) and the bar offers
what you usually want next, each with its key shown next to it:

    Daisy chain / Star     connect the selected nodes one after another in the order they were selected / the first one feeds all the others
    Disconnect, Disable, Duplicate, Delete, Save as custom module
    Arrange selected / Arrange all   (like LabVIEW: tidy only the picked nodes, or the whole flow)
    Align top / left, Distribute horizontally / vertically

The bar only calls the canvas methods that the keys call too (see canvas.py); it holds no logic of its own. It is a child of the canvas, so it
floats over the flow, and it keeps itself at the left edge when the canvas is resized.
"""
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ..core.i18n import T
from . import theme


class SelectionBar(QFrame):
    def __init__(self, canvas, extra_actions=None):
        """canvas: the GraphCanvas it floats over. extra_actions: [(label, key text, tooltip, min nodes, callback)] appended to the built-in ones
        (the main window adds the ones that need the window, such as arranging and saving a custom module)."""
        super().__init__(canvas)
        self.canvas = canvas
        self.setObjectName("selbar")
        t = theme.tokens()
        self.setStyleSheet(
            f"QFrame#selbar {{ background-color: {t['surface']}; border: 1px solid {t['border_strong']}; border-radius: 12px; }}"
            f"QPushButton#selbtn {{ background: transparent; border: none; border-radius: 8px; padding: 0; text-align: left; font-weight: 500; }}"
            f"QPushButton#selbtn:hover {{ background-color: {t['accent_soft']}; }}"
            f"QPushButton#selbtn:disabled {{ background: transparent; }}"
            f"QLabel#selkey {{ color: {t['muted']}; }}"
            f"QLabel#seltitle {{ color: {t['muted']}; padding: 4px 8px 0 8px; }}")
        c = canvas
        self.entries = [
            (T("串接（依選取順序）"), "C", T("依選取的先後順序一個接一個：第一個 → 第二個 → 第三個…"), 2, c.chain_selected),
            (T("星形連接"), "Shift+C", T("第一個選取的節點接到其他所有選取的節點"), 2, c.star_selected),
            (T("斷開連線"), "U", T("斷開選取節點之間的連線（和沒選的節點之間的連線保留）"), 2, c.unlink_selected),
            (T("停用／啟用"), "B", T("略過這些節點，影像原樣傳給下游；再按一次恢復"), 1, c.toggle_bypass_selected),
            (T("複製"), "Ctrl+D", T("複製選取的節點（含參數，不含連線）"), 1, c.duplicate_selected),
            (T("刪除"), "Del", T("刪除選取的節點與它們的連線"), 1, c.delete_selected),
        ] + list(extra_actions or []) + [
            (T("對齊上緣"), "Alt+T", T("選取的節點頂端對齊"), 2, lambda: c.align_selected("top")),
            (T("對齊左緣"), "Alt+L", T("選取的節點左邊對齊"), 2, lambda: c.align_selected("left")),
            (T("水平等距"), "Alt+H", T("在最左與最右的節點之間，左右等距排開（至少三個）"), 3, lambda: c.distribute_selected("h")),
            (T("垂直等距"), "Alt+V", T("在最上與最下的節點之間，上下等距排開（至少三個）"), 3, lambda: c.distribute_selected("v")),
        ]
        self.title = QLabel("")
        self.title.setObjectName("seltitle")
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(2)
        lay.addWidget(self.title)
        self.buttons: list[tuple[QPushButton, int]] = []
        for label, key, tip, need, fn in self.entries:
            b = QPushButton()
            b.setObjectName("selbtn")
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)                  # clicking must not take the keyboard away from the canvas
            row = QHBoxLayout(b)
            row.setContentsMargins(10, 5, 10, 5)
            name, hint = QLabel(label), QLabel(key)
            hint.setObjectName("selkey")
            for w in (name, hint):
                w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            row.addWidget(name, 1)
            row.addSpacing(14)
            row.addWidget(hint)
            b.clicked.connect(lambda _c=False, f=fn: f())
            lay.addWidget(b)
            self.buttons.append((b, need))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        inner.setAutoFillBackground(False)
        self._area, self.inner = scroll, inner
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        canvas.installEventFilter(self)                               # follow the canvas size
        canvas.selection_changed.connect(self.on_selection)
        self.hide()

    def on_selection(self, ids: list):
        """Show the bar for two or more selected nodes; grey out what needs more nodes than are selected."""
        n = len(ids)
        self.title.setText(T("已選 {0} 個節點", n))
        for b, need in self.buttons:
            b.setEnabled(n >= need)
        self.setVisible(n >= 2)
        if n >= 2:
            self.reposition()

    def reposition(self):
        """Left edge of the canvas, vertically centered, as tall as its content but never taller than the canvas (then it scrolls)."""
        self.inner.adjustSize()
        want = self.inner.sizeHint().height() + 4
        room = max(self.canvas.height() - 24, 60)
        h = min(want, room)
        w = max(b.layout().sizeHint().width() for b, _n in self.buttons) + 12 + 18      # widest row + margins + room for the scroll bar
        self.setGeometry(10, max((self.canvas.height() - h) // 2, 8), w, h)
        self.raise_()

    def eventFilter(self, obj: QObject, event) -> bool:
        if obj is self.canvas and event.type() == QEvent.Type.Resize and self.isVisible():
            self.reposition()
        return False
