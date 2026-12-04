"""Quick add: like the "click on the canvas and search for a node" of Blender and Unreal.

Double-click empty canvas space, right-click -> Add node, or Ctrl+Space opens this small window.
Type Chinese or English ("edge", "face mesh", "yolo") -> pick with the up / down keys -> Enter adds it; Esc closes.
The search rules are the same as the toolbox on the left (core/catalog.py), so both give the same results.
Custom modules (flows saved as fragments) are listed at the end too, and choosing one inserts the whole group.
Every row has a star at its left: click it to make the node a favourite (see favorites.py). Favourites come first in the list and in the library.
"""
from PyQt6.QtCore import QEventLoop, QEvent, QRectF, QSize, Qt
from PyQt6.QtWidgets import (QApplication, QDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QStyledItemDelegate, QVBoxLayout, QWidget)

from ..core.catalog import search
from ..core.node import title_of
from ..core.i18n import T
from . import favorites, node_icons, theme

FRAG_PREFIX = "fragment:"          # A list item whose type starts with this is a custom module (followed by the fragment file name)


class _StarDelegate(QStyledItemDelegate):
    """Row text moved right by the star column, with the star drawn in the column."""

    def paint(self, painter, option, index):
        opt = option
        cell = QRectF(option.rect.left(), option.rect.top(), favorites.STAR_W, option.rect.height())
        opt.rect = option.rect.adjusted(favorites.STAR_W, 0, 0, 0)
        super().paint(painter, opt, index)
        favorites.paint_star(painter, cell, favorites.is_fav(index.data(Qt.ItemDataRole.UserRole)))


class _StarList(QListWidget):
    """A list whose rows have a star column: a click there toggles the favourite instead of choosing the row."""

    def __init__(self, on_star):
        super().__init__()
        self._on_star = on_star
        self._swallow = False
        self.setItemDelegate(_StarDelegate(self))

    def _in_star(self, event) -> QListWidgetItem | None:
        item = self.itemAt(event.position().toPoint())
        if item is not None and event.position().toPoint().x() - self.visualItemRect(item).left() < favorites.STAR_W:
            return item
        return None

    def mousePressEvent(self, event):
        item = self._in_star(event) if event.button() == Qt.MouseButton.LeftButton else None
        if item is not None:
            self._swallow = True
            self._on_star(item.data(Qt.ItemDataRole.UserRole))
            event.accept()
            return
        self._swallow = False
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._swallow:                                   # the release of a star click must not count as choosing the row
            self._swallow = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._in_star(event) is not None:
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class QuickAddPopup(QDialog):
    def __init__(self, parent=None, fragments: dict[str, str] | None = None):
        """fragments: {file name: display name}, the custom modules (may be None)."""
        # Not Qt.Popup: Windows does not let a popup window take part in input-method switching, so Chinese could not be typed here.
        # A frameless dialog is an ordinary active window (IME works); it closes on a click outside, like a popup does (see eventFilter).
        super().__init__(parent, Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("quickadd")
        self.setStyleSheet(f"QDialog#quickadd {{ border: 1px solid {theme.tokens()['border_strong']}; border-radius: 10px; }}")
        self.fragments = fragments or {}
        self.chosen: str | None = None
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(T("搜尋節點：中文或 English（例如 edge、face、邊緣、yolo）"))
        self.edit.setClearButtonEnabled(True)
        self.list = _StarList(self._toggle_star)
        self.list.setIconSize(QSize(20, 20))
        self.hint = QLabel(T("↑↓ 選擇　Enter 新增　Esc 取消"))
        self.hint.setStyleSheet(f"color: {theme.MUTED};")
        lay = QVBoxLayout(self)
        lay.addWidget(self.edit)
        lay.addWidget(self.list, 1)
        lay.addWidget(self.hint)
        self.resize(460, 380)
        self.edit.textChanged.connect(self.refill)
        self.edit.installEventFilter(self)
        self.list.itemActivated.connect(lambda _it: self.accept_current())
        self.list.itemClicked.connect(lambda _it: self.accept_current())
        self.refill("")

    def _toggle_star(self, type_: str):
        """A star was clicked: flip the favourite and redraw the list, keeping the same row selected."""
        favorites.toggle(type_)
        self.refill(self.edit.text(), keep=self.list.currentItem().data(Qt.ItemDataRole.UserRole) if self.list.currentItem() else None)
        self.edit.setFocus()

    def refill(self, text: str, keep: str | None = None):
        """Fill the list for the search text: favourites first (in the order they were starred), then the other nodes, then the custom modules.
        keep = a type to select again after the refill (otherwise the first row)."""
        self.list.clear()
        favs = favorites.items()
        hits = search(text)
        by_type = {c.TYPE: c for c in hits}

        def add(label: str, type_: str, tip: str = ""):
            it = QListWidgetItem(node_icons.icon_for(type_, 20), label)
            it.setData(Qt.ItemDataRole.UserRole, type_)
            if tip:
                it.setToolTip(tip)
            self.list.addItem(it)

        def node_label(c) -> str:
            en = T("　{0}", c.TITLE_EN) if c.TITLE_EN and c.TITLE_EN != c.TITLE else ""
            return T("{0}{1}　·　{2}", title_of(c), en, T(c.CATEGORY))

        q = text.lower().split()
        for t in favs:                                              # favourites that match the search
            if t in by_type:
                add(node_label(by_type[t]), t, T(by_type[t].DESC))
            elif t.startswith(FRAG_PREFIX) and t[len(FRAG_PREFIX):] in self.fragments:
                label = self.fragments[t[len(FRAG_PREFIX):]]
                if all(w in label.lower() for w in q):
                    add(T("{0}　·　自訂模組", label), t)
        for c in hits:
            if c.TYPE not in favs:
                add(node_label(c), c.TYPE, T(c.DESC))
        for fname, label in self.fragments.items():
            if FRAG_PREFIX + fname not in favs and all(w in label.lower() for w in q):
                add(T("{0}　·　自訂模組", label), FRAG_PREFIX + fname)
        row = 0
        if keep is not None:
            row = next((i for i in range(self.list.count()) if self.list.item(i).data(Qt.ItemDataRole.UserRole) == keep), 0)
        if self.list.count():
            self.list.setCurrentRow(row)

    def accept_current(self):
        it = self.list.currentItem()
        if it is not None:
            self.chosen = it.data(Qt.ItemDataRole.UserRole)
            self.accept()

    def showEvent(self, ev):
        super().showEvent(ev)
        QApplication.instance().installEventFilter(self)            # to see clicks outside this window
        self.activateWindow()
        self.edit.setFocus()

    def done(self, r):
        QApplication.instance().removeEventFilter(self)
        super().done(r)

    def eventFilter(self, obj, ev):
        """Up / down in the input box move the list selection and Enter confirms, so the hand does not have to move to the list.
        A mouse press anywhere outside this window closes it (what Qt.Popup used to do for us)."""
        if ev.type() == QEvent.Type.MouseButtonPress and self.isVisible() and isinstance(obj, QWidget):
            if obj is not self and not self.isAncestorOf(obj):            # the press went to a widget of another window or of the main window
                self.reject()
                return False
        if obj is self.edit and ev.type() == ev.Type.KeyPress:
            k = ev.key()
            if k in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                row = self.list.currentRow() + (1 if k == Qt.Key.Key_Down else -1)
                self.list.setCurrentRow(max(0, min(self.list.count() - 1, row)))
                return True
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.accept_current()
                return True
        return super().eventFilter(obj, ev)

    @staticmethod
    def pick(parent, global_pos, fragments=None) -> str | None:
        """Pop up near global_pos and return the chosen node TYPE (or "fragment:file name"); None when cancelled."""
        d = QuickAddPopup(parent, fragments)
        d.move(global_pos)
        # Not exec(): that makes the dialog modal, and Qt then drops clicks on other windows before our click-outside filter can see them.
        loop = QEventLoop()
        d.finished.connect(loop.quit)
        d.show()
        loop.exec()
        return d.chosen
