"""Quick add: like the "click on the canvas and search for a node" of Blender and Unreal.

Double-click empty canvas space, right-click -> Add node, or Ctrl+Space opens this small window.
Type Chinese or English ("edge", "face mesh", "yolo") -> pick with the up / down keys -> Enter adds it; Esc closes.
The search rules are the same as the toolbox on the left (core/catalog.py), so both give the same results.
Custom modules (flows saved as fragments) are listed at the end too, and choosing one inserts the whole group.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout

from ..core.catalog import search
from ..core.node import title_of
from ..core.i18n import T
from . import theme

FRAG_PREFIX = "fragment:"          # A list item whose type starts with this is a custom module (followed by the fragment file name)


class QuickAddPopup(QDialog):
    def __init__(self, parent=None, fragments: dict[str, str] | None = None):
        """fragments: {file name: display name}, the custom modules (may be None)."""
        super().__init__(parent, Qt.WindowType.Popup)
        self.fragments = fragments or {}
        self.chosen: str | None = None
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(T("搜尋節點：中文或 English（例如 edge、face、邊緣、yolo）"))
        self.edit.setClearButtonEnabled(True)
        self.list = QListWidget()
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

    def refill(self, text: str):
        self.list.clear()
        for c in search(text):
            en = T("　{0}", c.TITLE_EN) if c.TITLE_EN and c.TITLE_EN != c.TITLE else ""
            it = QListWidgetItem(T("{0}{1}　·　{2}", title_of(c), en, T(c.CATEGORY)))
            it.setData(Qt.ItemDataRole.UserRole, c.TYPE)
            it.setToolTip(T(c.DESC))
            self.list.addItem(it)
        q = text.lower().split()
        for fname, label in self.fragments.items():
            if all(t in label.lower() for t in q):
                it = QListWidgetItem(T("{0}　·　自訂模塊", label))
                it.setData(Qt.ItemDataRole.UserRole, FRAG_PREFIX + fname)
                self.list.addItem(it)
        if self.list.count():
            self.list.setCurrentRow(0)

    def accept_current(self):
        it = self.list.currentItem()
        if it is not None:
            self.chosen = it.data(Qt.ItemDataRole.UserRole)
            self.accept()

    def eventFilter(self, obj, ev):
        """Up / down in the input box move the list selection and Enter confirms, so the hand does not have to move to the list."""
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
        d.edit.setFocus()
        return d.chosen if d.exec() else None

