"""Toolbox: category tree plus search. Use search when there are many nodes and expand categories to browse when there are few.

    search box   filters as you type (Chinese or English names, categories, descriptions, OpenCV function names and port types are all found; rules in core/catalog.py)
    category tree  grouped by category; all matching categories expand automatically while searching. The last category "Custom modules" holds the flow fragments the user saved
    info line    after selecting a node shows its Chinese and English names, a one-line description and inputs / outputs; for a node missing a feature pack it says what to install in the Extension Center
    drag onto the canvas to add a node, or double-click to add
    Node name display can be switched in "View -> Node name display" between Chinese, English and bilingual; refresh() redraws with the current setting

The node list is generated from the registry, so adding a node class adds an entry here automatically (call refresh after custom modules load).
"""
from PyQt6.QtCore import QMimeData, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPen
from PyQt6.QtWidgets import QLabel, QLineEdit, QStyledItemDelegate, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from ..core.catalog import grouped, missing_requirements, search
from ..core import node as node_mod
from ..core.node import NODE_TYPES, TYPE_LABEL, title_of
from . import theme
from ..plugins import catalog as plugin_catalog
from ..plugins import modules
from .canvas import MIME_NODE
from .quickadd import FRAG_PREFIX
from ..core.i18n import T

FRAG_CATEGORY = "自訂模組"


class _CategoryDelegate(QStyledItemDelegate):
    """Draws a thin line above every category row except the first, so categories are easy to tell apart when several are open."""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        if not index.parent().isValid() and index.row() > 0:
            painter.save()
            painter.setPen(QPen(QColor(theme.tokens()["border_strong"]), 1))
            y = option.rect.top()
            painter.drawLine(0, y, option.widget.viewport().width(), y)
            painter.restore()


class NodeTree(QTreeWidget):
    """Tree list from which node entries can be dragged out; category rows cannot be dragged.
    A click anywhere on a category row opens or closes it (not only the small arrow on the left)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setExpandsOnDoubleClick(False)         # a double click is handled below like a second click, otherwise it would toggle twice
        self.setItemDelegate(_CategoryDelegate(self))

    def _toggle_category(self, event) -> bool:
        """Toggle the category row under a left click; True when the event was used. The arrow is handled here too, so it never toggles twice."""
        item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and item is not None and item.parent() is None and item.childCount():
            item.setExpanded(not item.isExpanded())
            event.accept()
            return True
        return False

    def mousePressEvent(self, event):
        if not self._toggle_category(event):
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if not self._toggle_category(event):
            super().mouseDoubleClickEvent(event)

    def mimeData(self, items):
        mime = QMimeData()
        for it in items:
            t = it.data(0, Qt.ItemDataRole.UserRole)
            if t:
                mime.setData(MIME_NODE, t.encode("utf-8"))
                break
        return mime


def _bold(font: QFont) -> QFont:
    f = QFont(font)
    f.setBold(True)
    return f


def port_text(cls) -> str:
    def fmt(ports):
        return T("、").join(T("{0}（{1}）", T(n), T(TYPE_LABEL.get(t, t))) for n, t in ports) or T("無")
    return T("輸入：{0}\n輸出：{1}", fmt(cls.INPUTS), fmt(cls.OUTPUTS))


def names_block(cls) -> str:
    """Name lines for tooltips: Chinese plus English, or English only when node names are shown in English."""
    if node_mod.NAME_MODE == "en":
        return cls.TITLE_EN or cls.TITLE
    return cls.TITLE + (f"\n{cls.TITLE_EN}" if cls.TITLE_EN and cls.TITLE_EN != cls.TITLE else "")


def missing_text(cls) -> str:
    """Hint text when a feature pack is missing; an empty string when nothing is missing."""
    miss = missing_requirements(cls)
    if not miss:
        return ""
    hints = [plugin_catalog.hint_for_module(m) or T("缺少 Python 套件 {0}", m) for m in miss]
    return "；".join(dict.fromkeys(hints))


class Toolbox(QWidget):
    add_requested = pyqtSignal(str)   # Emitted on double-click with the node type (for a custom module it is "fragment:file name")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText(T("搜尋 {0} 個節點：中文或 English（edge、face、邊緣…）", len(NODE_TYPES)))
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(self._refill)
        self.tree = NodeTree()
        self.tree.setHeaderHidden(True)
        self.tree.setDragEnabled(True)
        self.tree.setIndentation(14)
        self.tree.itemDoubleClicked.connect(self._on_double)
        self.tree.currentItemChanged.connect(self._on_current)
        self.count_label = QLabel("")
        self.count_label.setStyleSheet(f"color: {theme.MUTED};")
        self.detail = QLabel(T("選一個節點看說明"))
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet(f"color: {theme.TEXT};")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.search_box)
        lay.addWidget(self.count_label)
        lay.addWidget(self.tree, 1)
        lay.addWidget(self.detail)
        self._refill("")

    def refresh(self):
        """Redraw after the name display mode, custom modules or pack install state changed (the search text is kept)."""
        self.search_box.setPlaceholderText(T("搜尋 {0} 個節點：中文或 English（edge、face、邊緣…）", len(NODE_TYPES)))
        self._refill(self.search_box.text())

    def _refill(self, text: str):
        hits = search(text)
        self.tree.clear()
        for cat, classes in grouped(hits).items():
            top = QTreeWidgetItem([T("{0}（{1}）", T(cat), len(classes))])
            top.setFont(0, _bold(self.tree.font()))
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tree.addTopLevelItem(top)
            for c in classes:
                miss = missing_text(c)
                it = QTreeWidgetItem([title_of(c) + ("  ⚠" if miss else "")])
                it.setData(0, Qt.ItemDataRole.UserRole, c.TYPE)
                it.setToolTip(0, f"{names_block(c)}\n{T(c.DESC)}\n{port_text(c)}" + (f"\n⚠ {miss}" if miss else ""))
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsDragEnabled)
                top.addChild(it)
            top.setExpanded(bool(text.strip()))
        frags = {f: n for f, n in modules.list_fragments().items() if all(t in n.lower() for t in text.lower().split())}
        if frags:
            top = QTreeWidgetItem([T("{0}・流程片段（{1}）", FRAG_CATEGORY, len(frags))])
            top.setFont(0, _bold(self.tree.font()))
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tree.addTopLevelItem(top)
            for fname, label in frags.items():
                it = QTreeWidgetItem([label])
                it.setData(0, Qt.ItemDataRole.UserRole, FRAG_PREFIX + fname)
                it.setToolTip(0, T("你存的自訂模組：按兩下整段插入目前流程"))
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsDragEnabled)
                top.addChild(it)
            top.setExpanded(bool(text.strip()))
        total = len(hits) + len(frags)
        self.count_label.setText(T("符合 {0} / {1} 個", total, len(NODE_TYPES)) if text.strip() else T("共 {0} 個節點", len(NODE_TYPES)))
        if text.strip() and not total:
            self.detail.setText(T("沒有符合的節點。試試別的說法，中文或英文都可以，例如 edge、face、canny、yolo、aruco。"))

    def _on_double(self, item, _col):
        t = item.data(0, Qt.ItemDataRole.UserRole)
        if t:
            self.add_requested.emit(t)

    def _on_current(self, item, _prev):
        t = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if not t:
            return
        if t.startswith(FRAG_PREFIX):
            self.detail.setText(T("自訂模組（流程片段）：按兩下或拖曳到畫布，整段插入。"))
            return
        c = NODE_TYPES[t]
        names = names_block(c)
        extra = T("\n需自備模型檔（到擴充中心下載）") if c.NEEDS_MODEL else ""
        miss = missing_text(c)
        warn = f"\n⚠ {miss}" if miss else ""
        self.detail.setText(f"{names}\n{T(c.DESC)}\n{port_text(c)}{extra}{warn}")
