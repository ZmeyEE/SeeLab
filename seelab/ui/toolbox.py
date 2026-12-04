"""Toolbox: category tree plus search. Use search when there are many nodes and expand categories to browse when there are few.

    search box   filters as you type (Chinese or English names, categories, descriptions, OpenCV function names and port types are all found; rules in core/catalog.py)
    category tree  grouped by category; all matching categories expand automatically while searching. The last category "Custom modules" holds the flow fragments the user saved
    info line    after selecting a node shows its Chinese and English names, a one-line description and inputs / outputs; for a node missing a feature pack it says what to install in the Extension Center
    drag onto the canvas to add a node, or double-click to add
    Node name display can be switched in "View -> Node name display" between Chinese, English and bilingual; refresh() redraws with the current setting

The node list is generated from the registry, so adding a node class adds an entry here automatically (call refresh after custom modules load).
"""
from PyQt6.QtCore import QMimeData, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPen
from PyQt6.QtWidgets import QLabel, QLineEdit, QMenu, QStyledItemDelegate, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from ..core.catalog import grouped, missing_requirements, search
from ..core import node as node_mod
from ..core.node import NODE_TYPES, TYPE_LABEL, title_of
from . import favorites, node_icons, theme
from ..plugins import catalog as plugin_catalog
from ..plugins import icons as icon_store
from ..plugins import modules
from .canvas import MIME_NODE
from .quickadd import FRAG_PREFIX
from ..core.i18n import T

FRAG_CATEGORY = "自訂模組"
ICON_PX = 20                         # size of the node icons in the list
FAV_KEY = "★"                       # role value that marks the favourites group (not a node category)
CAT_ROLE = Qt.ItemDataRole.UserRole + 1


class _CategoryDelegate(QStyledItemDelegate):
    """Draws a thin line above every category row except the first, so categories are easy to tell apart when several are open,
    and a star column at the left of every node row (filled = favourite)."""

    def paint(self, painter, option, index):
        child = index.parent().isValid()
        if child:
            cell = QRectF(option.rect.left(), option.rect.top(), favorites.STAR_W, option.rect.height())
            option.rect = option.rect.adjusted(favorites.STAR_W, 0, 0, 0)
        super().paint(painter, option, index)
        if child:
            favorites.paint_star(painter, cell, favorites.is_fav(index.data(Qt.ItemDataRole.UserRole)))
        elif index.row() > 0:
            painter.save()
            painter.setPen(QPen(QColor(theme.tokens()["border_strong"]), 1))
            y = option.rect.top()
            painter.drawLine(0, y, option.widget.viewport().width(), y)
            painter.restore()


class NodeTree(QTreeWidget):
    """Tree list from which node entries can be dragged out; category rows cannot be dragged.
    A click anywhere on a category row opens or closes it (not only the small arrow on the left); a click on the star of a node row toggles its favourite."""

    star_clicked = pyqtSignal(str)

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

    def _star_at(self, event) -> str | None:
        """The node type whose star is under a left click, or None."""
        pt = event.position().toPoint()
        item = self.itemAt(pt)
        if event.button() == Qt.MouseButton.LeftButton and item is not None and item.parent() is not None:
            t = item.data(0, Qt.ItemDataRole.UserRole)
            if t and pt.x() - self.visualItemRect(item).left() < favorites.STAR_W:
                return t
        return None

    def mousePressEvent(self, event):
        star = self._star_at(event)
        if star is not None:
            self.star_clicked.emit(star)
            event.accept()
        elif not self._toggle_category(event):
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._star_at(event) is not None:
            event.accept()                                      # the second click of a quick double click on a star
        elif not self._toggle_category(event):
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
    icons_changed = pyqtSignal()      # A custom module's icon was painted or removed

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
        self.tree.setIconSize(QSize(ICON_PX, ICON_PX))
        self.tree.itemDoubleClicked.connect(self._on_double)
        self.tree.currentItemChanged.connect(self._on_current)
        self.tree.star_clicked.connect(favorites.toggle)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        favorites.on_change(self._on_favorites_changed)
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

    def _context_menu(self, pos):
        """Right-click on a custom module (a saved flow fragment, or a node written in code): paint or remove its icon."""
        item = self.tree.itemAt(pos)
        t = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        if not t or not (t.startswith(FRAG_PREFIX) or (t in NODE_TYPES and t not in node_icons.NODE_GLYPH)):
            return
        menu = QMenu(self)
        menu.addAction(T("編輯圖示…"), lambda: self._edit_icon(t))
        if icon_store.load(t):
            menu.addAction(T("移除圖示"), lambda: self._remove_icon(t))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _edit_icon(self, key: str):
        from .icon_editor import edit_icon
        if edit_icon(self.window(), key):
            self.refresh()
            self.icons_changed.emit()

    def _remove_icon(self, key: str):
        icon_store.delete(key)
        node_icons.clear_cache()
        self.refresh()
        self.icons_changed.emit()

    def _on_favorites_changed(self):
        """A star was set or cleared (here or in the quick-add window): redraw, keeping the open categories, the scroll position and the selected row."""
        opened = {self.tree.topLevelItem(i).data(0, CAT_ROLE) for i in range(self.tree.topLevelItemCount()) if self.tree.topLevelItem(i).isExpanded()}
        cur = self.tree.currentItem()
        cur_type = cur.data(0, Qt.ItemDataRole.UserRole) if cur is not None else None
        pos = self.tree.verticalScrollBar().value()
        self._refill(self.search_box.text(), opened)
        self.tree.verticalScrollBar().setValue(pos)
        if cur_type:
            for i in range(self.tree.topLevelItemCount()):
                top = self.tree.topLevelItem(i)
                for j in range(top.childCount()):
                    if top.child(j).data(0, Qt.ItemDataRole.UserRole) == cur_type:
                        self.tree.setCurrentItem(top.child(j))
                        return

    def _node_item(self, c) -> QTreeWidgetItem:
        miss = missing_text(c)
        it = QTreeWidgetItem([title_of(c) + ("  ⚠" if miss else "")])
        it.setData(0, Qt.ItemDataRole.UserRole, c.TYPE)
        it.setIcon(0, node_icons.icon_for(c.TYPE, ICON_PX))
        it.setToolTip(0, f"{names_block(c)}\n{T(c.DESC)}\n{port_text(c)}" + (f"\n⚠ {miss}" if miss else ""))
        it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsDragEnabled)
        return it

    def _frag_item(self, fname: str, label: str) -> QTreeWidgetItem:
        it = QTreeWidgetItem([label])
        it.setData(0, Qt.ItemDataRole.UserRole, FRAG_PREFIX + fname)
        it.setIcon(0, node_icons.icon_for(FRAG_PREFIX + fname, ICON_PX))
        it.setToolTip(0, T("你存的自訂模組：按兩下整段插入目前流程"))
        it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsDragEnabled)
        return it

    def _top(self, title: str, key: str, expanded: bool) -> QTreeWidgetItem:
        top = QTreeWidgetItem([title])
        top.setFont(0, _bold(self.tree.font()))
        top.setFlags(Qt.ItemFlag.ItemIsEnabled)
        top.setData(0, CAT_ROLE, key)
        self.tree.addTopLevelItem(top)
        top.setExpanded(expanded)
        return top

    def _refill(self, text: str, opened: set | None = None):
        """opened = the category keys to keep open (after a star change); None = the default (everything closed, all open while searching; favourites always open)."""
        hits = search(text)
        searching = bool(text.strip())

        def is_open(key: str) -> bool:
            return (key in opened) if opened is not None else searching

        self.tree.clear()
        frags = {f: n for f, n in modules.list_fragments().items() if all(t in n.lower() for t in text.lower().split())}
        by_type = {c.TYPE: c for c in hits}
        favs = [t for t in favorites.items() if t in by_type or (t.startswith(FRAG_PREFIX) and t[len(FRAG_PREFIX):] in frags)]
        if favs:                                                       # the favourites group is the first row, open at the top of the library
            top = self._top(T("★ 常用（{0}）", len(favs)), FAV_KEY, True)
            for t in favs:
                top.addChild(self._node_item(by_type[t]) if t in by_type else self._frag_item(t[len(FRAG_PREFIX):], frags[t[len(FRAG_PREFIX):]]))
        for cat, classes in grouped(hits).items():
            top = self._top(T("{0}（{1}）", T(cat), len(classes)), cat, is_open(cat))
            for c in classes:
                top.addChild(self._node_item(c))
        if frags:
            top = self._top(T("{0}・流程片段（{1}）", FRAG_CATEGORY, len(frags)), FRAG_CATEGORY, is_open(FRAG_CATEGORY))
            for fname, label in frags.items():
                top.addChild(self._frag_item(fname, label))
        total = len(hits) + len(frags)
        self.count_label.setText(T("符合 {0} / {1} 個", total, len(NODE_TYPES)) if searching else T("共 {0} 個節點", len(NODE_TYPES)))
        if searching and not total:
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
