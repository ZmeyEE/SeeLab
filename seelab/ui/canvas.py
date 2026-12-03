"""Timeline canvas: visualization and editor of the Graph.

Division of labor: the Graph is the data (nodes, edges); the graphics items here are only the view, every edit changes the Graph first and then the view is rebuilt from it.
    NodeItem   the box; input ports on the left from INPUTS, output ports on the right from OUTPUTS, port names beside them, this node's time at the bottom
    PortItem   a port; color by type (image, boxes, points, contours, lines, value); drag from an output port to an input port of another node to connect
    EdgeItem   an edge (Bezier curve, color of the source port type); selectable, Delete removes it
    GraphCanvas  drag and drop to create nodes (from the toolbox), drag to connect, Delete, Ctrl+wheel zoom, failing nodes marked red

Whether a connection is legal is decided by Graph.connect (no cycles, not to itself, compatible types, one edge per input port); the view does not repeat the rules.
"""
import json

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (QApplication, QGraphicsEllipseItem, QGraphicsItem, QGraphicsPathItem, QGraphicsScene,
                             QMenu, QGraphicsTextItem, QGraphicsView, QStyle)

from ..core.graph import Graph
from ..core.node import NODE_TYPES, TYPE_LABEL, compatible, title_of
from . import theme
from ..core.i18n import T

NODE_W, PORT_R, ROW_H, HEAD_H = 210, 7, 22, 30
MIME_NODE = "application/x-node-type"
CLIP_MARK = "SEELAB-FRAGMENT:"           # Marker at the start of the clipboard text; on paste it tells whether the text is nodes we copied
TYPE_COLOR = {"image": theme.CYAN, "boxes": "#F0A04B", "points": "#B07CD8", "contours": "#6CC070",
              "lines": "#E58BB0", "value": "#9AA0A6", "any": "#555555"}


def _bezier(p0: QPointF, p1: QPointF) -> QPainterPath:
    path = QPainterPath(p0)
    dx = max(abs(p1.x() - p0.x()), 40)
    path.cubicTo(QPointF(p0.x() + dx * 0.5, p0.y()), QPointF(p1.x() - dx * 0.5, p1.y()), p1)
    return path


def _routed(p0: QPointF, p1: QPointF, blockers: list[QRectF]) -> QPainterPath:
    """Edge path: a Bezier curve by default; if it passes through other nodes (drawn behind a node the line would look like it comes out of that node),
    it is rerouted above or below those nodes (the side closer to the midpoint of the line) and then joins the end point.
    shortcut: only "passing through" is checked; the detour arc itself is not checked against a third node. When nodes are crowded, just drag them apart.
    """
    straight = _bezier(p0, p1)
    hit = [r for r in blockers if any(r.contains(straight.pointAtPercent(i / 40)) for i in range(1, 40))]
    if not hit:
        return straight
    top, bottom = min(r.top() for r in hit) - 26, max(r.bottom() for r in hit) + 26
    mid_y = (p0.y() + p1.y()) / 2
    y = top if abs(mid_y - top) <= abs(mid_y - bottom) else bottom
    # Climb to the detour height before the left edge of the blocking node and come back down to the end point after its right edge (starting the climb right above the node would cut the curve into the node)
    ax = max(min(r.left() for r in hit) - 22, p0.x() + 14)
    bx = min(max(r.right() for r in hit) + 22, p1.x() - 14)
    path = QPainterPath(p0)
    path.cubicTo(QPointF(ax, p0.y()), QPointF(ax - 14, y), QPointF(ax, y))
    path.lineTo(bx, y)
    path.cubicTo(QPointF(bx + 14, y), QPointF(bx, p1.y()), p1)
    return path


class PortItem(QGraphicsEllipseItem):
    def __init__(self, node_item: "NodeItem", index: int, is_output: bool, y: float, name: str, tp: str):
        x = NODE_W if is_output else 0
        super().__init__(x - PORT_R, y - PORT_R, PORT_R * 2, PORT_R * 2, node_item)
        self.node_item, self.index, self.is_output, self.port_type = node_item, index, is_output, tp   # Cannot be called type: it would override QGraphicsItem.type()
        self.setBrush(QBrush(QColor(theme.WHITE)))
        self.setPen(QPen(QColor(TYPE_COLOR.get(tp, theme.CYAN)), 3))
        self.setToolTip(T("{0}（{1}）", T(name), T(TYPE_LABEL.get(tp, tp))))
        self.setZValue(2)

    def center(self) -> QPointF:
        return self.scenePos() + self.rect().center()


class NodeItem(QGraphicsPathItem):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.edges: list["EdgeItem"] = []
        self.has_error = False
        rows = max(len(node.INPUTS), len(node.OUTPUTS), 1)
        self.height = HEAD_H + rows * ROW_H + 18
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        path = QPainterPath()
        path.addRoundedRect(0, 0, NODE_W, self.height, 8, 8)
        self.setPath(path)
        self.setBrush(QBrush(QColor(theme.CREAM)))
        self._restyle()

        title = QGraphicsTextItem(title_of(type(node)), self)
        title.setDefaultTextColor(QColor(theme.TEXT))
        title.setFont(QFont("Microsoft JhengHei", 10, QFont.Weight.Bold))
        title.setPos(8, 2)
        self.ms_label = QGraphicsTextItem("", self)
        self.ms_label.setDefaultTextColor(QColor(theme.MUTED))
        self.ms_label.setFont(QFont("Microsoft JhengHei", 8))
        self.ms_label.setPos(8, self.height - 22)

        def y_of(i):
            return HEAD_H + ROW_H * i + ROW_H / 2

        self.in_ports, self.out_ports = [], []
        for i, (name, tp) in enumerate(node.INPUTS):
            self.in_ports.append(PortItem(self, i, False, y_of(i), name, tp))
            self._port_label(T(name), 12, y_of(i), left=True)
        for i, (name, tp) in enumerate(node.OUTPUTS):
            self.out_ports.append(PortItem(self, i, True, y_of(i), name, tp))
            self._port_label(T(name), NODE_W - 12, y_of(i), left=False)
        self.setPos(*node.pos)

    def _port_label(self, text: str, x: float, y: float, left: bool):
        t = QGraphicsTextItem(text, self)
        t.setDefaultTextColor(QColor(theme.MUTED))
        t.setFont(QFont("Microsoft JhengHei", 8))
        w = t.boundingRect().width()
        t.setPos(x if left else x - w, y - 11)

    def paint(self, painter, option, widget=None):
        option.state &= ~QStyle.StateFlag.State_Selected   # The selection outline is already shown by the pink border from _restyle; do not stack Qt's default dashed line on top
        super().paint(painter, option, widget)

    def _restyle(self):
        self.setOpacity(0.5 if self.node.bypass else 1.0)           # Disabled nodes are translucent with a dashed border
        if self.node.bypass:
            self.setPen(QPen(QColor(theme.MUTED), 2, Qt.PenStyle.DashLine))
        elif self.has_error:
            self.setPen(QPen(QColor(theme.ERROR), 3))
        elif self.isSelected():
            self.setPen(QPen(QColor(theme.PINK), 3))
        else:
            self.setPen(QPen(QColor(theme.MINT), 2))

    def set_error(self, has_error: bool):
        if has_error != self.has_error:
            self.has_error = has_error
            self._restyle()

    def set_ms(self, ms, slow: bool = False):
        """slow=True: this node takes most of the frame time, and its time text turns red so the bottleneck is visible at a glance."""
        self.ms_label.setPlainText("" if ms is None else f"{ms:.1f} ms")
        self.ms_label.setDefaultTextColor(QColor(theme.ERROR if slow else theme.MUTED))

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._restyle()
        elif change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self.node.pos = (self.pos().x(), self.pos().y())
            sc = self.scene()
            # Moving one node can make other edges start (or stop) passing through it, so the edges of the whole graph are recomputed
            for e in ([i for i in sc.items() if isinstance(i, EdgeItem)] if sc else self.edges):
                e.refresh()
        return super().itemChange(change, value)


class EdgeItem(QGraphicsPathItem):
    def __init__(self, src: NodeItem, sport: int, dst: NodeItem, dport: int):
        super().__init__()
        self.src, self.sport, self.dst, self.dport = src, sport, dst, dport
        self.color = QColor(TYPE_COLOR.get(src.node.OUTPUTS[sport][1], theme.CYAN))
        self.setZValue(-1)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setPen(QPen(self.color, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        src.edges.append(self); dst.edges.append(self)
        self.refresh()

    def refresh(self):
        sc = self.scene()
        blockers = [n.sceneBoundingRect().adjusted(-4, -4, 4, 4) for n in sc.items()
                    if isinstance(n, NodeItem) and n is not self.src and n is not self.dst] if sc else []
        self.setPath(_routed(self.src.out_ports[self.sport].center(), self.dst.in_ports[self.dport].center(), blockers))

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.setPen(QPen(QColor(theme.PINK) if value else self.color, 5 if value else 3,
                             Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        return super().itemChange(change, value)


class GraphCanvas(QGraphicsView):
    node_selected = pyqtSignal(object)   # Node or None
    graph_edited = pyqtSignal()          # Structure changed (add, delete, connect)
    nodes_moved = pyqtSignal()           # A node drag ended and the position really changed (for undo)
    quick_add_requested = pyqtSignal(object, bool)   # (scene coordinates, whether to connect after the selected node): open the quick-add window
    save_module_requested = pyqtSignal()             # Right-click "Save as custom module"
    fragment_drop_requested = pyqtSignal(str, object)  # A custom module was dragged in from the toolbox: (fragment file name, scene coordinates)

    def __init__(self, graph: Graph, parent=None):
        super().__init__(parent)
        self.graph = graph
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QBrush(QColor(theme.WHITE)))
        self.setAcceptDrops(True)
        # Controls: left-drag on empty space = rubber-band select; middle-drag = pan the canvas; Ctrl+wheel = zoom around the cursor; wheel = scroll vertically
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._panning: QPointF | None = None
        self._items: dict[str, NodeItem] = {}
        self._drag_src: PortItem | None = None
        self._press_pos: dict[str, tuple] = {}     # Position of each node at mouse press; compared on release to see whether anything moved
        self._temp: QGraphicsPathItem | None = None
        self._scene.selectionChanged.connect(self._on_selection)
        self.rebuild()

    # ---------- Graph -> scene ----------
    def set_graph(self, graph: Graph, fit: bool = True):
        self.graph = graph
        self.rebuild()
        if fit:
            self.fit_all()
        self.node_selected.emit(None)

    def select_node(self, node_id: str):
        """Select only the given nodes (after adding a node, so the user can keep chaining)."""
        self._scene.clearSelection()
        if node_id in self._items:
            self._items[node_id].setSelected(True)

    # ---------- Select all, copy / paste, context menu ----------
    def auto_arrange(self) -> int:
        """One-click arrange: with two or more nodes selected only those are arranged, otherwise all of them; returns the number of nodes moved.
        The top-left corner stays in place (the whole graph does not jump away), and after arranging the view is zoomed to show everything.
        """
        from ..core.layout import apply_layout
        ids = self.selected_ids()
        moved = apply_layout(self.graph, ids if len(ids) >= 2 else None)
        if moved:
            keep = set(ids)
            self.rebuild()
            for nid in keep:
                if nid in self._items:
                    self._items[nid].setSelected(True)
            self.fit_all()
            self.graph_edited.emit()
        return moved

    def select_all(self):
        for it in self._items.values():
            it.setSelected(True)

    def selected_ids(self) -> list[str]:
        return [i.node.id for i in self._scene.selectedItems() if isinstance(i, NodeItem)]

    def copy_selected(self):
        """Put the selected nodes (with the connections between them) on the system clipboard as JSON; they can be pasted into this or another window's flow."""
        ids = self.selected_ids()
        if ids:
            QApplication.clipboard().setText(CLIP_MARK + json.dumps(self.graph.fragment(ids), ensure_ascii=False))

    def paste(self, at: QPointF | None = None):
        """Paste the node fragment from the clipboard; placed at the cursor (offset to the lower right when there is none). Returns the list of new node ids."""
        text = QApplication.clipboard().text()
        if not text.startswith(CLIP_MARK):
            return []
        return self.insert_fragment(json.loads(text[len(CLIP_MARK):]), at)

    def insert_fragment(self, frag: dict, at: QPointF | None = None) -> list[str]:
        """Insert a node fragment (shared by paste and custom modules): the top-left corner of the fragment is aligned to at; when at is None it goes 40 pixels to the lower right of the original position."""
        if not frag.get("nodes"):
            return []
        xs = [n.get("pos", (0, 0))[0] for n in frag["nodes"]]
        ys = [n.get("pos", (0, 0))[1] for n in frag["nodes"]]
        dx, dy = (at.x() - min(xs), at.y() - min(ys)) if at is not None else (40.0, 50.0)
        ids = self.graph.insert_fragment(frag, dx, dy)
        self.rebuild()
        self._scene.clearSelection()
        for nid in ids:
            self._items[nid].setSelected(True)
        self.graph_edited.emit()
        return ids

    def contextMenuEvent(self, e):
        """Context menu: different options depending on whether the cursor is over a node, an edge or empty space (same habit as ordinary Windows programs)."""
        pos = self.mapToScene(e.pos())
        item = self.itemAt(e.pos())
        while item is not None and not isinstance(item, (NodeItem, EdgeItem)):
            item = item.parentItem()
        menu = QMenu(self)

        def add(text, slot, shortcut=""):
            a = menu.addAction(f"{text}\t{shortcut}" if shortcut else text)
            a.triggered.connect(lambda _c=False: slot())

        if isinstance(item, NodeItem):
            if not item.isSelected():
                self._scene.clearSelection()
                item.setSelected(True)
            add(T("停用／啟用"), self.toggle_bypass_selected, "B")
            add(T("複製"), self.duplicate_selected, "Ctrl+D")
            add(T("複製到剪貼簿"), self.copy_selected, "Ctrl+C")
            menu.addSeparator()
            add(T("存成自訂模塊…"), self.save_module_requested.emit)
            menu.addSeparator()
            add(T("刪除"), self.delete_selected, "Delete")
        elif isinstance(item, EdgeItem):
            if not item.isSelected():
                self._scene.clearSelection()
                item.setSelected(True)
            add(T("刪除連線"), self.delete_selected, "Delete")
        else:
            add(T("新增節點…"), lambda: self.quick_add_requested.emit(pos, False), T("雙擊空白處"))
            add(T("貼上"), lambda: self.paste(pos), "Ctrl+V")
            add(T("全部選取"), self.select_all, "Ctrl+A")
            menu.addSeparator()
            add(T("整理流程（自動排版）"), self.auto_arrange, "Ctrl+L")
            add(T("縮放到全部可見"), self.fit_all, "F")
        menu.exec(e.globalPos())

    def mouseDoubleClickEvent(self, e):
        """Double-click on empty space: open quick add (the node is placed where you double-clicked)."""
        if e.button() == Qt.MouseButton.LeftButton and self.itemAt(e.pos()) is None:
            self.quick_add_requested.emit(self.mapToScene(e.pos()), False)
            return
        super().mouseDoubleClickEvent(e)

    def toggle_bypass_selected(self):
        """Disable / enable the selected nodes (disabled = skipped, the image is passed to downstream nodes unchanged), to compare "with and without this step"."""
        nodes = [i.node for i in self._scene.selectedItems() if isinstance(i, NodeItem)]
        for n in nodes:
            n.bypass = not n.bypass
        if nodes:
            sel = [n.id for n in nodes]
            self.rebuild()
            for nid in sel:
                self._items[nid].setSelected(True)
            self.graph_edited.emit()

    def duplicate_selected(self):
        """Duplicate the selected nodes (with parameters), placed to the lower right of the originals; only nodes are copied, not connections."""
        new_ids = []
        for it in [i for i in self._scene.selectedItems() if isinstance(i, NodeItem)]:
            n = it.node
            new = self.graph.add_node(n.TYPE, params=dict(n.params), pos=(n.pos[0] + 40, n.pos[1] + 50))
            new.bypass = n.bypass
            new_ids.append(new.id)
        if new_ids:
            self.rebuild()
            self._scene.clearSelection()
            for nid in new_ids:
                self._items[nid].setSelected(True)
            self.graph_edited.emit()

    def drawForeground(self, painter, rect):
        """Show a one-line hint when the canvas is empty, so people are not left staring at a blank page without knowing how to start."""
        if self._items:
            return
        painter.setPen(QColor(theme.MUTED))
        painter.setFont(QFont("Microsoft JhengHei", 11))
        painter.drawText(self.mapToScene(self.viewport().rect()).boundingRect(), Qt.AlignmentFlag.AlignCenter,
                         T("從左側模塊庫按兩下節點，或用上方「範例」選單載入一個流程"))

    def rebuild(self):
        """Rebuild all graphics items from the Graph (the node count is small, so rebuilding is simpler and more reliable than syncing item by item)."""
        self._scene.blockSignals(True)
        selected = {n.node.id for n in self._scene.selectedItems() if isinstance(n, NodeItem)}
        self._scene.clear()
        self._items = {}
        for node in self.graph.nodes.values():
            it = NodeItem(node)
            self._scene.addItem(it)
            self._items[node.id] = it
            it.setSelected(node.id in selected)
        edge_items = []
        for s, sp, d, dp in self.graph.edges:
            e = EdgeItem(self._items[s], sp, self._items[d], dp)
            self._scene.addItem(e)
            edge_items.append(e)
        for e in edge_items:
            e.refresh()                       # Wait until every node and edge is in the scene before checking whether any edge passes through another node
        self._scene.blockSignals(False)
        self._update_scene_rect()

    def _update_scene_rect(self):
        """Scene rect = all nodes with 3000 pixels of margin on each side, plus the currently visible area.
        Without the margin, middle-button panning gets stuck at the edge of the nodes (the scroll range would end at the node bounding box); including the visible area avoids the view jumping when the range shrinks.
        """
        vis = self.mapToScene(self.viewport().rect()).boundingRect()
        self._scene.setSceneRect(self._scene.itemsBoundingRect().adjusted(-3000, -3000, 3000, 3000).united(vis))

    def fit_all(self):
        """Zoom to just fit all nodes (after loading a project and on F). With very few nodes it does not zoom in, so the boxes do not become absurdly large."""
        rect = self._scene.itemsBoundingRect()
        if rect.isEmpty():
            return
        self.resetTransform()
        self.fitInView(rect.adjusted(-30, -30, 30, 30), Qt.AspectRatioMode.KeepAspectRatio)
        if self.transform().m11() > 1.0:
            self.resetTransform()

    def mark_errors(self, errors: dict):
        for nid, it in self._items.items():
            it.set_error(bool(errors.get(nid)))

    def set_timings(self, ms: dict):
        total = sum(ms.values())
        for nid, it in self._items.items():
            v = ms.get(nid)
            it.set_ms(v, slow=v is not None and total >= 30 and v >= 0.5 * total)

    def add_node_at(self, type_: str, pos: QPointF, after=None):
        """Add a node. When after is not None (double-click in the toolbox with a node selected on the canvas) the output of after is connected to the new node automatically,
        and the new node is selected, so the user can keep double-clicking to chain nodes to the right.
        """
        node = self.graph.add_node(type_, pos=(pos.x(), pos.y()))
        if after is not None:
            self._auto_connect(after, node)
        self.rebuild()
        self.select_node(node.id)             # A new node is always selected: its parameters are visible and a double-click can continue the chain right away
        self.graph_edited.emit()
        return node

    def _auto_connect(self, src, dst):
        """Find the first type-compatible pair (src output port, dst input port) and connect it; connect nothing if none is found (the user can drag by hand)."""
        for dport, (_, dt) in enumerate(dst.INPUTS):
            for sport, (_, st) in enumerate(src.OUTPUTS):
                if compatible(st, dt) and self.graph.connect(src.id, dst.id, dport, sport):
                    return

    def free_pos_right_of(self, node) -> QPointF:
        """Place it one slot to the right of node; if a node is already there, move down so they do not overlap."""
        x, y = node.pos[0] + NODE_W + 40, node.pos[1]
        while any(abs(n.pos[0] - x) < NODE_W and abs(n.pos[1] - y) < 90 for n in self.graph.nodes.values()):
            y += 110
        return QPointF(x, y)

    def next_free_pos(self) -> QPointF:
        """Used when a node is added by double-clicking in the toolbox: placed near the top-left of the current view, staggered one by one so they do not overlap."""
        base = self.mapToScene(30, 30)
        k = len(self.graph.nodes) % 6
        return QPointF(base.x() + 30 * k, base.y() + 30 * k)

    # ---------- Toolbox drag and drop ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasFormat(MIME_NODE):
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e):
        if e.mimeData().hasFormat(MIME_NODE):
            t = bytes(e.mimeData().data(MIME_NODE)).decode("utf-8")
            if t.startswith("fragment:"):
                self.fragment_drop_requested.emit(t[len("fragment:"):], self.mapToScene(e.position().toPoint()))
            elif t in NODE_TYPES:
                self.add_node_at(t, self.mapToScene(e.position().toPoint()))
            e.acceptProposedAction()

    # ---------- Dragging connections ----------
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.MiddleButton:          # Middle-button drag = pan the canvas
            self._panning = e.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        item = self.itemAt(e.pos())
        if isinstance(item, PortItem) and item.is_output and e.button() == Qt.MouseButton.LeftButton:
            self._drag_src = item
            self._temp = QGraphicsPathItem()
            self._temp.setPen(QPen(QColor(TYPE_COLOR.get(item.port_type, theme.PINK)), 3, Qt.PenStyle.DashLine))
            self._scene.addItem(self._temp)
            return
        self._press_pos = {nid: tuple(n.pos) for nid, n in self.graph.nodes.items()}
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._panning is not None:
            d = e.position() - self._panning
            self._panning = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(d.y()))
            return
        if self._temp is not None and self._drag_src is not None:
            self._temp.setPath(_bezier(self._drag_src.center(), self.mapToScene(e.pos())))
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._panning is not None and e.button() == Qt.MouseButton.MiddleButton:
            self._panning = None
            self.unsetCursor()
            return
        if self._temp is not None and self._drag_src is not None:
            self._scene.removeItem(self._temp)      # Remove the temporary dashed line before looking for the target: its tip sits under the cursor and would cover the port
            target = self.itemAt(e.pos())
            src_port, self._temp, self._drag_src = self._drag_src, None, None
            if isinstance(target, PortItem) and not target.is_output:
                if self.graph.connect(src_port.node_item.node.id, target.node_item.node.id, target.index, src_port.index):
                    self.rebuild()
                    self.graph_edited.emit()
            return
        super().mouseReleaseEvent(e)
        if any(nid in self.graph.nodes and tuple(self.graph.nodes[nid].pos) != p for nid, p in self._press_pos.items()):
            self._press_pos = {}
            self._update_scene_rect()
            self.nodes_moved.emit()

    # ---------- Delete and zoom ----------
    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
        elif e.key() == Qt.Key.Key_F:
            self.fit_all()
        elif e.key() == Qt.Key.Key_D and e.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.duplicate_selected()
        elif e.key() == Qt.Key.Key_B and e.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.toggle_bypass_selected()
        elif e.key() == Qt.Key.Key_L and e.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.auto_arrange()
        elif e.key() == Qt.Key.Key_A and e.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.select_all()
        elif e.key() == Qt.Key.Key_C and e.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.copy_selected()
        elif e.key() == Qt.Key.Key_V and e.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.paste()
        elif e.key() == Qt.Key.Key_Space and e.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.quick_add_requested.emit(self.mapToScene(self.viewport().rect().center()), True)
        else:
            super().keyPressEvent(e)

    def delete_selected(self):
        sel = self._scene.selectedItems()
        for it in sel:
            if isinstance(it, EdgeItem):
                self.graph.disconnect(it.src.node.id, it.sport, it.dst.node.id, it.dport)
        for it in sel:
            if isinstance(it, NodeItem):
                self.graph.remove_node(it.node.id)
        if sel:
            self.rebuild()
            self.graph_edited.emit()
            self.node_selected.emit(None)

    def wheelEvent(self, e):
        """Ctrl+wheel = zoom around the cursor (limited to 10%..400%); wheel = scroll vertically; Shift+wheel = scroll horizontally."""
        dy = e.angleDelta().y()
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            f = 1.15 if dy > 0 else 1 / 1.15
            cur = self.transform().m11()
            f = max(0.1 / cur, min(4.0 / cur, f))
            self.scale(f, f)
        elif e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - dy)
        else:
            bar = self.verticalScrollBar()
            bar.setValue(bar.value() - dy)
        e.accept()

    def _on_selection(self):
        nodes = [i for i in self._scene.selectedItems() if isinstance(i, NodeItem)]
        self.node_selected.emit(nodes[0].node if nodes else None)
