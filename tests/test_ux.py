"""Tests about usage habits: canvas operations (middle-button pan, Ctrl+wheel, rubber-band select, right-click, copy / paste), quick add, English search, file selection,
shortcuts, Extension Center. UI tests use offscreen mode; actions that would open a dialog are avoided with flags or overrides.
Run: python -m unittest tests.test_ux -v
"""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TMP = tempfile.mkdtemp(prefix="seelab_ux_")
try:
    from tests import _env
except ImportError:                                       # run as `python -m unittest discover -s tests`
    import _env
_env.isolate_home(os.path.join(TMP, "home"))
from seelab import bootstrap                                      # noqa: E402
from seelab.core import Graph, NODE_TYPES, appdata                # noqa: E402
from seelab.core import node as node_mod                          # noqa: E402
from seelab.core.catalog import search                            # noqa: E402
from seelab.core.names_en import NAMES_EN                         # noqa: E402

bootstrap.init()


class EnglishSearchTest(unittest.TestCase):
    def test_every_node_has_ascii_english_name(self):
        for t, c in NODE_TYPES.items():
            with self.subTest(node=t):
                self.assertTrue(c.TITLE_EN, f"{t} 沒有英文名稱，請補到 core/names_en.py")
                self.assertTrue(c.TITLE_EN.isascii(), c.TITLE_EN)
        self.assertEqual(set(NAMES_EN) - set(NODE_TYPES), set(), "names_en 有不存在的節點")

    def test_natural_english_queries_find_the_right_node(self):
        cases = {"edge": "canny", "blur": "blur", "face mesh": "mp_facemesh", "barcode": "zxing", "optical flow": "opticalflow",
                 "background subtraction": "bgsub", "histogram equalization": "equalize", "template matching": "template",
                 "white balance": "whitebalance", "depth": "hf_depth", "ocr": "ocr", "threshold": "threshold",
                 "hough circle": "houghcircles", "morphology": "morph", "contour": "contours", "tracker": "tracker",
                 "pose": "mp_pose", "resize": "resize", "crop": "crop", "yolo": "yolo", "color": "hsv"}
        for q, t in cases.items():
            with self.subTest(q=q):
                self.assertIn(t, [c.TYPE for c in search(q)], f"搜 {q!r} 找不到 {t}")

    def test_english_category_and_port_type_words_work(self):
        self.assertIn("canny", [c.TYPE for c in search("edge")])
        self.assertIn("contours", [c.TYPE for c in search("boxes contours")])

    def test_name_mode_titles(self):
        c = NODE_TYPES["canny"]
        old = node_mod.NAME_MODE
        try:
            node_mod.NAME_MODE = "zh"
            self.assertEqual(node_mod.title_of(c), c.TITLE)
            node_mod.NAME_MODE = "en"
            self.assertEqual(node_mod.title_of(c), "Canny edge detector")
            node_mod.NAME_MODE = "both"
            self.assertIn("Canny edge detector", node_mod.title_of(c))
            self.assertIn(c.TITLE, node_mod.title_of(c))
        finally:
            node_mod.NAME_MODE = old


class UiBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        from seelab.ui.theme import GLOBAL_STYLE
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyleSheet(GLOBAL_STYLE)

    def setUp(self):
        from seelab.ui.main_window import MainWindow
        g = Graph()
        g.add_node("file", "src", {"path": self.png()}, (0, 0))
        g.add_node("blur", "b", pos=(300, 0))
        g.add_node("canny", "c", pos=(600, 0))
        g.connect("src", "b"); g.connect("b", "c")
        self.win = MainWindow(g)
        self.win.ask_to_save = False
        self.win.autosave_dir = os.path.join(TMP, "auto")
        self.win.resize(1300, 800)
        self.win.show()
        self.cv = self.win.canvas

    def tearDown(self):
        self.win.close()

    @staticmethod
    def png(name="u.png", v=80):
        p = os.path.join(TMP, name)
        cv2.imencode(".png", np.full((60, 80, 3), v, np.uint8))[1].tofile(p)
        return p


class CanvasInteractionTest(UiBase):
    def test_middle_button_drag_pans_canvas(self):
        from PyQt6.QtCore import QEvent, QPointF, Qt
        from PyQt6.QtGui import QMouseEvent
        cv = self.cv
        cv.resetTransform()
        cv.centerOn(0, 0)
        before = (cv.horizontalScrollBar().value(), cv.verticalScrollBar().value())

        def ev(kind, x, y, btn, btns):
            return QMouseEvent(kind, QPointF(x, y), cv.mapToGlobal(QPointF(x, y)), btn, btns, Qt.KeyboardModifier.NoModifier)
        M = Qt.MouseButton.MiddleButton
        cv.mousePressEvent(ev(QEvent.Type.MouseButtonPress, 200, 200, M, M))
        cv.mouseMoveEvent(ev(QEvent.Type.MouseMove, 150, 170, Qt.MouseButton.NoButton, M))
        cv.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, 150, 170, M, Qt.MouseButton.NoButton))
        after = (cv.horizontalScrollBar().value(), cv.verticalScrollBar().value())
        self.assertEqual(after[0] - before[0], 50)             # Drag to the upper left -> the scroll value increases (the content follows the hand)
        self.assertEqual(after[1] - before[1], 30)
        self.assertIsNone(cv._panning)

    def test_ctrl_wheel_zooms_with_limits_and_plain_wheel_scrolls(self):
        from PyQt6.QtCore import QPoint, QPointF, Qt
        from PyQt6.QtGui import QWheelEvent
        cv = self.cv
        cv.resetTransform()

        def wheel(dy, mod):
            return QWheelEvent(QPointF(100, 100), QPointF(cv.mapToGlobal(QPoint(100, 100))), QPoint(0, 0), QPoint(0, dy),
                               Qt.MouseButton.NoButton, mod, Qt.ScrollPhase.NoScrollPhase, False)
        cv.wheelEvent(wheel(120, Qt.KeyboardModifier.ControlModifier))
        self.assertGreater(cv.transform().m11(), 1.0)
        for _ in range(60):
            cv.wheelEvent(wheel(-120, Qt.KeyboardModifier.ControlModifier))
        self.assertGreaterEqual(cv.transform().m11(), 0.0999)  # Zooming out has a lower limit
        for _ in range(120):
            cv.wheelEvent(wheel(120, Qt.KeyboardModifier.ControlModifier))
        self.assertLessEqual(cv.transform().m11(), 4.001)      # Zooming in has an upper limit
        cv.resetTransform()
        v0 = cv.verticalScrollBar().value()
        cv.wheelEvent(wheel(-120, Qt.KeyboardModifier.NoModifier))
        self.assertNotEqual(cv.verticalScrollBar().value(), v0)   # Without Ctrl = vertical scroll, no zoom
        self.assertAlmostEqual(cv.transform().m11(), 1.0)

    def test_rubber_band_and_select_all(self):
        from PyQt6.QtWidgets import QGraphicsView
        self.assertEqual(self.cv.dragMode(), QGraphicsView.DragMode.RubberBandDrag)
        self.cv.select_all()
        self.assertEqual(sorted(self.cv.selected_ids()), ["b", "c", "src"])

    def test_copy_paste_between_instances_keeps_edges_and_params(self):
        self.win.graph.nodes["b"].set_param("ksize", 9)
        self.cv.select_all()
        self.cv.copy_selected()
        n0 = len(self.win.graph.nodes)
        ids = self.cv.paste()
        self.assertEqual(len(ids), 3)
        self.assertEqual(len(self.win.graph.nodes), n0 + 3)
        self.assertEqual(len(self.win.graph.edges), 4)          # The original 2 edges + the 2 pasted ones
        new_blur = next(i for i in ids if self.win.graph.nodes[i].TYPE == "blur")
        self.assertEqual(self.win.graph.nodes[new_blur].params["ksize"], 9)
        self.assertNotIn("src", ids)

    def test_paste_ignores_foreign_clipboard_text(self):
        from PyQt6.QtWidgets import QApplication
        QApplication.clipboard().setText("隨便一段文字")
        self.assertEqual(self.cv.paste(), [])

    def test_context_menu_actions_exist_for_node_edge_and_blank(self):
        from PyQt6.QtCore import QPoint
        from PyQt6.QtGui import QContextMenuEvent
        from PyQt6.QtWidgets import QMenu
        seen = []
        orig = QMenu.exec
        QMenu.exec = lambda self_, *a, **k: seen.append([a.text() for a in self_.actions() if a.text()]) or None
        try:
            node_pos = self.cv.mapFromScene(self.cv._items["b"].sceneBoundingRect().center())
            blank = QPoint(5, 5)
            for pos in (node_pos, blank):
                self.cv.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, self.cv.mapToGlobal(pos)))
        finally:
            QMenu.exec = orig
        node_menu, blank_menu = seen
        self.assertTrue(any("刪除" in t for t in node_menu) and any("存成自訂模組" in t for t in node_menu))
        self.assertTrue(any("新增節點" in t for t in blank_menu) and any("貼上" in t for t in blank_menu))


class QuickAddTest(UiBase):
    def test_popup_search_english_and_chinese_and_keyboard_pick(self):
        from PyQt6.QtCore import Qt
        from PyQt6.QtTest import QTest
        from seelab.ui.quickadd import QuickAddPopup
        p = QuickAddPopup(self.win, {"x.seelabfrag.json": "我的片段"})
        p.refill("edge")
        types = [p.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(p.list.count())]
        self.assertIn("canny", types)
        p.refill("邊緣")
        self.assertIn("canny", [p.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(p.list.count())])
        p.refill("我的")
        self.assertEqual(p.list.item(0).data(Qt.ItemDataRole.UserRole), "fragment:x.seelabfrag.json")
        p.refill("canny")
        p.show()
        p.edit.setText("canny")
        QTest.keyClick(p.edit, Qt.Key.Key_Down)
        QTest.keyClick(p.edit, Qt.Key.Key_Return)
        self.assertEqual(p.chosen, p.list.currentItem().data(Qt.ItemDataRole.UserRole))

    def test_quick_add_places_node_at_click_position_and_ctrl_space_autoconnects(self):
        from PyQt6.QtCore import QPointF
        self.win._pick_node = lambda _pos: "invert"
        self.win._quick_add(QPointF(1234, 567), False)
        n = next(n for n in self.win.graph.nodes.values() if n.TYPE == "invert")
        self.assertEqual(n.pos, (1234.0, 567.0))
        self.assertFalse([e for e in self.win.graph.edges if e[2] == n.id])        # Double-click add does not connect automatically
        self.cv.select_node("c")
        self.win._pick_node = lambda _pos: "invert"
        self.win._quick_add(QPointF(0, 0), True)                                    # Ctrl+Space: connect after the selected node
        n2 = [n for n in self.win.graph.nodes.values() if n.TYPE == "invert"][-1]
        self.assertTrue([e for e in self.win.graph.edges if e[2] == n2.id])

    def test_double_click_blank_requests_quick_add(self):
        from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
        from PyQt6.QtGui import QMouseEvent
        got = []
        self.win._pick_node = lambda _pos: None                            # The main window opens a popup when it gets the signal; in the test it acts as if the user pressed cancel
        self.cv.quick_add_requested.connect(lambda p, sel: got.append(sel))
        pos = QPoint(5, 5)
        self.cv.mouseDoubleClickEvent(QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(pos), QPointF(self.cv.mapToGlobal(pos)),
                                                  Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        self.assertEqual(got, [False])


class FilePickTest(UiBase):
    def test_path_control_is_readonly_name_plus_button_and_picks_via_dialog(self):
        from PyQt6.QtWidgets import QFileDialog, QLineEdit
        self.cv.select_node("src")
        self.app.processEvents()
        btn = self.win.panel.browse_buttons["path"]
        self.assertIn("選擇檔案", btn.text())
        edits = [w for w in self.win.panel.findChildren(QLineEdit) if w.isReadOnly()]
        self.assertTrue(edits and edits[0].text() == "u.png")                      # Only the file name is shown, not a long path
        self.assertEqual(edits[0].toolTip(), self.win.graph.nodes["src"].params["path"])
        new = self.png("picked.png", 200)
        orig = QFileDialog.getOpenFileName
        QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (new, ""))
        try:
            btn.click()
        finally:
            QFileDialog.getOpenFileName = orig
        self.assertEqual(os.path.normpath(self.win.graph.nodes["src"].params["path"]), os.path.normpath(new))
        self.win.runner.wait()
        self.app.processEvents()
        self.assertEqual(appdata.get("last_dir"), os.path.dirname(os.path.normpath(new)))

    def test_folder_param_uses_directory_dialog_and_model_dialog_filters(self):
        from PyQt6.QtWidgets import QFileDialog
        from seelab.ui.property_panel import file_filter
        g = Graph(); g.add_node("folder", "f"); g.add_node("yolo", "y")
        self.win.set_graph(g)
        self.cv.select_node("f")
        self.app.processEvents()
        self.assertIn("選擇資料夾", self.win.panel.browse_buttons["path"].text())
        orig = QFileDialog.getExistingDirectory
        QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: TMP)
        try:
            self.win.panel.browse_buttons["path"].click()
        finally:
            QFileDialog.getExistingDirectory = orig
        self.assertEqual(os.path.normpath(self.win.graph.nodes["f"].params["path"]), os.path.normpath(TMP))
        self.assertIn("*.onnx", file_filter(g.nodes["y"], next(p for p in g.nodes["y"].PARAMS if p.key == "model")))
        self.assertIn("*.mp4", file_filter(NODE_TYPES["file"]("x"), NODE_TYPES["file"].PARAMS[0]))

    def test_adding_file_source_prompts_picker_when_enabled(self):
        from PyQt6.QtWidgets import QFileDialog
        opened = []
        orig = QFileDialog.getOpenFileName
        QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (opened.append(a[1]), ("", ""))[1])   # The user pressed cancel
        try:
            self.win.prompt_for_files = True
            self.win.set_graph(Graph())
            self.win.toolbox.add_requested.emit("file")
            t = __import__("time").time()
            while not opened and __import__("time").time() - t < 2:
                self.app.processEvents()
        finally:
            QFileDialog.getOpenFileName = orig
        self.assertEqual(len(opened), 1)                                   # Adding a file source -> the file dialog opens automatically
        self.assertEqual(self.win.graph.nodes[self.win.selected.id].params["path"], "")      # Cancel = stay empty, no error

    def test_blank_source_template_selects_source_for_picker(self):
        from seelab.core.templates import TEMPLATES
        idx = next(i for i, t in enumerate(TEMPLATES) if "選自己的影片" in t[0])
        self.win.prompt_for_files = False
        self.win.load_template(idx)
        self.assertEqual(self.win.graph.nodes["src"].params["path"], "")


class ShortcutTest(UiBase):
    def test_run_and_stop_have_separate_shortcuts_and_button_labels(self):
        from PyQt6.QtGui import QAction
        acts = {a.text(): a.shortcut().toString() for a in self.win.findChildren(QAction) if a.shortcut().toString()}
        self.assertEqual(acts["執行流程"], "F5")
        self.assertEqual(acts["停止"], "Shift+F5")
        self.assertEqual(acts["單步除錯"], "F10")
        self.assertIn("F5", self.win.btn_run.text())
        self.assertIn("Shift+F5", self.win.btn_stop.text())

    def test_run_then_stop_via_actions(self):
        import time
        acts = {a.text(): a for a in self.win.findChildren(__import__("PyQt6.QtGui", fromlist=["QAction"]).QAction)}
        acts["執行流程"].trigger()
        t = time.time()
        while time.time() - t < 0.4:
            self.app.processEvents(); time.sleep(0.01)
        self.assertTrue(self.win.runner.isRunning())
        acts["停止"].trigger()
        self.app.processEvents()
        self.assertFalse(self.win.runner.isRunning())

    def test_name_mode_menu_switches_toolbox_canvas_and_persists(self):
        self.win.set_name_mode("en")
        self.assertEqual(appdata.get("name_mode"), "en")
        top = self.win.toolbox.tree.topLevelItem(0).child(0).text(0)
        self.assertTrue(top.isascii(), top)
        titles = [i.toolTip() or i.toPlainText() for i in self.cv._items["b"].childItems() if hasattr(i, "toPlainText")]      # a title that does not fit ends in "..." and keeps its full name as the tooltip
        self.assertIn("Blur / smoothing", titles)                          # The node titles on the canvas change too
        self.win.set_name_mode("zh")
        self.assertFalse(self.win.toolbox.tree.topLevelItem(0).child(0).text(0).isascii())


class PanelLayoutTest(UiBase):
    def test_category_row_toggles_on_a_click_anywhere_not_only_the_arrow(self):
        from PyQt6.QtCore import QPoint, Qt
        from PyQt6.QtTest import QTest
        tree = self.win.toolbox.tree
        top = tree.topLevelItem(0)
        self.assertFalse(top.isExpanded())
        pt = QPoint(tree.visualItemRect(top).center().x() + 40, tree.visualItemRect(top).center().y())   # on the text, far from the arrow
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=pt)
        self.assertTrue(top.isExpanded())
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=pt)
        self.assertFalse(top.isExpanded())
        arrow = QPoint(5, tree.visualItemRect(top).center().y())                                          # the arrow itself must not toggle twice
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=arrow)
        self.assertTrue(top.isExpanded())

    def test_s_key_opens_quick_add_like_solidworks(self):
        from PyQt6.QtCore import Qt
        from PyQt6.QtTest import QTest
        asked = []
        self.win._pick_node = lambda pos: asked.append(pos) or None
        QTest.keyClick(self.cv, Qt.Key.Key_S)
        self.assertEqual(len(asked), 1)

    def test_every_area_is_a_dock_that_can_float_and_the_layout_survives_a_restart(self):
        from seelab.ui.main_window import MainWindow
        self.assertEqual(set(self.win.docks), {"toolbox", "preview", "canvas", "params", "trend"})
        g = self.win.graph
        self.win.docks["canvas"].setFloating(True)
        self.win.docks["trend"].close()
        self.win.close()                                                    # saves the arrangement
        self.win = MainWindow(g)
        self.win.ask_to_save = False
        self.win.show()
        self.assertFalse(self.win.docks["canvas"].isFloating())            # floating panels come back docked (Qt restores them with a broken size)
        self.win.reset_layout()
        self.assertFalse(any(d.isFloating() for d in self.win.docks.values()))
        self.assertTrue(all(d.isVisible() for d in self.win.docks.values()))
        appdata.set("dock_layout", "")                                       # do not leak a floating layout into the other tests


class MissingPackCoverTest(UiBase):
    def test_node_without_its_pack_is_greyed_out_and_says_why(self):
        from PyQt6.QtCore import Qt
        g = self.win.graph
        g.add_node("zxing", "z", pos=(900, 0))                       # needs zxingcpp, which is not installed in the test environment
        self.win.canvas.rebuild()
        items = self.win.canvas._items
        self.assertIsNone(items["b"].missing_cover)                  # a plain node has no cover
        cover = items["z"].missing_cover
        self.assertIsNotNone(cover)
        self.assertEqual(cover.acceptedMouseButtons(), Qt.MouseButton.NoButton)   # clicks still reach the node
        texts = [c.toPlainText() for c in cover.childItems() if hasattr(c, "toPlainText")]
        self.assertIn("未安裝", texts[0])
        self.assertIn("擴充中心", texts[0])


class PanelWindowTest(UiBase):
    def test_closing_every_panel_shows_a_way_back(self):
        w = self.win
        self.assertFalse(w.empty_hint.isVisible())
        for d in w.docks.values():
            d.close()
        self.app.processEvents()
        self.assertTrue(w.empty_hint.isVisible())                         # not a blank screen
        w.reset_layout()
        self.app.processEvents()
        self.assertFalse(w.empty_hint.isVisible())
        self.assertTrue(all(d.isVisible() for d in w.docks.values()))

    def test_floating_panels_never_keep_the_program_running(self):
        """A floating panel counted as an open window, so the program did not end when the main window was closed and the panels stayed on screen."""
        from PyQt6.QtCore import Qt
        d = self.win.docks["canvas"]
        d.setFloating(True)
        self.app.processEvents()
        self.assertFalse(d.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose))
        self.assertTrue(all(not x.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose) for x in self.win.docks.values()))
        self.assertIsNone(self.win._dock_state() if self.win._group_windows() else None)       # no group window here: the state is saved normally
        self.assertTrue(self.win._dock_state())

    def test_floating_panel_is_a_normal_window_that_windows_can_maximize(self):
        from PyQt6.QtCore import Qt
        d = self.win.docks["canvas"]
        d.setFloating(True)
        self.app.processEvents()
        self.app.processEvents()
        flags = d.windowFlags()
        self.assertTrue(flags & Qt.WindowType.WindowMaximizeButtonHint)     # without it Windows does not maximize the window at the top edge
        self.assertEqual(flags & Qt.WindowType.WindowType_Mask, Qt.WindowType.Window)       # a normal window, not a tool window
        self.assertTrue(d.isFloating() and d.isVisible())
        d.setFloating(False)                                                # docking it again still works
        self.assertFalse(d.isFloating())


class QuickActionTest(UiBase):
    def setUp(self):
        super().setUp()
        for nid, pos in (("x", (0, 300)), ("y", (400, 380)), ("z", (800, 340)), ("w", (1200, 420))):
            self.win.graph.add_node("blur", nid, pos=pos)
        self.cv.rebuild()

    def pick(self, *ids):
        self.cv._scene.clearSelection()
        for nid in ids:
            self.cv._items[nid].setSelected(True)
        self.app.processEvents()

    def edges(self):
        return {(e[0], e[2]) for e in self.win.graph.edges}

    def test_bar_shows_for_two_or_more_nodes_only(self):
        bar = self.win.selection_bar
        self.pick("x")
        self.assertFalse(bar.isVisible())
        self.pick("x", "y")
        self.assertTrue(bar.isVisible())
        self.assertEqual(bar.count.text(), "2")
        self.pick("x", "y")
        from seelab.core.i18n import T
        enabled = {b.kind: b.isEnabled() for b, _n in bar.buttons}
        self.assertTrue(enabled["delete"])
        self.assertFalse(enabled["dist_h"])                          # needs three nodes
        tips = {b.kind: b.toolTip() for b, _n in bar.buttons}
        self.assertIn(T("刪除"), tips["delete"])                      # the name, key and explanation live in the tooltip, the button shows only the icon
        self.assertIn("Del", tips["delete"])

    def test_every_bar_button_has_an_icon_and_a_tooltip(self):
        from seelab.ui.selection_bar import ICONS
        bar = self.win.selection_bar
        self.pick("x", "y")
        kinds = [b.kind for b, _n in bar.buttons]
        self.assertEqual(len(kinds), len(set(kinds)))                # one icon per action
        for b, _n in bar.buttons:
            self.assertIn(b.kind, ICONS)
            self.assertTrue(b.toolTip())
            self.assertEqual(b.text(), "")                           # icon only, so nothing can be clipped

    def test_bar_snaps_to_the_edge_nearest_the_cursor_and_remembers_it(self):
        from PyQt6.QtCore import QPoint
        from seelab.core import appdata
        bar = self.win.selection_bar
        self.pick("x", "y")
        W, H = self.cv.width(), self.cv.height()
        for edge, pt in (("bottom", QPoint(W // 2, H - 3)), ("right", QPoint(W - 3, H // 2)), ("top", QPoint(W // 2, 3)), ("left", QPoint(3, H // 2))):
            bar.begin_drag()
            bar.snap(pt)
            self.assertEqual(bar.edge, edge)
            self.assertEqual(appdata.get("selbar_place")["edge"], edge)
            vertical = edge in ("left", "right")
            self.assertEqual(bar.height() > bar.width(), vertical)                      # a column at the side edges, a row at the top and bottom
            inside = self.cv.rect().adjusted(0, 0, 1, 1)
            self.assertTrue(inside.contains(bar.geometry()), (edge, bar.geometry(), self.cv.rect()))

    def test_daisy_chain_follows_the_order_of_selection(self):
        self.pick("z", "x", "y")                                  # clicked in this order, not left to right
        self.cv.chain_selected()
        self.assertEqual(self.edges() & {("z", "x"), ("x", "y"), ("x", "z"), ("y", "z"), ("y", "x"), ("z", "y")}, {("z", "x"), ("x", "y")})

    def test_star_feeds_every_other_node_from_the_first_selected(self):
        self.pick("y", "x", "z", "w")
        self.cv.star_selected()
        self.assertTrue({("y", "x"), ("y", "z"), ("y", "w")} <= self.edges())

    def test_unlink_removes_only_wires_between_selected_nodes(self):
        self.win.graph.connect("x", "y"); self.win.graph.connect("y", "z"); self.cv.rebuild()
        self.pick("x", "y")
        self.cv.unlink_selected()
        self.assertNotIn(("x", "y"), self.edges())
        self.assertIn(("y", "z"), self.edges())                   # z was not selected

    def test_align_and_distribute(self):
        g = self.win.graph
        self.pick("x", "y", "z")
        self.cv.align_selected("top")
        self.assertEqual({g.nodes[i].pos[1] for i in "xyz"}, {300})
        self.pick("x", "y", "z")
        self.cv.align_selected("left")
        self.assertEqual({g.nodes[i].pos[0] for i in "xyz"}, {0})
        g.nodes["x"].pos, g.nodes["y"].pos, g.nodes["z"].pos = (0, 0), (100, 0), (1000, 0)
        self.cv.rebuild()
        self.pick("x", "y", "z")
        self.cv.distribute_selected("h")
        self.assertEqual([g.nodes[i].pos[0] for i in "xyz"], [0, 500, 1000])

    def test_arrange_selected_versus_all(self):
        g = self.win.graph
        before = {i: tuple(n.pos) for i, n in g.nodes.items()}
        self.pick("x", "y")
        self.win.arrange(True)
        moved = {i for i, n in g.nodes.items() if tuple(n.pos) != before[i]}
        self.assertTrue(moved <= {"x", "y"})                       # nothing else moved
        self.win.arrange(False)                                    # the whole flow is laid out again without error

    def test_panels_button_counts_closed_panels_and_each_can_come_back_alone(self):
        w = self.win
        from seelab.core.i18n import T
        self.assertEqual(w.btn_panels.text(), T("面板"))
        w.docks["trend"].close(); w.docks["toolbox"].close()
        self.app.processEvents()
        self.assertIn("2", w.btn_panels.text())
        w.docks["trend"].toggleViewAction().trigger()             # bring back only one
        self.app.processEvents()
        self.assertTrue(w.docks["trend"].isVisible())
        self.assertTrue(w.docks["toolbox"].isHidden())
        self.assertIn("1", w.btn_panels.text())


class PluginCenterTest(UiBase):
    def test_tabs_and_tables_list_every_catalog_item_with_state(self):
        from seelab.plugins import catalog
        self.assertEqual(self.win.tabs.tabText(0), "流程編輯")
        self.assertIn("擴充中心", self.win.tabs.tabText(1))
        pc = self.win.center_plugins
        for it in catalog.ITEMS:
            inst, rem, r, kind = pc.buttons[it.id]
            state = pc.tables[kind].item(r, 4).text()
            self.assertTrue(state)
            ok = catalog.installed(it)
            clash = any(catalog.installed(catalog.BY_ID[o]) for o in it.exclusive)
            self.assertEqual(inst.isEnabled(), not ok and not clash)       # When the mutually exclusive build is installed, this one cannot be installed
            self.assertEqual(rem.isEnabled(), ok)

    def test_install_model_from_local_server_updates_state_and_emits_changed(self):
        import http.server
        import threading
        from seelab.plugins import catalog
        d = os.path.join(TMP, "srv"); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "m.bin"), "wb") as f:
            f.write(b"x" * 5000)
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=d, **k))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        item = catalog.Item("t-ux", "UX 測試模型", "model", "d", "約 5 KB", "https://example.com", files=(
            ((f"http://127.0.0.1:{httpd.server_address[1]}/m.bin",), "uxtest/m.bin"),))
        pc = self.win.center_plugins
        changed = []
        pc.changed.connect(lambda: changed.append(1))
        pc.start(item, "install")
        pc.worker.wait()
        self.app.processEvents()
        httpd.shutdown()
        self.assertTrue(catalog.installed(item))
        self.assertTrue(changed)
        self.assertIn("已安裝", pc.lbl_status.text())
        self.assertEqual(pc.bar.value(), 1000)
        from seelab.plugins import installer
        installer.uninstall_item(item)

    def test_failed_install_shows_reason_and_unlocks_buttons(self):
        from seelab.plugins import catalog
        item = catalog.Item("t-bad", "壞掉的項目", "model", "d", "x", "https://example.com",
                            files=((("http://127.0.0.1:9/nope.bin",), "uxtest/nope.bin"),))
        pc = self.win.center_plugins
        pc.start(item, "install")
        pc.worker.wait()
        self.app.processEvents()
        self.assertTrue(pc.lbl_status.text())
        self.assertNotIn("已安裝", pc.lbl_status.text())
        self.assertFalse(pc.worker.isRunning())

    def test_custom_module_tab_new_reload_and_fragment_list(self):
        from seelab.plugins import modules
        pc = self.win.center_plugins
        path = modules.new_module_file("測試模組", "UX Test Module")
        pc.reload_modules()
        self.assertIn("custom_ux_test_module", NODE_TYPES)
        texts = [pc.mod_list.item(i).text() for i in range(pc.mod_list.count())]
        self.assertTrue(any("測試模組" in t for t in texts))
        self.win.toolbox.refresh()
        cats = [self.win.toolbox.tree.topLevelItem(i).text(0) for i in range(self.win.toolbox.tree.topLevelItemCount())]
        self.assertTrue(any(c.startswith("自訂模組（") for c in cats), cats)      # The custom node appears in the "Custom modules" category of the toolbox
        os.remove(path)
        pc.reload_modules()
        self.assertNotIn("custom_ux_test_module", NODE_TYPES)

    def test_save_selection_as_module_then_insert_via_toolbox(self):
        self.win._ask_module_name = lambda: "模糊加邊緣"
        self.cv.select_node("b")
        self.cv._items["c"].setSelected(True)
        fname = self.win.save_selection_as_module()
        self.assertTrue(fname)
        n0, e0 = len(self.win.graph.nodes), len(self.win.graph.edges)
        self.win.toolbox.add_requested.emit("fragment:" + fname)
        self.assertEqual(len(self.win.graph.nodes), n0 + 2)
        self.assertEqual(len(self.win.graph.edges), e0 + 1)
        top_titles = [self.win.toolbox.tree.topLevelItem(i).text(0) for i in range(self.win.toolbox.tree.topLevelItemCount())]
        self.assertTrue(any("自訂模組" in t for t in top_titles))
        from seelab.plugins import modules
        modules.delete_fragment(fname)

    def test_missing_pack_hint_in_error_and_toolbox(self):
        """Node missing a package: the error message must point to the Extension Center; the toolbox shows a warning."""
        g = Graph()
        g.add_node("file", "s", {"path": self.png()})
        g.add_node("zxing", "z")
        g.connect("s", "z")
        import importlib.util
        if importlib.util.find_spec("zxingcpp") is not None:
            self.skipTest("這個環境有 zxingcpp，無法測缺套件的情況")
        g.run()
        self.assertIn("擴充中心", g.nodes["z"].error)


class StartupTest(unittest.TestCase):
    def test_bootstrap_loads_user_module_and_reports_failures(self):
        from seelab.plugins import modules
        d = modules.modules_dir()
        with open(os.path.join(d, "broken_startup.py"), "w", encoding="utf-8") as f:
            f.write("raise RuntimeError('boom')\n")
        try:
            self.assertGreaterEqual(bootstrap.init(), 1)
            self.assertIn("broken_startup.py", modules.last_errors)
        finally:
            os.remove(os.path.join(d, "broken_startup.py"))
            bootstrap.init()


if __name__ == "__main__":
    unittest.main()


class AutoLayoutTest(unittest.TestCase):
    def messy(self):
        g = Graph()
        g.add_node("file", "src", {"path": ""}, (1900, 500))
        g.add_node("cvtcolor", "gray", pos=(10, 30))
        g.add_node("blur", "blur", pos=(900, 1100))
        g.add_node("canny", "edge", pos=(40, 600))
        g.add_node("threshold", "th", pos=(700, 10))
        g.add_node("contours", "cnt", pos=(1400, 1500))
        g.connect("src", "gray"); g.connect("gray", "blur"); g.connect("blur", "edge")
        g.connect("gray", "th"); g.connect("th", "cnt"); g.connect("src", "cnt", 1)
        g.add_node("invert", "lonely1", pos=(300, 1500))                  # Two independent nodes
        g.add_node("invert", "lonely2", pos=(7, 2000))
        return g

    def test_layers_flow_left_to_right_and_no_overlap(self):
        from seelab.core.layout import NODE_W, apply_layout, node_height
        g = self.messy()
        apply_layout(g)
        for s, _sp, d, _dp in g.edges:
            self.assertGreater(g.nodes[d].pos[0], g.nodes[s].pos[0], f"{s}->{d} 沒有由左往右")
        rects = [(n.pos[0], n.pos[1], n.pos[0] + NODE_W, n.pos[1] + node_height(n)) for n in g.nodes.values()]
        for i, a in enumerate(rects):
            for b in rects[i + 1:]:
                overlap = a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                self.assertFalse(overlap, f"節點重疊 {a} {b}")
        self.assertEqual(g.nodes["src"].pos[0], g.nodes["lonely1"].pos[0])    # Aligned in the same column (the sources are all in column 0)

    def test_longest_path_layering_and_anchor_and_idempotent(self):
        from seelab.core.layout import NODE_W, X_GAP, apply_layout
        g = self.messy()
        ox = min(n.pos[0] for n in g.nodes.values()); oy = min(n.pos[1] for n in g.nodes.values())
        apply_layout(g)
        self.assertEqual(min(n.pos[0] for n in g.nodes.values()), ox)           # The top-left corner does not move
        self.assertAlmostEqual(min(n.pos[1] for n in g.nodes.values()), oy)
        step = NODE_W + X_GAP
        col = {i: round((n.pos[0] - ox) / step) for i, n in g.nodes.items()}
        self.assertEqual((col["src"], col["gray"], col["th"], col["blur"], col["cnt"], col["edge"]), (0, 1, 2, 2, 3, 3))
        before = {i: n.pos for i, n in g.nodes.items()}
        self.assertEqual(apply_layout(g), 0)                                    # Arranging again does not move anything
        self.assertEqual(before, {i: n.pos for i, n in g.nodes.items()})

    def test_disconnected_groups_stack_and_subset_only_moves_selection(self):
        from seelab.core.layout import apply_layout
        g = self.messy()
        apply_layout(g)
        ys = sorted(g.nodes[i].pos[1] for i in ("lonely1", "lonely2"))
        main_bottom = max(n.pos[1] for i, n in g.nodes.items() if i not in ("lonely1", "lonely2"))
        self.assertGreater(ys[0], main_bottom - 1)                              # Independent nodes are placed below the main flow
        g2 = self.messy()
        keep = {i: n.pos for i, n in g2.nodes.items() if i not in ("gray", "blur")}
        apply_layout(g2, ["gray", "blur"])
        self.assertEqual(keep, {i: n.pos for i, n in g2.nodes.items() if i not in ("gray", "blur")})

    def test_constants_match_canvas_and_ui_button_works(self):
        from seelab.core import layout
        from seelab.ui import canvas as cv
        self.assertEqual((layout.NODE_W, layout.HEAD_H, layout.ROW_H), (cv.NODE_W, cv.HEAD_H, cv.ROW_H))
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])      # Keep the reference, otherwise the object is collected and Qt crashes outright
        from seelab.ui.main_window import MainWindow
        w = MainWindow(self.messy())
        w.ask_to_save = False
        w.autosave_dir = os.path.join(TMP, "auto_lay")
        w.show()
        n = w.canvas.auto_arrange()
        self.assertGreater(n, 0)
        w.undo()                                                                # Arranging can be undone
        self.assertEqual(tuple(w.graph.nodes["src"].pos), (1900.0, 500.0))
        w.redo()
        self.assertNotEqual(tuple(w.graph.nodes["src"].pos), (1900.0, 500.0))
        w.close()
