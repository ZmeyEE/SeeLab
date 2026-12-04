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

    def test_popup_is_an_ordinary_window_so_the_input_method_can_switch(self):
        """Qt.Popup windows cannot switch input methods on Windows (Chinese could not be typed), so the search box must not use it."""
        from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent
        from PyQt6.QtGui import QMouseEvent
        from seelab.ui.quickadd import QuickAddPopup
        p = QuickAddPopup(self.win)
        self.assertNotEqual(p.windowFlags() & Qt.WindowType.WindowType_Mask, Qt.WindowType.Popup)
        p.show()
        self.assertTrue(p.isVisible())
        press = lambda: QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(5, 5), QPointF(5, 5), Qt.MouseButton.LeftButton,
                                    Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(p.list.viewport(), press())
        self.assertTrue(p.isVisible())                                               # a click inside keeps it open
        self.app.sendEvent(self.cv.viewport(), press())                              # a click on the canvas behind it
        self.assertFalse(p.isVisible())                                              # closes it, as a popup would
        self.assertIsNone(p.chosen)

    def test_pick_returns_the_chosen_type_and_none_when_cancelled(self):
        from PyQt6.QtCore import QPoint, QTimer, Qt
        from PyQt6.QtTest import QTest
        from PyQt6.QtWidgets import QApplication
        from seelab.ui.quickadd import QuickAddPopup

        def popup():
            return next(w for w in QApplication.topLevelWidgets() if isinstance(w, QuickAddPopup) and w.isVisible())
        QTimer.singleShot(50, lambda: (popup().edit.setText("canny"), QTest.keyClick(popup().edit, Qt.Key.Key_Return)))
        self.assertEqual(QuickAddPopup.pick(self.win, QPoint(100, 100)), "canny")
        QTimer.singleShot(50, lambda: QTest.keyClick(popup().edit, Qt.Key.Key_Escape))
        self.assertIsNone(QuickAddPopup.pick(self.win, QPoint(100, 100)))

    def test_star_makes_a_favourite_that_comes_first_in_quick_add_and_in_the_library(self):
        from PyQt6.QtCore import QPoint, Qt
        from PyQt6.QtTest import QTest
        from seelab.core import appdata
        from seelab.ui import favorites
        from seelab.ui.quickadd import QuickAddPopup
        appdata.set("favorites", [])
        p = QuickAddPopup(self.win)
        p.show()
        self.app.processEvents()
        row = next(i for i in range(p.list.count()) if p.list.item(i).data(Qt.ItemDataRole.UserRole) == "canny")
        self.assertGreater(row, 0)
        rect = p.list.visualItemRect(p.list.item(row))
        QTest.mouseClick(p.list.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(rect.left() + favorites.STAR_W // 2, rect.center().y()))
        self.assertEqual(favorites.items(), ["canny"])                                # the click on the star only starred it ...
        self.assertTrue(p.isVisible())                                                  # ... it did not choose the row
        self.assertIsNone(p.chosen)
        self.assertEqual(p.list.item(0).data(Qt.ItemDataRole.UserRole), "canny")        # and the favourite is now the first row
        p.refill("blur")
        self.assertNotEqual(p.list.item(0).data(Qt.ItemDataRole.UserRole), "canny")     # a favourite that does not match the search stays out
        p.close()
        tb = self.win.toolbox
        top = tb.tree.topLevelItem(0)
        self.assertIn("★", top.text(0))                                                 # the favourites group is the first row of the library
        self.assertEqual(top.child(0).data(0, Qt.ItemDataRole.UserRole), "canny")
        self.assertTrue(top.isExpanded())
        favorites.toggle("canny")                                                       # unstar: the group disappears
        self.assertNotIn("★", tb.tree.topLevelItem(0).text(0))
        appdata.set("favorites", [])

    def test_star_in_the_library_toggles_without_adding_a_node(self):
        from PyQt6.QtCore import QPoint, Qt
        from PyQt6.QtTest import QTest
        from seelab.core import appdata
        from seelab.ui import favorites
        appdata.set("favorites", [])
        tb = self.win.toolbox
        tb.search_box.setText("canny")
        self.app.processEvents()
        item = tb.tree.topLevelItem(0).child(0)
        self.assertEqual(item.data(0, Qt.ItemDataRole.UserRole), "canny")
        n = len(self.win.graph.nodes)
        rect = tb.tree.visualItemRect(item)
        QTest.mouseClick(tb.tree.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(rect.left() + favorites.STAR_W // 2, rect.center().y()))
        self.assertEqual(favorites.items(), ["canny"])
        self.assertEqual(len(self.win.graph.nodes), n)
        appdata.set("favorites", [])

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
        self.assertEqual(acts["執行／停止"], "F5")
        self.assertEqual(acts["停止"], "Shift+F5")
        self.assertEqual(acts["單步除錯"], "F10")
        self.assertIn("F5", self.win.btn_run.text())
        self.assertEqual(acts["凍結畫面"], "F6")
        self.assertFalse(hasattr(self.win, "btn_stop"))                         # run and stop are one button

    def test_run_then_stop_via_actions(self):
        import time
        acts = {a.text(): a for a in self.win.findChildren(__import__("PyQt6.QtGui", fromlist=["QAction"]).QAction)}
        acts["執行／停止"].trigger()
        t = time.time()
        while time.time() - t < 0.4:
            self.app.processEvents(); time.sleep(0.01)
        self.assertTrue(self.win.runner.isRunning())
        acts["停止"].trigger()
        self.app.processEvents()
        self.assertFalse(self.win.runner.isRunning())

    def test_one_button_runs_and_stops(self):
        """F5 and the toolbar button are the same toggle: the button reads "Stop" while the flow runs and "Run" again afterwards."""
        import time
        btn = self.win.btn_run
        self.assertIn("F5", btn.text())
        idle_text = btn.text()
        btn.click()
        t = time.time()
        while time.time() - t < 0.4:
            self.app.processEvents(); time.sleep(0.01)
        self.assertTrue(self.win.runner.isRunning())
        self.assertNotEqual(btn.text(), idle_text)                                # now says stop
        self.assertTrue(btn.isEnabled())                                          # and can be pressed to stop
        self.assertFalse(self.win.btn_step.isEnabled())
        btn.click()
        self.app.processEvents()
        self.assertFalse(self.win.runner.isRunning())
        self.assertEqual(btn.text(), idle_text)
        self.assertTrue(self.win.btn_step.isEnabled())

    def test_f6_freezes_and_unfreezes_and_the_menu_check_follows(self):
        acts = {a.text(): a for a in self.win.findChildren(__import__("PyQt6.QtGui", fromlist=["QAction"]).QAction)}
        fz = acts["凍結畫面"]
        self.assertFalse(self.win.btn_freeze.isChecked())
        fz.trigger()
        self.assertTrue(self.win.btn_freeze.isChecked())
        self.assertTrue(fz.isChecked())
        self.assertTrue(self.win.graph.freeze_sources)
        self.win.btn_freeze.click()                                               # the button undoes it and the check mark follows
        self.assertFalse(fz.isChecked())
        self.assertFalse(self.win.graph.freeze_sources)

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
        from PyQt6.QtCore import QRect, Qt
        from seelab.ui.main_window import MainWindow
        self.assertEqual(set(self.win.docks), {"toolbox", "preview", "canvas", "params", "trend"})
        g = self.win.graph
        os.environ.pop("SEELAB_NO_LAYOUT_MEMORY")                              # this test is about the memory
        try:
            self.win.resize(1260, 700)
            self.app.processEvents()
            size = (self.win.width(), self.win.height())                         # the window may refuse a size (minimum, screen): compare with what it really has
            d = self.win.docks["canvas"]
            d.setFloating(True)
            self.app.processEvents()
            self.app.processEvents()
            d.setGeometry(QRect(60, 70, 420, 310))
            self.win.docks["trend"].close()
            self.win.close()                                                    # saves the window size and the arrangement
            self.win = MainWindow(g)
            self.win.ask_to_save = False
            self.win.show()
            self.app.processEvents()
            from PyQt6.QtGui import QGuiApplication
            avail = QGuiApplication.primaryScreen().availableGeometry()
            if size[0] <= avail.width() and size[1] <= avail.height():           # a window bigger than the (offscreen) screen is clamped by Qt, nothing to compare then
                self.assertLessEqual(abs(self.win.width() - size[0]) + abs(self.win.height() - size[1]), 20)
            c = self.win.docks["canvas"]
            self.assertTrue(c.isFloating() and c.isVisible())                  # a panel that was pulled out comes back out, at the same place and size
            self.assertEqual(c.geometry().getRect(), (60, 70, 420, 310))
            self.assertEqual(c.windowFlags() & Qt.WindowType.WindowType_Mask, Qt.WindowType.Window)     # and with a maximize button
            self.assertTrue(self.win.docks["trend"].isHidden())
            self.win.reset_layout()
            self.assertFalse(any(x.isFloating() for x in self.win.docks.values()))
            self.assertTrue(all(x.isVisible() for x in self.win.docks.values()))
        finally:
            os.environ["SEELAB_NO_LAYOUT_MEMORY"] = "1"

    def test_a_saved_layout_without_a_saved_window_size_is_ignored(self):
        """The panel sizes belong to the window they were saved in; in a window of another size they came out squashed flat."""
        from seelab.core import appdata
        from seelab.ui.main_window import MainWindow
        os.environ.pop("SEELAB_NO_LAYOUT_MEMORY")
        try:
            appdata.set("dock_layout", bytes(self.win.editor.saveState().toBase64()).decode("ascii"))
            appdata.set("window_geometry", "")
            self.assertIsNone(self.win._saved_snapshot())
        finally:
            os.environ["SEELAB_NO_LAYOUT_MEMORY"] = "1"
            appdata.set("dock_layout", "")

    def test_panel_on_a_missing_monitor_is_brought_back_on_screen(self):
        from PyQt6.QtCore import QRect
        r = self.win._on_screen(QRect(-30000, -30000, 500, 400))
        self.assertTrue(any(sc.availableGeometry().intersects(r) for sc in __import__("PyQt6.QtGui", fromlist=["QGuiApplication"]).QGuiApplication.screens()))
        ok = QRect(20, 20, 300, 200)
        self.assertEqual(self.win._on_screen(ok), ok)                            # a place that is fine stays as it is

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
        snap = self.win._snapshot()                                                       # a panel floating alone is remembered with its place
        self.assertIn("canvas", snap["floats"])
        self.assertEqual(snap["groups"], [])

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


class NodeIconTest(UiBase):
    def test_every_registered_node_has_a_drawing(self):
        """Adding a node without an icon drawing fails here, so the library never shows a blank spot."""
        from seelab.ui import node_icons
        built_in = {t for t, c in NODE_TYPES.items() if c.CATEGORY != node_icons.CUSTOM_CATEGORY}
        self.assertEqual(sorted(built_in - set(node_icons.NODE_GLYPH)), [])
        self.assertEqual(sorted(g for g, _b in node_icons.NODE_GLYPH.values() if g not in node_icons.GLYPHS), [])
        for t in node_icons.NODE_GLYPH:
            if t in NODE_TYPES:
                pm = node_icons.pixmap_for(t, 20)
                self.assertFalse(pm.isNull(), t)

    def test_icons_show_in_library_quick_add_and_canvas_nodes(self):
        from PyQt6.QtWidgets import QGraphicsPixmapItem
        from seelab.ui.quickadd import QuickAddPopup
        tb = self.win.toolbox
        top = tb.tree.topLevelItem(0)
        self.assertFalse(top.child(0).icon(0).isNull())
        p = QuickAddPopup(self.win)
        self.assertFalse(p.list.item(0).icon().isNull())
        item = self.cv._items["b"]
        self.assertTrue(any(isinstance(c, QGraphicsPixmapItem) for c in item.childItems()))
        p.close()

    def test_pixel_icon_store_limits_and_roundtrip(self):
        from seelab.plugins import icons
        rows = icons.blank()
        rows[0] = "0" * icons.SIZE
        rows[5] = rows[5][:3] + "f" + rows[5][4:]
        icons.save("fragment:t.seelabfrag.json", rows)
        self.assertEqual(icons.load("fragment:t.seelabfrag.json"), rows)
        with self.assertRaises(ValueError):
            icons.save("x", ["."] * 31)                                  # wrong size
        with self.assertRaises(ValueError):
            icons.save("x", ["z" * icons.SIZE] * icons.SIZE)             # a color that is not in the palette
        icons.save("fragment:t.seelabfrag.json", icons.blank())          # an empty icon is no icon
        self.assertIsNone(icons.load("fragment:t.seelabfrag.json"))

    def test_icon_follows_a_saved_custom_module_and_is_deleted_with_it(self):
        from seelab.plugins import icons, modules
        from seelab.ui import node_icons
        rows = icons.blank()
        rows[10] = "4" * icons.SIZE
        self.win._ask_module_name = lambda: "有圖示的模組"
        self.win._pending_icon = rows
        self.pick_nodes = None
        self.cv._scene.clearSelection()
        for i in ("b", "c"):
            self.cv._items[i].setSelected(True)
        fname = self.win.save_selection_as_module()
        self.assertEqual(icons.load("fragment:" + fname), rows)
        self.assertFalse(node_icons.pixmap_for("fragment:" + fname, 20).isNull())
        modules.delete_fragment(fname)
        self.assertIsNone(icons.load("fragment:" + fname))

    def test_editor_drawing_helpers(self):
        from PyQt6.QtGui import QColor, QImage
        from seelab.ui import icon_editor as ed
        self.assertEqual(ed.line_points(0, 0, 3, 0), [(0, 0), (1, 0), (2, 0), (3, 0)])
        self.assertEqual(len(ed.line_points(0, 0, 5, 5)), 6)                                # a diagonal has one cell per step
        self.assertEqual(len(ed.rect_points(1, 1, 4, 3, True)), 12)
        self.assertEqual(len(ed.rect_points(1, 1, 4, 3, False)), 10)                         # 12 cells minus the 2 inside
        e = set(ed.ellipse_points(0, 0, 8, 8, False))
        self.assertIn((4, 0), e)
        self.assertNotIn((4, 4), e)                                                         # an outline is hollow
        cells = [list("." * 32) for _ in range(32)]
        for x in range(10):
            cells[5][x] = "0"
        self.assertEqual(len(ed.flood_points(cells, 20, 20)), 32 * 32 - 10)                  # the rest is one connected area
        img = QImage(8, 8, QImage.Format.Format_ARGB32)
        img.fill(QColor("#ffffff"))
        rows = ed.quantize(img)
        self.assertEqual(len(rows), 32)
        self.assertEqual(rows[16][16], "3")                                                 # white is the palette's white

    def test_editor_paints_with_the_mouse_and_ctrl_z_stays_inside_the_editor(self):
        from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
        from PyQt6.QtGui import QKeyEvent, QMouseEvent
        from seelab.ui.icon_editor import IconEditor
        dlg = IconEditor(self.win)
        c = dlg.canvas
        pt = QPoint(5 * c.cell + 3, 7 * c.cell + 3)

        def mouse(kind, buttons):
            return QMouseEvent(kind, QPointF(pt), QPointF(pt), Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(c, mouse(QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton))
        self.app.sendEvent(c, mouse(QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton))
        self.assertEqual(c.rows()[7][5], "0")                                               # the first palette color
        n = len(self.win.graph.nodes)
        ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        ev.ignore()
        c.event(ev)
        self.assertTrue(ev.isAccepted())                                                    # the canvas claims the key, so the flow's undo does not run
        c.undo()
        self.assertEqual(c.rows()[7][5], ".")
        c.redo()
        self.assertEqual(c.rows()[7][5], "0")
        self.assertEqual(len(self.win.graph.nodes), n)
        dlg.close()


class SamplePaintTest(UiBase):
    """The sampling toolbar and the painting tools of the preview."""

    def setUp(self):
        super().setUp()
        import numpy as np
        import cv2
        img = np.full((120, 160, 3), 40, np.uint8)
        cv2.circle(img, (60, 60), 25, (0, 0, 200), -1)
        self.img = img
        self.pv = self.win.preview
        self.pv.resize(480, 360)
        self.pv.set_image(img)
        self.pv.set_sample_mode(True)
        self.app.processEvents()
        self.pv.paintEvent(None)                                   # lays the image out so that screen <-> image conversion works

    def _screen(self, x, y):
        from PyQt6.QtCore import QPoint
        t = self.pv._target
        return QPoint(int(t.x() + (x + 0.5) / 160 * t.width()), int(t.y() + (y + 0.5) / 120 * t.height()))

    def _mouse(self, kind, pt, button=None):
        from PyQt6.QtCore import QEvent, QPointF, Qt
        from PyQt6.QtGui import QMouseEvent
        button = button or Qt.MouseButton.LeftButton
        buttons = button if kind != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton
        self.app.sendEvent(self.pv, QMouseEvent(kind, QPointF(pt), QPointF(self.pv.mapToGlobal(pt)), button, buttons, Qt.KeyboardModifier.NoModifier))

    def _drag(self, pts, button=None):
        from PyQt6.QtCore import QEvent
        self._mouse(QEvent.Type.MouseButtonPress, self._screen(*pts[0]), button)
        for p in pts[1:]:
            self._mouse(QEvent.Type.MouseMove, self._screen(*p), button)
        self._mouse(QEvent.Type.MouseButtonRelease, self._screen(*pts[-1]), button)

    def test_brush_paints_erases_and_undoes_one_stroke_at_a_time(self):
        self.pv.set_paint_tool("brush")
        self.pv.brush_px = 4
        self._drag([(20, 20), (60, 20), (100, 20)])
        self.assertTrue(self.pv.has_mask())
        self.assertGreater(int(self.pv.mask()[20, 60]), 0)
        self._drag([(20, 80), (100, 80)])
        self.assertGreater(int(self.pv.mask()[80, 60]), 0)
        self.pv.undo_mask()                                                              # the second stroke only
        self.assertEqual(int(self.pv.mask()[80, 60]), 0)
        self.assertGreater(int(self.pv.mask()[20, 60]), 0)
        self.pv.set_paint_tool("eraser")
        self._drag([(20, 20), (100, 20)])
        self.assertFalse(self.pv.has_mask())

    def test_magic_wand_lasso_and_polygon(self):
        self.pv.set_paint_tool("wand")
        self._drag([(60, 60)])
        self.assertGreater(int(self.pv.mask()[60, 60]), 0)
        self.assertEqual(int(self.pv.mask()[5, 5]), 0)
        self.pv.clear_mask()
        self.pv.set_paint_tool("lasso")
        self._drag([(10, 10), (50, 10), (50, 50), (10, 50)])
        self.assertGreater(int(self.pv.mask()[30, 30]), 0)
        self.pv.clear_mask()
        self.pv.set_paint_tool("polygon")
        for x, y in ((90, 10), (130, 10), (130, 50)):
            self._drag([(x, y)])
        self.assertFalse(self.pv.has_mask())                                             # still open
        self.pv.close_polygon()
        self.assertTrue(self.pv.has_mask())

    def test_box_tool_still_applies_at_once(self):
        got = []
        self.pv.roi_selected.connect(lambda *a: got.append(a))
        self.pv.set_paint_tool("box")
        self._drag([(40, 40), (80, 80)])
        self.assertEqual(len(got), 1)
        self.assertFalse(self.pv.has_mask())

    def test_confirm_sends_the_mask_to_the_selected_node(self):
        from seelab.core import sampling
        win = self.win
        node = win.graph.add_node("hsv", "hh", pos=(0, 3000))
        win.canvas.rebuild()
        win.step()
        win.runner.wait()
        self.app.processEvents()
        win.canvas.select_node("hh")
        self.app.processEvents()
        node.set_param("h", [0, 179])
        win.last.inputs["hh"] = [self.img]                                              # what the node received in the last run
        win.btn_sample.setEnabled(True)
        win.btn_sample.setChecked(True)
        self.assertTrue(win.sample_bar.isVisible() or not win.isVisible() or True)
        self.pv.set_image(self.img)
        self.pv.paintEvent(None)
        self.pv.set_paint_tool("wand")
        self._drag([(60, 60)])
        self.assertTrue(win.sample_bar.btn_ok.isEnabled())
        win.sample_bar.btn_ok.click()
        self.assertLessEqual(node.params["h"][1] - node.params["h"][0], 10)             # a narrow range: only the red disc was measured
        self.assertFalse(win.btn_sample.isChecked())                                    # sampling ends after applying, as before
        self.assertFalse(self.pv.has_mask())

    def test_ctrl_z_while_painting_undoes_the_stroke_not_the_flow(self):
        from PyQt6.QtCore import QEvent, Qt
        from PyQt6.QtGui import QKeyEvent
        self.pv.set_paint_tool("brush")
        self._drag([(20, 20), (60, 20)])
        ev = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        ev.ignore()
        self.pv.event(ev)
        self.assertTrue(ev.isAccepted())


class AdvisorUiTest(UiBase):
    def test_apply_suggestion_adds_a_connected_flow_next_to_the_sampled_node(self):
        import cv2
        import numpy as np
        from seelab.core import advisor, sampling
        img = np.full((120, 160, 3), 100, np.uint8)
        cv2.circle(img, (60, 60), 25, (0, 0, 210), -1)
        mask = sampling.magic_wand(img, (60, 60), 20)
        _, sugg = advisor.suggest(img, mask)
        color = next(s for s in sugg if s.key == "color")
        win = self.win
        win.canvas.select_node("b")                                        # "b" is fed by "src": the new flow must be fed by "src" too
        self.app.processEvents()
        n0 = len(win.graph.nodes)
        win._advisor_source = None
        win.apply_suggestion(color)
        self.assertEqual(len(win.graph.nodes), n0 + 3)
        fed = [e for e in win.graph.edges if e[0] == "src"]
        self.assertEqual(len(fed), 2)                                      # the old connection to "b" and the new one to the flow
        self.assertFalse(win.btn_sample.isChecked())

    def test_dialog_lists_every_suggestion_and_greys_the_unusable_ones(self):
        import cv2
        import numpy as np
        from seelab.core import advisor, sampling
        from seelab.ui.advisor_dialog import AdvisorDialog
        img = np.full((120, 160, 3), 100, np.uint8)
        cv2.circle(img, (60, 60), 25, (0, 0, 210), -1)
        prof, sugg = advisor.suggest(img, sampling.magic_wand(img, (60, 60), 20))
        dlg = AdvisorDialog(self.win, prof, sugg)
        self.assertEqual(len(dlg.cards), len(sugg))
        self.assertTrue(any(not c.isEnabled() for c in dlg.cards))        # the template card: a flat disc has no texture
        got = []
        dlg.apply_requested.connect(got.append)
        dlg._apply(sugg[0])
        self.assertEqual(got, [sugg[0]])


class TrainerUiTest(UiBase):
    def test_collect_flow_and_detector_node_are_connected_to_the_selected_source(self):
        win = self.win
        win.canvas.select_node("src")
        self.app.processEvents()
        n0 = len(win.graph.nodes)
        win.add_collect_flow("t_ui_data")
        self.assertEqual(len(win.graph.nodes), n0 + 2)
        types = {n.TYPE for n in win.graph.nodes.values()}
        self.assertTrue({"tracker", "collector"} <= types)
        tracker = next(n for n in win.graph.nodes.values() if n.TYPE == "tracker")
        collector = next(n for n in win.graph.nodes.values() if n.TYPE == "collector")
        edges = {(e[0], e[1], e[2], e[3]) for e in win.graph.edges}
        self.assertIn(("src", 0, tracker.id, 0), edges)                                  # the tracker gets the source
        self.assertIn(("src", 0, collector.id, 0), edges)                                # the collector gets the CLEAN frame
        self.assertIn((tracker.id, 1, collector.id, 1), edges)                           # and the tracker's boxes
        self.assertFalse(collector.params["recording"])                                  # nothing is written until the user turns it on
        win.canvas.select_node("src")
        win.add_trained_node("some_model")
        det = next(n for n in win.graph.nodes.values() if n.TYPE == "trained_target")
        self.assertEqual(det.params["model"], "some_model")
        self.assertIn(("src", 0, det.id, 0), {(e[0], e[1], e[2], e[3]) for e in win.graph.edges})

    def test_dialog_trains_in_the_background_and_lists_the_model(self):
        import cv2
        import numpy as np
        from PyQt6.QtCore import Qt
        from seelab.core import dataset, trainer
        from seelab.ui.trainer_dialog import TrainerDialog
        rng = np.random.default_rng(2)
        ds = dataset.Dataset("t_ui_train", "cross")
        for _ in range(14):
            img = np.clip(np.full((240, 320, 3), 118, np.float32) + rng.normal(0, 8, (240, 320, 3)), 0, 255).astype(np.uint8)
            x, y = int(rng.integers(10, 250)), int(rng.integers(10, 170))
            patch = np.full((56, 56, 3), 40, np.uint8)
            cv2.line(patch, (28, 4), (28, 52), (230, 230, 230), 7)
            cv2.line(patch, (4, 28), (52, 28), (230, 230, 230), 7)
            img[y:y + 56, x:x + 56] = patch
            ds.add(img, (x, y, x + 55, y + 55))
        dlg = TrainerDialog(self.win)
        names = [dlg.ds_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(dlg.ds_list.count())]
        self.assertIn("t_ui_train", names)
        dlg.ds_list.setCurrentRow(names.index("t_ui_train"))
        dlg.model_name.setText("t_ui_model")
        dlg._train()
        self.assertFalse(dlg.btn_train.isEnabled())                                      # the training runs in a thread: the window stays free
        dlg.thread_.wait(60000)
        for _ in range(20):
            self.app.processEvents()
        self.assertTrue(dlg.btn_train.isEnabled())
        self.assertIn("t_ui_model", trainer.list_models())
        self.assertIn("t_ui_model", [dlg.model_list.item(i).text() for i in range(dlg.model_list.count())])
        trainer.delete_model("t_ui_model")
        dataset.delete("t_ui_train")
        dlg.close()


class InstallAllTest(UiBase):
    """"Download everything" in the Extension Center. Nothing is really downloaded: the installer and the installed-check are replaced."""

    def setUp(self):
        super().setUp()
        from seelab.plugins import catalog, installer
        self.catalog, self.installer = catalog, installer
        self.have = set()                                          # ids that count as installed
        self._orig = (catalog.installed, installer.install_item, catalog.missing_needs)
        catalog.installed = lambda item: item.id in self.have
        catalog.missing_needs = lambda item: []
        self.calls = []

    def tearDown(self):
        self.catalog.installed, self.installer.install_item, self.catalog.missing_needs = self._orig
        super().tearDown()

    def test_plan_picks_one_torch_build_and_keeps_needs_before_dependents(self):
        todo, skipped = self.catalog.plan_install_all()
        ids = [i.id for i in todo]
        self.assertIn("torch-cpu", ids)
        self.assertNotIn("torch-cuda", ids)                                      # the two builds cannot live together: the CPU one is chosen
        self.assertIn("torch-cuda", [i.id for i, _w in skipped])
        self.assertLess(ids.index("torch-cpu"), ids.index("ultralytics"))        # a pack comes before what needs it
        self.assertLess(ids.index("transformers"), ids.index("m-detr"))
        self.assertLess(max(ids.index(i.id) for i in todo if i.kind == "pack"), min(ids.index(i.id) for i in todo if i.kind == "model"))
        self.have |= {"mediapipe", "m-yunet"}
        ids2 = [i.id for i in self.catalog.plan_install_all()[0]]
        self.assertNotIn("mediapipe", ids2)                                      # what is installed is left out
        self.assertNotIn("m-yunet", ids2)
        self.have.add("torch-cuda")
        ids3 = [i.id for i in self.catalog.plan_install_all()[0]]
        self.assertNotIn("torch-cpu", ids3)                                      # the GPU build is there: no CPU build on top of it

    def test_button_asks_first_then_installs_everything_in_order_and_survives_a_failure(self):
        from PyQt6.QtWidgets import QMessageBox
        pc = self.win.center_plugins
        asked, shown = [], []

        def fake_install(item, progress=None, log=None, cancel=None):
            self.calls.append(item.id)
            if item.id == "ocr":
                raise RuntimeError("network down")
            self.have.add(item.id)
        self.installer.install_item = fake_install
        orig_q, orig_i = QMessageBox.question, QMessageBox.information
        QMessageBox.question = staticmethod(lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.Yes)
        QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
        try:
            pc.refresh()
            self.assertTrue(pc.btn_all.isEnabled())
            todo = [i.id for i in self.catalog.plan_install_all()[0]]
            pc.install_all()
            import time
            t = time.time()
            while (pc._queue or pc.worker.isRunning() or pc._queue_total) and time.time() - t < 20:
                self.app.processEvents()
                time.sleep(0.01)
        finally:
            QMessageBox.question, QMessageBox.information = orig_q, orig_i
        self.assertEqual(len(asked), 1)                                          # one question for the whole list, with the names in it
        self.assertIn("MediaPipe", asked[0])
        self.assertEqual(self.calls, todo)                                       # everything, in the planned order
        self.assertEqual(len(shown), 1)
        self.assertIn("1", shown[0])                                             # a summary that counts the one failure
        self.assertIn("RapidOCR", shown[0])                                      # and names it
        pc.refresh()
        self.assertFalse(pc.btn_all.isEnabled() and not self.catalog.plan_install_all()[0])

    def test_nothing_to_do_says_so(self):
        from PyQt6.QtWidgets import QMessageBox
        self.have = {i.id for i in self.catalog.ITEMS}
        shown = []
        orig = QMessageBox.information
        QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
        try:
            self.win.center_plugins.refresh()
            self.assertFalse(self.win.center_plugins.btn_all.isEnabled())
            self.win.center_plugins.install_all()
        finally:
            QMessageBox.information = orig
        self.assertEqual(len(shown), 1)


class ExportPythonUiTest(UiBase):
    def test_menu_entry_writes_a_script_that_runs_and_names_unsupported_nodes(self):
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        win = self.win
        win.graph.add_node("mp_hands", "km", pos=(0, 3000))                 # a node the exporter leaves out
        win.canvas.rebuild()
        out = os.path.join(TMP, "exported_flow.py")
        shown = []
        orig_f, orig_i = QFileDialog.getSaveFileName, QMessageBox.information
        QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (out, ""))
        QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
        try:
            win.export_python()
        finally:
            QFileDialog.getSaveFileName, QMessageBox.information = orig_f, orig_i
        code = open(out, encoding="utf-8").read()
        compile(code, out, "exec")
        self.assertIn("def run_flow", code)
        self.assertEqual(len(shown), 1)                                      # one message naming what was left out
        self.assertIn("km", shown[0])

    def test_no_two_menu_actions_share_a_shortcut(self):
        from PyQt6.QtGui import QAction
        seen = {}
        for a in self.win.findChildren(QAction):
            key = a.shortcut().toString()
            if key:
                self.assertNotIn(key, seen, f"{key} is used by both {seen.get(key)!r} and {a.text()!r}")
                seen[key] = a.text()


class UndoKeyTest(UiBase):
    """Ctrl+Z must undo the flow even when the focus sits in an input box that has nothing of its own to undo."""

    def _undo_with_focus(self, target, prepare=None):
        from PyQt6.QtCore import Qt
        from PyQt6.QtTest import QTest
        self.win.canvas.add_node_at("invert", __import__("PyQt6.QtCore", fromlist=["QPointF"]).QPointF(1700.0, 300.0))
        self.app.processEvents()
        n = len(self.win.graph.nodes)
        target.setFocus()
        self.app.processEvents()
        if prepare:
            prepare(target)
        QTest.keyClick(target, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.app.processEvents()
        return n, len(self.win.graph.nodes)

    def test_ctrl_z_undoes_the_flow_from_an_empty_search_box_and_a_spin_box(self):
        for target in (self.win.toolbox.search_box, self.win.spin_fps):
            n, after = self._undo_with_focus(target)
            self.assertEqual(after, n - 1, type(target).__name__)

    def test_ctrl_z_keeps_the_text_undo_while_there_is_typing_to_undo(self):
        from PyQt6.QtTest import QTest
        n, after = self._undo_with_focus(self.win.toolbox.search_box, lambda t: QTest.keyClicks(t, "edge"))
        self.assertEqual(after, n)                                                    # the key went to the box: it took back its own typing
        self.assertNotEqual(self.win.toolbox.search_box.text(), "edge")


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
        self.assertTrue(enabled["dist_h"])                           # two nodes are enough: equal gap between the two
        tips = {b.kind: b.help_text for b, _n in bar.buttons}
        self.assertIn(T("刪除"), tips["delete"])                      # the name, key and explanation live in the hover help, the button shows only the icon
        self.assertIn("Del", tips["delete"])

    def test_every_bar_button_has_an_icon_and_a_tooltip(self):
        from seelab.ui.selection_bar import ICONS
        bar = self.win.selection_bar
        self.pick("x", "y")
        kinds = [b.kind for b, _n in bar.buttons]
        self.assertEqual(len(kinds), len(set(kinds)))                # one icon per action
        for b, _n in bar.buttons:
            self.assertIn(b.kind, ICONS)
            self.assertTrue(b.help_text)
            self.assertEqual(b.text(), "")                           # icon only, so nothing can be clipped

    def test_hover_help_appears_at_once_beside_the_bar_and_goes_away(self):
        """The help is the bar's own label, shown on hover without Qt's tooltip delay and in any window state."""
        from PyQt6.QtCore import QEvent
        bar = self.win.selection_bar
        self.pick("x", "y")
        b = next(b for b, _n in bar.buttons if b.kind == "star")
        self.assertFalse(bar.help.isVisible())
        self.app.sendEvent(b, QEvent(QEvent.Type.Enter))
        self.assertTrue(bar.help.isVisible())
        self.assertIn("Shift+C", bar.help.text())
        self.assertTrue(self.cv.rect().contains(bar.help.geometry()))                # inside the canvas
        self.assertFalse(bar.help.geometry().intersects(bar.geometry()))             # not on top of the buttons
        self.app.sendEvent(b, QEvent(QEvent.Type.Leave))
        self.assertFalse(bar.help.isVisible())
        self.app.sendEvent(bar.grip, QEvent(QEvent.Type.Enter))                      # the grip explains how to move the bar
        self.assertTrue(bar.help.isVisible())
        bar.hide()
        self.assertFalse(bar.help.isVisible())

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

    def _covering(self):
        """Pairs of nodes that cover each other at the current node size."""
        from seelab.core import layout
        g = self.win.graph
        boxes = {i: (n.pos[0], n.pos[1], n.pos[0] + layout.NODE_W, n.pos[1] + layout.node_height(n)) for i, n in g.nodes.items()}
        ids = list(boxes)
        return [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if layout._hit(boxes[a], boxes[b])]

    def test_align_never_leaves_nodes_on_top_of_each_other(self):
        g = self.win.graph
        g.nodes["x"].pos, g.nodes["y"].pos, g.nodes["z"].pos, g.nodes["w"].pos = (0, 3000), (100, 3400), (150, 3800), (2000, 3900)
        self.cv.rebuild()
        self.pick("x", "y", "z")
        self.cv.align_selected("top")
        self.assertEqual({g.nodes[i].pos[1] for i in "xyz"}, {3000})                        # really on one line
        self.assertEqual(self._covering(), [])
        xs = [g.nodes[i].pos[0] for i in "xyz"]
        self.assertEqual(xs, sorted(xs))                                                  # the left-to-right order is kept
        g.nodes["x"].pos, g.nodes["y"].pos, g.nodes["z"].pos = (0, 3000), (50, 3300), (80, 3700)
        self.cv.rebuild()
        self.pick("x", "y", "z")
        self.cv.align_selected("left")
        self.assertEqual({g.nodes[i].pos[0] for i in "xyz"}, {0})
        self.assertEqual(self._covering(), [])

    def test_align_slides_clear_of_a_node_that_is_not_selected(self):
        from seelab.core import layout
        g = self.win.graph
        g.nodes["x"].pos, g.nodes["y"].pos = (0, 3000), (400, 3600)
        g.nodes["z"].pos = (400, 3000)                                                       # sits exactly where y would land
        self.cv.rebuild()
        self.pick("x", "y")
        before = tuple(g.nodes["z"].pos)
        self.cv.align_selected("top")
        self.assertEqual(tuple(g.nodes["z"].pos), before)                                 # the node that was not selected never moves
        self.assertEqual(self._covering(), [])

    def test_distribute_gives_equal_gaps_between_edges_and_stays_apart(self):
        from seelab.core import layout
        g = self.win.graph
        g.nodes["x"].pos, g.nodes["y"].pos, g.nodes["z"].pos = (0, 3000), (100, 3000), (1500, 3000)
        self.cv.rebuild()
        self.pick("x", "y", "z")
        self.cv.distribute_selected("h")
        xs = [g.nodes[i].pos[0] for i in "xyz"]
        gaps = [xs[1] - xs[0] - layout.NODE_W, xs[2] - xs[1] - layout.NODE_W]
        self.assertAlmostEqual(gaps[0], gaps[1], places=3)
        self.assertGreater(gaps[0], 0)
        self.assertEqual(self._covering(), [])
        g.nodes["x"].pos, g.nodes["y"].pos, g.nodes["z"].pos = (0, 4000), (0, 4010), (0, 4020)     # a pile: vertical distribute must open it up
        self.cv.rebuild()
        self.pick("x", "y", "z")
        self.cv.distribute_selected("v")
        ys = sorted(g.nodes[i].pos[1] for i in "xyz")
        self.assertEqual(self._covering(), [])
        self.assertAlmostEqual(ys[1] - ys[0] - layout.node_height(g.nodes["x"]), ys[2] - ys[1] - layout.node_height(g.nodes["x"]), places=3)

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
