"""UI smoke tests: verify that the main operations chain together.

Covered: single-step preview, switching the preview between inputs and outputs, slider drag, box sampling (HSV, template), toolbox search and drag data,
multi-output ports on the canvas and mouse-dragged connections, delete, add and save / load, continuous run and stop.
Chinese fonts: offscreen mode has no system fonts, so screenshots show boxes; to look at the layout use QT_QPA_PLATFORM=windows
and set SEELAB_SHOT=folder to save window screenshots.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PyQt6.QtCore import QMimeData, QPoint, Qt            # noqa: E402
from PyQt6.QtTest import QTest                            # noqa: E402
from PyQt6.QtWidgets import QApplication                  # noqa: E402

from samples.make_samples import make_cups, make_scene    # noqa: E402
from seelab.core import Graph                         # noqa: E402
from seelab.core.demo import default_graph            # noqa: E402
from seelab.ui.canvas import MIME_NODE                # noqa: E402
from seelab.ui.main_window import MainWindow, image_ports  # noqa: E402
from seelab.ui.range_slider import RangeSlider        # noqa: E402
from seelab.ui.theme import GLOBAL_STYLE              # noqa: E402

CUPS = make_cups(os.path.join(tempfile.gettempdir(), "seelab_cups.png"))
SCENE = make_scene(os.path.join(tempfile.gettempdir(), "seelab_scene.png"))
app = QApplication.instance() or QApplication([])
app.setStyleSheet(GLOBAL_STYLE)
SHOT = os.environ.get("SEELAB_SHOT")


def shot(widget, name):
    if SHOT:
        os.makedirs(SHOT, exist_ok=True)
        widget.grab().save(os.path.join(SHOT, name))


def run_once(win):
    win.step()
    win.runner.wait()
    app.processEvents()


def cups_graph():
    """File -> blur -> HSV (red wrap-around) -> morphology -> contour detection (original image as the background)."""
    g = Graph()
    g.add_node("file", "src", {"path": CUPS}, (20, 60))
    g.add_node("blur", "blur", pos=(260, 20))
    g.add_node("hsv", "hsv", {"h": [170, 10], "s": [120, 255], "v": [60, 255]}, (500, 20))
    g.add_node("morph", "morph", pos=(740, 20))
    g.add_node("contours", "cnt", {"min_area": 1500}, (980, 60))
    g.connect("src", "blur"); g.connect("blur", "hsv"); g.connect("hsv", "morph")
    g.connect("morph", "cnt", 0); g.connect("src", "cnt", 1)
    return g


class UiSmokeTest(unittest.TestCase):
    def setUp(self):
        self.win = MainWindow(cups_graph())
        self.win.ask_to_save = False
        self.win.autosave_dir = os.path.join(tempfile.gettempdir(), "seelab_autosave_test")
        self.win.resize(1440, 900)
        self.win.show()

    def tearDown(self):
        self.win.close()

    def select(self, nid):
        self.win.canvas._scene.clearSelection()
        self.win.canvas._items[nid].setSelected(True)
        app.processEvents()

    def test_step_shows_preview(self):
        run_once(self.win)
        self.assertIsNotNone(self.win.preview._qimg)
        self.assertEqual(self.win.last.errors["cnt"], "")
        self.assertEqual(self.win.graph.nodes["cnt"].info["count"], 3)
        shot(self.win, "1_step.png")

    def test_nodes_show_timing(self):
        run_once(self.win)
        self.assertIn("ms", self.win.canvas._items["hsv"].ms_label.toPlainText())

    def test_preview_combo_switches_between_ports(self):
        run_once(self.win)
        self.select("cnt")
        labels = [self.win.view_combo.itemText(i) for i in range(self.win.view_combo.count())]
        self.assertEqual(labels[0], "輸出：標註影像")
        self.assertIn("輸入：遮罩", labels)
        self.assertGreaterEqual(len(labels), 3)
        a = self.win.preview._qimg.copy()
        self.win.view_combo.setCurrentIndex(labels.index("輸入：遮罩"))
        app.processEvents()
        self.assertNotEqual(a, self.win.preview._qimg)
        cands = image_ports(self.win.graph.nodes["cnt"], self.win.last)
        self.assertEqual([c[0] for c in cands], labels)

    def test_select_hsv_shows_panel_and_histogram(self):
        run_once(self.win)
        self.select("hsv")
        self.assertEqual(self.win.selected.id, "hsv")
        self.assertTrue(self.win.btn_sample.isEnabled())
        run_once(self.win)
        sliders = self.win.panel._sliders
        self.assertEqual(set(sliders), {"h", "s", "v"})
        self.assertIsNotNone(sliders["h"].hist)
        shot(self.win, "2_hsv.png")

    def test_sample_button_disabled_for_unsupported_node(self):
        self.select("blur")
        self.assertFalse(self.win.btn_sample.isEnabled())
        self.select("hsv")
        self.assertTrue(self.win.btn_sample.isEnabled())

    def test_sample_roi_sets_hsv_range(self):
        run_once(self.win)
        self.select("hsv")
        run_once(self.win)
        self.win.btn_sample.setChecked(True)
        self.assertTrue(self.win.preview.caption.startswith("HSV"))
        self.win._on_roi(270, 110, 310, 150)                     # Inside the red cup at hue 175
        self.assertFalse(self.win.btn_sample.isChecked())
        run_once(self.win)
        mask = self.win.last.outputs["hsv"][0]
        self.assertGreater(mask[130, 290], 0)
        shot(self.win, "3_sampled.png")

    def test_sample_roi_template_node(self):
        g = Graph()
        g.add_node("file", "src", {"path": SCENE}); g.add_node("template", "tpl")
        g.connect("src", "tpl")
        self.win.set_graph(g)
        run_once(self.win)
        self.select("tpl")
        self.assertTrue(self.win.btn_sample.isEnabled())
        self.win.btn_sample.setChecked(True)
        self.win._on_roi(560, 40, 724, 204)                      # Box the QR code as the template
        run_once(self.win)
        self.assertEqual(self.win.last.errors["tpl"], "")
        self.assertGreaterEqual(self.win.graph.nodes["tpl"].info["count"], 1)

    def test_range_slider_drag(self):
        s = RangeSlider("H", 179, wrap=True)
        s.resize(400, 150)
        s.show()
        s.set_range(20, 100)
        got = []
        s.changed.connect(lambda lo, hi: got.append((lo, hi)))
        y = int(s._plot_rect().center().y())
        QTest.mousePress(s, Qt.MouseButton.LeftButton, pos=QPoint(int(s._x(100)), y))
        QTest.mouseMove(s, QPoint(int(s._x(150)), y))
        QTest.mouseRelease(s, Qt.MouseButton.LeftButton, pos=QPoint(int(s._x(150)), y))
        self.assertTrue(got)
        self.assertAlmostEqual(s.hi, 150, delta=2)
        self.assertEqual(s.lo, 20)

    def test_mouse_drag_connects_ports(self):
        c, g = self.win.canvas, self.win.graph
        g.edges = []
        c.rebuild()
        c.fitInView(c.scene().itemsBoundingRect().adjusted(-40, -40, 40, 40), Qt.AspectRatioMode.KeepAspectRatio)
        app.processEvents()
        out, inp, vp = c._items["src"].out_ports[0], c._items["blur"].in_ports[0], c.viewport()
        a, b = c.mapFromScene(out.center()), c.mapFromScene(inp.center())
        QTest.mousePress(vp, Qt.MouseButton.LeftButton, pos=a)
        QTest.mouseMove(vp, b)
        QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=b)
        self.assertEqual(g.edges, [("src", 0, "blur", 0)])
        QTest.mousePress(vp, Qt.MouseButton.LeftButton, pos=a)           # Dragged onto empty space: nothing is added
        QTest.mouseMove(vp, QPoint(5, 5))
        QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=QPoint(5, 5))
        self.assertEqual(len(g.edges), 1)

    def test_multi_output_ports_and_type_check_on_canvas(self):
        g = Graph()
        g.add_node("file", "src", {"path": SCENE}, (0, 0)); g.add_node("threshold", "th", pos=(260, 0))
        g.add_node("contours", "cnt", pos=(520, 0)); g.add_node("hull", "hull", pos=(800, 0))
        g.add_node("drawboxes", "draw", pos=(800, 140))
        g.connect("src", "th"); g.connect("th", "cnt")
        self.win.set_graph(g)
        c = self.win.canvas
        self.assertEqual(len(c._items["cnt"].out_ports), 3)
        self.assertEqual(len(c._items["cnt"].in_ports), 2)
        c.fitInView(c.scene().itemsBoundingRect().adjusted(-40, -40, 40, 40), Qt.AspectRatioMode.KeepAspectRatio)
        app.processEvents()
        vp = c.viewport()

        def drag(src_item, sp, dst_item, dp):
            a = c.mapFromScene(c._items[src_item].out_ports[sp].center())
            b = c.mapFromScene(c._items[dst_item].in_ports[dp].center())
            QTest.mousePress(vp, Qt.MouseButton.LeftButton, pos=a)
            QTest.mouseMove(vp, b)
            QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, pos=b)
        drag("cnt", 1, "hull", 0)                                       # Contours -> convex hull: types match, succeeds
        drag("cnt", 2, "draw", 1)                                       # Boxes -> boxes input of the box-drawing node: succeeds
        drag("cnt", 0, "hull", 0)                                       # Image -> contours input of the convex hull: type mismatch, not connected
        self.assertIn(("cnt", 1, "hull", 0), g.edges)
        self.assertIn(("cnt", 2, "draw", 1), g.edges)
        self.assertNotIn(("cnt", 0, "hull", 0), g.edges)

    def test_delete_node_and_edge(self):
        c = self.win.canvas
        c._items["blur"].setSelected(True)
        c.delete_selected()
        self.assertNotIn("blur", self.win.graph.nodes)
        self.assertNotIn("blur", c._items)

    def test_add_node_from_toolbox_and_save_load(self):
        n_before = len(self.win.graph.nodes)
        self.win.canvas.add_node_at("canny", self.win.canvas.next_free_pos())
        self.assertEqual(len(self.win.graph.nodes), n_before + 1)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.seelab.json")
            self.win.graph.save(p)
            self.win.set_graph(Graph.load(p), p)
        self.assertEqual(len(self.win.graph.nodes), n_before + 1)
        self.assertEqual(len(self.win.canvas._items), n_before + 1)

    def test_toolbox_search_and_mime(self):
        tb = self.win.toolbox
        total = tb.tree.topLevelItemCount()
        self.assertGreaterEqual(total, 10)                              # Number of categories
        tb.search_box.setText("canny")
        leaves = [tb.tree.topLevelItem(i).child(j) for i in range(tb.tree.topLevelItemCount())
                  for j in range(tb.tree.topLevelItem(i).childCount())]
        self.assertEqual(leaves[0].data(0, Qt.ItemDataRole.UserRole), "canny")
        self.assertLess(len(leaves), 6)
        self.assertIn("符合", tb.count_label.text())
        mime = tb.tree.mimeData([leaves[0]])
        self.assertEqual(bytes(mime.data(MIME_NODE)).decode(), "canny")
        got = []
        tb.add_requested.connect(got.append)
        tb._on_double(leaves[0], 0)
        self.assertEqual(got, ["canny"])
        tb.search_box.setText("zzzz不存在")
        self.assertEqual(tb.tree.topLevelItemCount(), 0)
        tb.search_box.setText("")
        self.assertEqual(tb.tree.topLevelItemCount(), total)

    def test_canvas_drop_creates_node(self):
        c = self.win.canvas
        mime = QMimeData()
        mime.setData(MIME_NODE, b"houghcircles")
        before = len(self.win.graph.nodes)
        c.add_node_at(bytes(mime.data(MIME_NODE)).decode(), c.next_free_pos())
        self.assertEqual(len(self.win.graph.nodes), before + 1)

    def test_property_panel_generic_kinds(self):
        """Controls of every parameter kind can be built (shown one by one with nodes that have all kinds of parameters)."""
        for t in ("camera", "file", "folder", "template", "filter2d", "recorder", "text", "perspective", "yolo"):
            with self.subTest(node=t):
                g = Graph()
                node = g.add_node(t)
                self.win.panel.show_node(node)
                self.assertIsNotNone(self.win.panel._status)
        self.win.panel.show_node(None)

    def test_continuous_run_and_stop(self):
        """Continuous run in the background thread: several frames must arrive, FPS is reasonable, and the thread really ends after stop."""
        import time
        frames = []
        self.win.runner.finished_frame.connect(lambda r: frames.append(r))
        self.win.run()
        t0 = time.time()
        while time.time() - t0 < 0.8:
            app.processEvents()
            time.sleep(0.01)
        self.win.stop()
        app.processEvents()
        self.assertGreaterEqual(len(frames), 5)
        self.assertFalse(self.win.runner.isRunning())
        self.assertTrue(self.win.btn_run.isEnabled())
        self.assertLess(max(f.fps for f in frames), 40)

    def test_default_graph_opens(self):
        self.win.set_graph(default_graph(CUPS))
        run_once(self.win)
        self.assertEqual(self.win.last.errors["edge"], "")

    # ---------- 2026-12 UI improvements ----------
    def test_double_click_add_autoconnects_and_chains(self):
        """Double-click add with a node selected: the new node goes to the right, is connected automatically and selected, so chaining can continue."""
        self.win.set_graph(Graph())
        self.win.toolbox.add_requested.emit("file")
        self.win.toolbox.add_requested.emit("cvtcolor")
        self.win.toolbox.add_requested.emit("canny")
        g = self.win.graph
        self.assertEqual(len(g.nodes), 3)
        self.assertEqual(len(g.edges), 2)
        xs = [n.pos[0] for n in g.nodes.values()]
        self.assertEqual(xs, sorted(xs))
        self.assertEqual(self.win.selected.TYPE, "canny")

    def test_autoconnect_picks_compatible_ports(self):
        """YOLO (image, boxes, points) -> zone count (boxes, image): it must connect to the "boxes" input, not first output to first input."""
        self.win.set_graph(Graph())
        self.win.toolbox.add_requested.emit("yolo")
        self.win.toolbox.add_requested.emit("zonecount")
        (src, sport, dst, dport), = self.win.graph.edges
        self.assertEqual(self.win.graph.nodes[src].OUTPUTS[sport][1], "boxes")
        self.assertEqual(self.win.graph.nodes[dst].INPUTS[dport][1], "boxes")

    def test_undo_redo_walks_back_through_structure_and_params(self):
        w = self.win
        n0 = len(w.graph.nodes)
        w.canvas.add_node_at("equalize", __import__("PyQt6.QtCore", fromlist=["QPointF"]).QPointF(1700.0, 300.0))             # a spot that is surely free: the toolbox places it in the visible corner, which in a small window can overlap a node, and then undo re-arranges the flow
        w.graph.nodes["hsv"].set_param("s", [10, 20])
        w._commit()
        w.undo()                                                     # First go back to "before the parameter change"
        self.assertEqual(len(w.graph.nodes), n0 + 1)
        self.assertNotEqual(w.graph.nodes["hsv"].params["s"], [10, 20])
        w.undo()                                                     # Then go back to "before the node was added"
        self.assertEqual(len(w.graph.nodes), n0)
        w.redo(); w.redo()
        self.assertEqual(len(w.graph.nodes), n0 + 1)
        self.assertEqual(w.graph.nodes["hsv"].params["s"], [10, 20])

    def test_continuous_param_edits_become_one_undo_step(self):
        w = self.win
        steps0 = len(w.history._states)
        for v in (10, 20, 30, 40, 50):                               # Simulate dragging the slider
            w.graph.nodes["cnt"].set_param("min_area", v * 100)
            w._commit_soon()
        self.assertEqual(len(w.history._states), steps0)             # Not stopped yet, so nothing is stored
        w._commit()                                                  # Stopped
        self.assertEqual(len(w.history._states), steps0 + 1)
        w.undo()
        self.assertEqual(w.graph.nodes["cnt"].params["min_area"], 1500)

    def test_node_move_is_undoable(self):
        w = self.win
        before = tuple(w.graph.nodes["blur"].pos)
        w.graph.nodes["blur"].pos = (before[0] + 200, before[1] + 80)
        w.canvas.nodes_moved.emit()
        w._commit()
        w.undo()
        self.assertEqual(tuple(w.graph.nodes["blur"].pos), before)

    def test_undo_restores_deleted_node_with_edges(self):
        self.select("morph")
        self.win.canvas.delete_selected()
        self.assertNotIn("morph", self.win.graph.nodes)
        self.win.undo()
        self.assertIn("morph", self.win.graph.nodes)
        self.assertIn(("hsv", 0, "morph", 0), self.win.graph.edges)

    def test_duplicate_copies_params(self):
        self.select("cnt")
        before = len(self.win.graph.nodes)
        self.win.canvas.duplicate_selected()
        self.assertEqual(len(self.win.graph.nodes), before + 1)
        new = [n for n in self.win.graph.nodes.values() if n.id.startswith("node_")][0]
        self.assertEqual(new.TYPE, "contours")
        self.assertEqual(new.params["min_area"], 1500)

    def test_every_template_builds_and_has_valid_edges(self):
        from seelab.core.templates import TEMPLATES
        for title, _tip, fn in TEMPLATES:
            with self.subTest(template=title):
                g = fn()
                self.assertTrue(g.nodes and g.edges)
                for n in g.nodes.values():
                    if n.TYPE == "file" and n.params["path"]:           # The empty path is intentional (the "your own video" example: a file dialog opens on load)
                        self.assertTrue(os.path.isfile(n.params["path"]), n.params["path"])

    def test_template_without_hardware_runs_end_to_end(self):
        """Color filter example: after loading it runs by itself and gives a result without errors."""
        self.win.load_template(1)
        run_once(self.win)
        self.assertTrue(all(not e for e in self.win.last.errors.values()), self.win.last.errors)

    def test_dirty_marker_and_reset_defaults(self):
        self.assertFalse(self.win.is_dirty())
        self.win.graph.nodes["cnt"].set_param("min_area", 77)
        self.assertTrue(self.win.is_dirty())
        self.win._update_title()
        self.assertTrue(self.win.windowTitle().endswith("*"))
        self.select("cnt")
        self.win.panel._reset(self.win.graph.nodes["cnt"])
        self.assertNotEqual(self.win.graph.nodes["cnt"].params["min_area"], 77)

    def test_preview_zoom_keeps_point_under_cursor_and_reports_pixel(self):
        from PyQt6.QtCore import QPoint, QPointF
        pv = self.win.preview
        img = np.zeros((100, 200, 3), np.uint8)
        img[40:60, 80:120] = (10, 20, 200)                   # A red block in the center
        pv.set_image(img)
        pv.repaint()                                          # _target (the rectangle of the image inside the window) is only computed when drawing
        app.processEvents()
        texts = []
        pv.hover_info.connect(texts.append)
        pv._emit_hover(pv._target.center())
        self.assertIn("BGR 10,20,200", texts[-1])
        self.assertIn("HSV", texts[-1])
        cursor = pv._target.center() + QPoint(40, 10)
        before = pv._to_image(cursor)
        from PyQt6.QtGui import QWheelEvent
        from PyQt6.QtCore import Qt
        ev = QWheelEvent(QPointF(cursor), QPointF(cursor), QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton,
                         Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        pv.wheelEvent(ev)
        pv.repaint()
        self.assertGreater(pv._zoom, 1.0)
        after = pv._to_image(cursor)
        self.assertLessEqual(abs(after[0] - before[0]) + abs(after[1] - before[1]), 2)    # After zooming the same pixel is still under the cursor
        pv.reset_view()
        self.assertEqual(pv._zoom, 1.0)

    def test_status_bar_shows_errors_and_fps(self):
        self.win.graph.nodes["src"].set_param("path", os.path.join(tempfile.gettempdir(), "不存在.png"))
        run_once(self.win)
        self.assertIn("出錯", self.win.lbl_err.text())
        self.assertIn("ms", self.win.lbl_run.text())


if __name__ == "__main__":
    unittest.main()
