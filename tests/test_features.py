"""Second round of feature tests: node disabling, source freezing, video seeking, result export, batch run, UI drag and drop and before / after comparison.
Run: python -m unittest tests.test_features -v
"""
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import batch                                                      # noqa: E402
from seelab.core import Graph, NODE_TYPES                      # noqa: E402
from seelab.core.export import boxes_csv, node_results         # noqa: E402

TMP = tempfile.mkdtemp(prefix="seelab_feat_")


def write_png(path, value, size=(60, 80)):
    cv2.imencode(".png", np.full((*size, 3), value, np.uint8))[1].tofile(path)
    return path


def write_video(path, frames=12):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 60))
    for i in range(frames):
        w.write(np.full((60, 80, 3), i * 20, np.uint8))
    w.release()
    return path


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.readlines()


def chain(src_path):
    g = Graph()
    g.add_node("file", "src", {"path": src_path})
    g.add_node("invert", "inv")
    g.add_node("cvtcolor", "gray", {"to": "gray"})
    g.connect("src", "inv"); g.connect("inv", "gray")
    return g


class BypassTest(unittest.TestCase):
    def test_bypassed_node_passes_image_through(self):
        p = write_png(os.path.join(TMP, "a.png"), 100)
        g = chain(p)
        g.nodes["inv"].bypass = True
        out = g.run()
        self.assertEqual(int(out["inv"][0].mean()), 100)               # Not inverted
        self.assertEqual(g.timings.get("inv"), None)                    # No time without a run
        g.nodes["inv"].bypass = False
        self.assertEqual(int(g.run()["inv"][0].mean()), 155)

    def test_bypass_saved_and_loaded_and_absent_when_false(self):
        g = chain(write_png(os.path.join(TMP, "a.png"), 10))
        self.assertNotIn("bypass", g.to_dict()["nodes"][1])
        g.nodes["inv"].bypass = True
        g2 = Graph.from_dict(json.loads(json.dumps(g.to_dict())))
        self.assertTrue(g2.nodes["inv"].bypass)
        self.assertFalse(g2.nodes["src"].bypass)

    def test_bypass_non_image_output_gives_none(self):
        g = Graph()
        g.add_node("file", "src", {"path": write_png(os.path.join(TMP, "a.png"), 10)})
        g.add_node("contours", "cnt")
        g.add_node("hsv", "hsv")
        g.connect("src", "hsv"); g.connect("hsv", "cnt")
        g.nodes["cnt"].bypass = True
        out = g.run()
        self.assertIsNone(out["cnt"][1])                                # A boxes output has no substitute value
        self.assertEqual(g.nodes["cnt"].error, "")


class SelfCheckTest(unittest.TestCase):
    def test_report_covers_every_node_and_has_no_failures(self):
        from seelab import selfcheck
        out = os.path.join(TMP, "selfcheck.txt")
        rc = selfcheck.run(out)
        with open(out, encoding="utf-8") as f:
            lines = f.read().strip().splitlines()
        rows = [ln for ln in lines[4:] if ln.startswith(("OK ", "略過", "缺套件", "缺模型", "失敗"))]     # If a failure message wraps, the continuation line is not counted as a node
        self.assertEqual(len(rows), len(NODE_TYPES), "；".join(r[:60] for r in rows if not r.startswith(("OK", "略過", "缺套件", "缺模型"))))
        bad = [r for r in rows if r.startswith("失敗")]
        try:                                                            # The system Python has an old Ultralytics 8.0.x that does not support SAM 2 and YOLO-World; an environment limitation
            import ultralytics
            old = tuple(int(x) for x in ultralytics.__version__.split(".")[:2]) < (8, 3)
        except Exception:  # noqa: BLE001
            old = False
        if old:
            bad = [r for r in bad if not any(f" {t} " in r for t in ("sam", "yoloworld"))]
        self.assertEqual(bad, [], "自我檢查有節點失敗")


class HistoryTest(unittest.TestCase):
    def test_commit_undo_redo_and_branching(self):
        from seelab.ui.history import History
        h = History("a")
        self.assertFalse(h.commit("a"))                       # Nothing is stored when nothing changed
        h.commit("b"); h.commit("c")
        self.assertEqual((h.undo(), h.undo(), h.undo()), ("b", "a", None))
        self.assertEqual(h.redo(), "b")
        h.commit("x")                                         # A new action in the middle: c is discarded
        self.assertFalse(h.can_redo())
        self.assertEqual(h.undo(), "b")

    def test_limit_drops_oldest(self):
        from seelab.ui.history import History
        h = History("0", limit=3)
        for i in "123":
            h.commit(i)
        self.assertEqual([h.undo(), h.undo(), h.undo()], ["2", "1", None])      # The oldest "0" has been dropped


class RunnerSpeedTest(unittest.TestCase):
    def test_fps_cap_and_unlimited(self):
        import time
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from seelab.runtime.runner import GraphRunner
        g = chain(write_png(os.path.join(TMP, "fps.png"), 20))

        def count(cap, secs=0.6):
            r = GraphRunner(g)
            r.target_fps = cap
            n = []
            r.finished_frame.connect(lambda _res: n.append(1))
            r.start_run()
            t = time.time()
            while time.time() - t < secs:
                app.processEvents(); time.sleep(0.005)
            r.stop_run()
            return len(n)
        slow, fast = count(10), count(0)
        self.assertLessEqual(slow, 10)                         # At 10 FPS, 0.6 s gives at most about 6 to 7 frames
        self.assertGreater(fast, slow * 3)                     # Unlimited is much faster


class FreezeAndSeekTest(unittest.TestCase):
    def test_freeze_reuses_last_source_frame(self):
        v = write_video(os.path.join(TMP, "v.mp4"))
        g = chain(v)
        first = int(g.run()["src"][0].mean())
        g.freeze_sources = True
        frozen = {int(g.run()["src"][0].mean()) for _ in range(4)}
        self.assertEqual(frozen, {first})                               # After freezing it stays the same frame
        g.freeze_sources = False
        later = [int(g.run()["src"][0].mean()) for _ in range(3)]
        self.assertNotIn(first, later)                                  # After unfreezing it keeps playing
        g.close_all()

    def test_video_seek_and_frame_info(self):
        v = write_video(os.path.join(TMP, "v2.mp4"))
        n = NODE_TYPES["file"]("f", {"path": v})
        n.process([])
        self.assertIn("第 0 /", n.info["text"])
        n.set_param("start", 8)
        frame = n.process([])
        self.assertGreater(int(frame.mean()), 120)                      # Brightness of frame 8 is about 160
        self.assertIn("第 8 /", n.info["text"])
        n.process([])
        self.assertIn("第 9 /", n.info["text"])                         # When start is not changed again, it does not jump back on every frame
        n.close()


class ExportTest(unittest.TestCase):
    def test_node_results_boxes_contours_and_images(self):
        g = Graph()
        g.add_node("file", "src", {"path": write_png(os.path.join(TMP, "b.png"), 0)})
        g.add_node("threshold", "th")
        g.add_node("contours", "cnt")
        g.connect("src", "th"); g.connect("th", "cnt")
        img = np.zeros((100, 100, 3), np.uint8)
        cv2.rectangle(img, (20, 20), (60, 70), (255, 255, 255), -1)
        cnt = NODE_TYPES["contours"]("c", {"min_area": 10})
        mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        res = node_results(cnt, cnt.process([mask, img]))
        self.assertEqual(res["type"], "contours")
        self.assertEqual(res["outputs"]["標註影像"], {"image": [100, 100, 3]})
        boxes = res["outputs"]["框"]
        self.assertEqual(len(boxes), 1)
        self.assertEqual((boxes[0]["x"], boxes[0]["y"]), (20, 20))
        json.dumps(res)                                                 # It must be writable as JSON directly (no numpy types left)

    def test_boxes_csv(self):
        text = boxes_csv([(1, 2, 3, 4, 0.5, "cup"), (5, 6, 7, 8, 1.0, "")])
        lines = text.strip().split("\n")
        self.assertEqual(lines[0], "x,y,w,h,score,label")
        self.assertEqual(lines[1], "1,2,3,4,0.5000,cup")


class BatchTest(unittest.TestCase):
    def test_folder_of_images_writes_results_and_images(self):
        d = os.path.join(TMP, "imgs"); os.makedirs(d, exist_ok=True)
        for i, v in enumerate((30, 90, 150)):
            write_png(os.path.join(d, f"圖{i}.png"), v)                 # A Chinese file name
        proj = os.path.join(TMP, "p.seelab.json")
        chain(os.path.join(d, "圖0.png")).save(proj)
        out = os.path.join(TMP, "out1")
        rc = batch.main([proj, "--input", d, "--out", out, "--save-images"])
        self.assertEqual(rc, 0)
        rows = [json.loads(x) for x in read_lines(os.path.join(out, "results.jsonl"))]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["nodes"] and not r["errors"] for r in rows))
        self.assertEqual(sorted(os.listdir(os.path.join(out, "images"))), ["圖0__gray.png", "圖1__gray.png", "圖2__gray.png"])
        # Invert then convert to gray: frame 0 is 255-30=225
        img = cv2.imdecode(np.fromfile(os.path.join(out, "images", "圖0__gray.png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(int(img.mean()), 225)

    def test_state_is_reset_between_images_but_not_within_video(self):
        """Stateful nodes such as trackers: they must reset between different images (really happened: the track of the previous image made the detection count of the next one drop to zero)."""
        d = os.path.join(TMP, "imgs2"); os.makedirs(d, exist_ok=True)
        for i in range(3):
            write_png(os.path.join(d, f"s{i}.png"), 40 * i)
        g = chain(os.path.join(d, "s0.png"))
        closes = []
        g.nodes["inv"].close = lambda: closes.append(1)
        batch.run_batch(g, batch.list_inputs(d), os.path.join(TMP, "out4"), "src", ["gray"])
        self.assertEqual(len(closes), 3 + 1)                            # Once per frame + close_all at the end
        v = write_video(os.path.join(TMP, "sv.mp4"), frames=6)
        g2 = chain(v)
        closes2 = []
        g2.nodes["inv"].close = lambda: closes2.append(1)
        batch.run_batch(g2, [v], os.path.join(TMP, "out5"), "src", ["gray"])
        self.assertEqual(len(closes2), 1)                               # For video, close_all is called only once at the end

    def test_video_stops_at_end_and_honours_max_frames(self):
        v = write_video(os.path.join(TMP, "bv.mp4"), frames=9)
        proj = os.path.join(TMP, "pv.seelab.json")
        chain(v).save(proj)
        out = os.path.join(TMP, "out2")
        self.assertEqual(batch.main([proj, "--input", v, "--out", out]), 0)
        self.assertEqual(len(read_lines(os.path.join(out, "results.jsonl"))), 9)
        out3 = os.path.join(TMP, "out3")
        batch.main([proj, "--input", v, "--out", out3, "--max-frames", "4"])
        self.assertEqual(len(read_lines(os.path.join(out3, "results.jsonl"))), 4)

    def test_sweep_threshold_changes_contour_count_and_writes_csv(self):
        import csv
        d = os.path.join(TMP, "sw"); os.makedirs(d, exist_ok=True)
        img = np.full((120, 160, 3), 255, np.uint8)
        for i, v in enumerate((20, 90, 160)):                         # Three squares of different gray levels; different thresholds cut out different counts
            cv2.rectangle(img, (10 + 50 * i, 20), (45 + 50 * i, 90), (v, v, v), -1)
        cv2.imencode(".png", img)[1].tofile(os.path.join(d, "x.png"))
        g = Graph()
        g.add_node("file", "src", {"path": os.path.join(d, "x.png")})
        g.add_node("threshold", "th", {"method": "binary_inv"})
        g.add_node("contours", "cnt", {"min_area": 100})
        g.connect("src", "th"); g.connect("th", "cnt"); g.connect("src", "cnt", 1)
        proj = os.path.join(TMP, "sw.seelab.json"); g.save(proj)
        out = os.path.join(TMP, "out_sw")
        rc = batch.main([proj, "--input", d, "--out", out, "--sweep", "th.thresh=50,120,200"])
        self.assertEqual(rc, 0)
        with open(os.path.join(out, "sweep.csv"), encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        counts = [float(r["cnt.mean_count"]) for r in rows]
        self.assertEqual([r["thresh"] for r in rows], ["50", "120", "200"])
        self.assertEqual(counts, [1.0, 2.0, 3.0])                     # The higher the threshold, the more squares are cut out

    def test_sweep_rejects_bad_spec_and_unknown_param(self):
        proj = os.path.join(TMP, "sw2.seelab.json")
        chain(os.path.join(TMP, "a.png")).save(proj)
        write_png(os.path.join(TMP, "a.png"), 10)
        self.assertEqual(batch.main([proj, "--input", TMP, "--sweep", "inv", "--out", os.path.join(TMP, "o")]), 2)
        self.assertEqual(batch.main([proj, "--input", TMP, "--sweep", "src.沒有這個=1,2", "--out", os.path.join(TMP, "o")]), 2)

    def test_bad_input_and_missing_source_return_error_codes(self):
        proj = os.path.join(TMP, "p2.seelab.json")
        chain(os.path.join(TMP, "a.png")).save(proj)
        self.assertEqual(batch.main([proj, "--input", os.path.join(TMP, "沒有這個資料夾")]), 2)
        g = Graph(); g.add_node("invert", "x"); g.save(os.path.join(TMP, "nosrc.seelab.json"))
        self.assertEqual(batch.main([os.path.join(TMP, "nosrc.seelab.json"), "--input", TMP]), 2)


class UiFeatureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        from seelab.ui.theme import GLOBAL_STYLE
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyleSheet(GLOBAL_STYLE)

    def setUp(self):
        from seelab.ui.main_window import MainWindow
        self.win = MainWindow(chain(write_png(os.path.join(TMP, "u.png"), 50)))
        self.win.ask_to_save = False
        self.win.autosave_dir = os.path.join(TMP, "auto_default")      # Do not write into the real autosave folder
        self.win.show()

    def tearDown(self):
        self.win.close()

    def run_once(self):
        self.win.step(); self.win.runner.wait(); self.app.processEvents()

    def select(self, nid):
        self.win.canvas._scene.clearSelection()
        self.win.canvas._items[nid].setSelected(True)
        self.app.processEvents()

    def test_manual_exposure_is_greyed_out_while_auto_exposure_is_on(self):
        from seelab.core.params import Param, is_enabled
        p = Param("x", "x", "int", 0, enabled_if="!auto")
        self.assertFalse(is_enabled(p, {"auto": True}))
        self.assertTrue(is_enabled(p, {"auto": False}))
        self.assertTrue(is_enabled(Param("y", "y", "int", 0, enabled_if="on"), {"on": True}))
        self.assertTrue(is_enabled(Param("z", "z", "int", 0), {}))      # no condition = always usable

        g = Graph(); g.add_node("camera", "cam")
        self.win.set_graph(g)
        self.select("cam")
        panel = self.win.panel
        spin, box = panel._ctrls["exposure"][1], panel._ctrls["auto_exposure"][0]
        self.assertTrue(box.isChecked())
        self.assertFalse(spin.isEnabled())
        self.assertFalse(panel._ctrls["exposure"][0].isEnabled())      # the label greys out with it
        box.setChecked(False)
        self.assertTrue(spin.isEnabled())
        box.setChecked(True)
        self.assertFalse(spin.isEnabled())
        self.assertEqual(g.nodes["cam"].params["exposure"], -6)         # greying out never changes the stored value

    def test_about_text_carries_what_a_bug_report_needs(self):
        import cv2
        from seelab import __version__
        from seelab.core.node import NODE_TYPES
        text = self.win.about_text()
        for part in (f"SeeLab {__version__}", cv2.__version__, "PyQt", str(len(NODE_TYPES)), "GPL-3.0-or-later"):
            self.assertIn(part, text)

    def test_license_files_exist_and_the_exe_spec_ships_them(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        lic = open(os.path.join(root, "LICENSE"), encoding="utf-8").read()
        self.assertIn("GNU GENERAL PUBLIC LICENSE", lic)
        self.assertIn("Version 3, 29 June 2007", lic)
        self.assertGreater(len(lic), 35000)                                      # the full text, not a stub
        notices = open(os.path.join(root, "THIRD_PARTY_NOTICES.md"), encoding="utf-8").read()
        for name in ("PyQt6", "ultralytics", "AGPL-3.0", "opencv-contrib-python"):
            self.assertIn(name, notices)
        spec = open(os.path.join(root, "packaging", "SeeLab.spec"), encoding="utf-8").read()
        for needle in ('"LICENSE"', '"THIRD_PARTY_NOTICES.md"', '"PyQt6-Qt6"'):
            self.assertIn(needle, spec)

    def test_preview_says_why_there_is_no_image(self):
        g = Graph()
        g.add_node("file", "s", {"path": os.path.join(TMP, "no_such_file.png")}, (0, 0))
        g.add_node("canny", "c", pos=(250, 0))
        g.add_node("canny", "lonely", pos=(250, 150))
        g.connect("s", "c")
        self.win.set_graph(g)
        self.select("c")                                     # fed by a source that fails
        self.run_once()
        self.assertIn("上游節點", self.win.preview.caption)
        self.assertIn("檔案來源", self.win.preview.caption)
        self.select("s")                                     # the failing node itself
        self.assertIn("出錯了", self.win.preview.caption)
        self.select("lonely")                                # nothing connected
        self.assertIn("還沒連線", self.win.preview.caption)

    def test_preview_follows_an_output_that_appears_after_the_node_was_failing(self):
        """A node whose pack is missing shows only its input; once the pack is installed the preview must switch to the new output
        (it used to stay on the input, so the output looked missing and the compare button did nothing)."""
        import types
        from unittest import mock
        g = Graph()
        g.add_node("file", "s", {"path": write_png(os.path.join(TMP, "ocr_in.png"), 90)}, (0, 0))
        g.add_node("ocr", "o", pos=(250, 0))
        g.connect("s", "o")
        self.win.set_graph(g)
        self.select("o")
        with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": None}):    # None makes the import fail, like a missing pack
            self.run_once()
        labels = [self.win.view_combo.itemText(i) for i in range(self.win.view_combo.count())]
        self.assertEqual(labels, ["輸入：影像"])
        self.assertIn("擴充中心", self.win.preview.caption)                      # the reason is shown, not hidden
        fake = types.SimpleNamespace(RapidOCR=lambda: (lambda img: ([([[1, 1], [20, 1], [20, 9], [1, 9]], "hi", 0.9)], None)))
        with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": fake}):
            self.run_once()
        self.assertEqual(self.win.view_combo.currentText(), "輸出：標註影像")
        self.assertNotIn("擴充中心", self.win.preview.caption)
        self.win.btn_compare.setChecked(True)
        self.assertIn("左：輸入", self.win.preview.caption)

    def test_key_b_toggles_bypass_and_survives_undo(self):
        from PyQt6.QtCore import Qt
        from PyQt6.QtTest import QTest
        self.select("inv")
        QTest.keyClick(self.win.canvas, Qt.Key.Key_B)
        self.assertTrue(self.win.graph.nodes["inv"].bypass)
        self.assertEqual(self.win.canvas._items["inv"].opacity(), 0.5)
        self.run_once()
        self.assertEqual(int(self.win.last.outputs["inv"][0].mean()), 50)
        self.win.toolbox.add_requested.emit("equalize")             # After a structural change then undo, the disabled state must be kept
        self.win.undo()
        self.assertNotIn("node_1", self.win.graph.nodes)
        self.assertTrue(self.win.graph.nodes["inv"].bypass)
        self.win.undo()                                             # One more step back: even the disabling can be undone
        self.assertFalse(self.win.graph.nodes["inv"].bypass)

    def test_panel_checkbox_bypass(self):
        self.select("gray")
        self.win.panel._set_bypass(self.win.graph.nodes["gray"], True)
        self.assertTrue(self.win.graph.nodes["gray"].bypass)

    def test_freeze_button_controls_graph_and_resets_on_new_graph(self):
        self.win.btn_freeze.setChecked(True)
        self.assertTrue(self.win.graph.freeze_sources)
        self.win.set_graph(Graph())
        self.assertFalse(self.win.btn_freeze.isChecked())
        self.assertFalse(self.win.graph.freeze_sources)

    def test_compare_view_puts_input_left_output_right(self):
        from seelab.ui.main_window import side_by_side
        a, b = np.zeros((30, 40, 3), np.uint8), np.full((60, 80), 255, np.uint8)
        c = side_by_side(a, b)
        self.assertEqual(c.shape, (60, 80 + 6 + 80, 3))                  # The left image is scaled up to the height of the right one (width 40 -> 80)
        self.assertEqual(int(c[:, :80].mean()), 0)
        self.assertEqual(int(c[:, -80:].mean()), 255)
        self.select("inv")
        self.win.btn_compare.setChecked(True)
        self.run_once()
        self.assertIn("左：輸入", self.win.preview.caption)
        self.assertEqual(self.win.preview._raw.shape[1], 80 * 2 + 6)

    def test_drop_image_sets_file_source_and_runs(self):
        p = write_png(os.path.join(TMP, "dropped.png"), 200, size=(40, 40))
        self.win.handle_dropped_file(p)
        self.win.runner.wait(); self.app.processEvents()
        self.assertEqual(self.win.graph.nodes["src"].params["path"], p)
        self.assertEqual(self.win.last.outputs["src"][0].shape[:2], (40, 40))

    def test_open_media_menu_does_what_dropping_does(self):
        from unittest import mock
        p = write_png(os.path.join(TMP, "opened.png"), 90, size=(30, 50))
        with mock.patch("seelab.ui.main_window.QFileDialog.getOpenFileName", return_value=(p, "")):
            self.win.open_media()
        self.win.runner.wait(); self.app.processEvents()
        self.assertEqual(self.win.graph.nodes["src"].params["path"], os.path.normpath(p))
        self.assertEqual(self.win.last.outputs["src"][0].shape[:2], (30, 50))

    def test_open_media_cancel_changes_nothing(self):
        from unittest import mock
        before = self.win.graph.nodes["src"].params.get("path")
        with mock.patch("seelab.ui.main_window.QFileDialog.getOpenFileName", return_value=("", "")):
            self.win.open_media()
        self.assertEqual(self.win.graph.nodes["src"].params.get("path"), before)

    def test_window_fits_the_screen(self):
        avail = self.app.primaryScreen().availableGeometry()
        hint = self.win.minimumSizeHint()          # the offscreen test screen (800x600) is smaller than the window's own minimum
        self.assertLessEqual(self.win.width(), max(avail.width(), hint.width()))
        self.assertLessEqual(self.win.height(), max(avail.height(), hint.height()))

    def test_drop_model_fills_selected_node_param(self):
        g = Graph(); g.add_node("yolo", "y")
        self.win.set_graph(g)
        self.select("y")
        self.win.handle_dropped_file(os.path.join(TMP, "m.pt"))
        self.assertEqual(self.win.graph.nodes["y"].params["model"], os.path.join(TMP, "m.pt"))

    def test_drop_project_opens_it(self):
        proj = os.path.join(TMP, "drop.seelab.json")
        chain(os.path.join(TMP, "a.png")).save(proj)
        self.win.handle_dropped_file(proj)
        self.win.runner.wait(); self.app.processEvents()
        self.assertEqual(self.win.path, proj)

    def test_autosave_writes_only_when_dirty_and_loads_back(self):
        w = self.win
        w.autosave_dir = os.path.join(TMP, "auto")
        self.assertIsNone(w.autosave())                          # Nothing is written when nothing changed
        w.graph.nodes["inv"].bypass = True
        f = w.autosave()
        self.assertTrue(f and os.path.isfile(f))
        self.assertEqual(w.autosave_files(), [f])
        w.load_autosave(f)
        self.assertTrue(w.graph.nodes["inv"].bypass)
        self.assertIsNone(w.path)
        self.assertTrue(w.is_dirty())                            # What is loaded back counts as not yet saved
        w.ask_to_save = False
        w._remove_autosave()
        self.assertEqual(w.autosave_files(), [])

    def test_trend_collects_selected_node_count_and_ms(self):
        w = self.win
        w.set_graph(Graph())
        w.toolbox.add_requested.emit("file")
        w.graph.nodes["node_1"].set_param("path", write_png(os.path.join(TMP, "t.png"), 30))
        w.toolbox.add_requested.emit("threshold")
        w.toolbox.add_requested.emit("contours")                # A node that has a "count" (info["count"])
        w.graph.connect("node_1", "node_3", 1)
        for _ in range(3):
            self.run_once()
        self.assertEqual(w.selected.TYPE, "contours")
        self.assertEqual(len(w.trend.ms), 3)
        self.assertTrue(all(v is not None for v in w.trend.count))
        st = w.trend.stats(w.trend.ms)
        self.assertTrue(st[0] >= 0 and st[2] >= st[1] >= 0)
        w.canvas.select_node("node_1")                          # Changing the node clears it
        self.app.processEvents()
        self.assertEqual(len(w.trend.ms), 0)
        w.trend.repaint()                                       # Drawing must not raise an exception

    def test_every_wire_is_one_plain_curve_from_port_to_port(self):
        """Wires are plain curves (no routing around nodes, no merging): one start point and three control points, ending on the input port."""
        from seelab.core.templates import yolo_zone
        from seelab.ui.canvas import EdgeItem
        w = self.win
        w.set_graph(yolo_zone())
        w.canvas.rebuild()
        edges = [i for i in w.canvas._scene.items() if isinstance(i, EdgeItem)]
        self.assertTrue(edges)
        for e in edges:
            self.assertEqual(e.path().elementCount(), 4)
            self.assertAlmostEqual(e.path().currentPosition().x(), e.dst.in_ports[e.dport].center().x(), delta=0.5)
        w.canvas._items["det"].setPos(260, 400)                          # moving a node redraws its wires
        moved = next(e for e in edges if e.src.node.id == "det")
        self.assertAlmostEqual(moved.path().pointAtPercent(0).y(), moved.src.out_ports[moved.sport].center().y(), delta=0.5)

    def test_slow_node_label_turns_red(self):
        from seelab.ui import theme
        self.win.canvas.set_timings({"src": 5.0, "inv": 80.0, "gray": 5.0})
        red = self.win.canvas._items["inv"].ms_label.defaultTextColor().name().lower()
        grey = self.win.canvas._items["src"].ms_label.defaultTextColor().name().lower()
        self.assertEqual(red, theme.ERROR.lower())
        self.assertNotEqual(grey, red)


if __name__ == "__main__":
    unittest.main()
