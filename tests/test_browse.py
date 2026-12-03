"""Folder browsing tests: manual image index and the previous / next actions.
Run: python -m unittest tests.test_browse -v
"""
import os
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TMP = tempfile.mkdtemp(prefix="seelab_browse_")
try:
    from tests import _env
except ImportError:                                       # run as `python -m unittest discover -s tests`
    import _env
_env.isolate_home(os.path.join(TMP, "home"))
from seelab import bootstrap                              # noqa: E402
from seelab.core import Graph, NODE_TYPES                  # noqa: E402

bootstrap.init()
FOLDER = os.path.join(TMP, "set")
os.makedirs(FOLDER, exist_ok=True)
for i, v in enumerate((30, 90, 150, 210), 1):
    cv2.imencode(".png", np.full((20, 30, 3), v, np.uint8))[1].tofile(os.path.join(FOLDER, f"img{i}.png"))


def level(frame):
    return int(frame.mean())


class FolderSourceTest(unittest.TestCase):
    def test_manual_index_shows_exactly_that_image_and_keeps_it(self):
        n = NODE_TYPES["folder"]("f", {"path": FOLDER, "auto": False, "index": 3})
        shown = {level(n.process([])) for _ in range(40)}               # 40 frames: auto-advance would have moved on
        self.assertEqual(shown, {150})
        self.assertIn("3/4", n.info["text"])
        n.set_param("index", 99)                                          # beyond the end is clamped to the last image
        self.assertEqual(level(n.process([])), 210)

    def test_auto_mode_still_cycles(self):
        n = NODE_TYPES["folder"]("f", {"path": FOLDER, "every": 1})
        seq = [level(n.process([])) for _ in range(5)]
        self.assertEqual(seq, [30, 90, 150, 210, 30])
        self.assertEqual(n.count(), 4)


class BrowseUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def make(self, with_folder=True):
        from seelab.ui.main_window import MainWindow
        g = Graph()
        if with_folder:
            g.add_node("folder", "f", {"path": FOLDER})
        g.add_node("cvtcolor", "gray", {"to": "gray"}, (300, 0))
        if with_folder:
            g.connect("f", "gray")
        w = MainWindow(g)
        w.ask_to_save = False
        w.autosave_dir = os.path.join(TMP, "auto")
        w.show()
        return w

    def settle(self, w):
        w.runner.wait()
        for _ in range(5):
            self.app.processEvents()
            time.sleep(0.01)

    def test_next_and_previous_move_one_image_and_wrap(self):
        w = self.make()
        seen = []
        for delta in (1, 1, 1, 1, -1):
            w.browse_folder(delta)
            self.settle(w)
            seen.append(int(w.graph.nodes["f"].params["index"]))
        # first call runs once (index 1), then moves +1: 2, 3, 4, wraps to 1, then back to 4
        self.assertEqual(seen, [2, 3, 4, 1, 4])
        self.assertFalse(w.graph.nodes["f"].params["auto"])
        self.assertEqual(level(w.last.outputs["f"][0]), 210)             # the preview source shows image 4
        w.close()

    def test_shortcuts_and_missing_source_message(self):
        from PyQt6.QtGui import QAction
        w = self.make(with_folder=False)
        acts = {a.shortcut().toString(): a for a in w.findChildren(QAction) if a.shortcut().toString() in ("[", "]")}
        self.assertEqual(sorted(acts), ["[", "]"])
        acts["]"].trigger()
        self.assertIn("圖片資料夾", w.statusBar().currentMessage())
        w.close()


if __name__ == "__main__":
    unittest.main()
