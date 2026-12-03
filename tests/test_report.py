"""Experiment report tests: parameter rows, formats, languages, batch record and the GUI export action.
Run: python -m unittest tests.test_report -v
"""
import csv
import io
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TMP = tempfile.mkdtemp(prefix="seelab_report_")
try:
    from tests import _env
except ImportError:                                       # run as `python -m unittest discover -s tests`
    import _env
_env.isolate_home(os.path.join(TMP, "home"))
import batch                                              # noqa: E402
from seelab import bootstrap                              # noqa: E402
from seelab.core import Graph, i18n, report               # noqa: E402
from seelab.core import node as node_mod                  # noqa: E402

bootstrap.init()
i18n.set_lang("zh")
node_mod.NAME_MODE = "zh"


def png(name="a.png", v=120):
    p = os.path.join(TMP, name)
    cv2.imencode(".png", np.full((60, 80, 3), v, np.uint8))[1].tofile(p)
    return p


def sample_graph():
    g = Graph()
    g.add_node("file", "src", {"path": png()}, (0, 0))
    g.add_node("hsv", "hsv", {"h": [170, 10]}, (300, 0))           # one changed parameter (the hue range wraps around)
    g.add_node("template", "tpl", pos=(600, 0))
    g.nodes["tpl"].set_param("template", report_blob())                # an embedded image parameter
    g.add_node("canny", "edge", pos=(900, 0))
    g.nodes["edge"].bypass = True
    g.connect("src", "hsv"); g.connect("src", "tpl"); g.connect("src", "edge")
    return g


def report_blob():
    import base64
    ok, buf = cv2.imencode(".png", np.full((48, 64, 3), 200, np.uint8))
    return base64.b64encode(buf.tobytes()).decode()


class ReportDataTest(unittest.TestCase):
    def test_rows_changed_flags_blob_and_bypass(self):
        g = sample_graph()
        rep = report.build_report(g)
        nodes = {n["id"]: n for n in rep["nodes"]}
        h = next(r for r in nodes["hsv"]["params"] if r["key"] == "h")
        self.assertTrue(h["changed"])
        self.assertEqual(h["value"], "[170, 10]")
        loop = next(r for r in nodes["src"]["params"] if r["key"] == "loop")
        self.assertFalse(loop["changed"])                          # untouched parameters are not flagged
        blob = next(r for r in nodes["tpl"]["params"] if r["kind"] == "blob")
        self.assertEqual(blob["value"], "<embedded image 64x48>")  # an image is summarized, never dumped as base64
        self.assertTrue(nodes["edge"]["bypass"])
        self.assertEqual(rep["changed_parameters"], sum(r["changed"] for n in rep["nodes"] for r in n["params"]))
        self.assertEqual([n["id"] for n in rep["nodes"]][0], "src")        # topological order: sources first
        self.assertEqual(len(rep["edges"]), 3)

    def test_environment_lists_versions_that_matter(self):
        env = report.environment_info()
        self.assertEqual(env["seelab"], __import__("seelab").__version__)
        self.assertEqual(env["opencv"], cv2.__version__)
        self.assertIn("numpy", env["packages"])
        self.assertTrue(env["python"].startswith("3."))

    def test_last_run_timings_included_when_given(self):
        g = sample_graph()
        last = {"ms": {"src": 1.5, "hsv": 3.0}, "infos": {"hsv": {"text": "hit 5%"}}, "errors": {"tpl": "boom"}}
        rep = report.build_report(g, last)
        by = {n["id"]: n for n in rep["nodes"]}
        self.assertEqual(by["hsv"]["last_run"], {"ms": 3.0, "text": "hit 5%", "error": ""})
        self.assertEqual(by["tpl"]["last_run"]["error"], "boom")
        self.assertEqual(rep["total_run_ms"], 4.5)
        self.assertIsNone(report.build_report(g)["total_run_ms"])
        self.assertNotIn("last_run", report.build_report(g)["nodes"][0])

    def test_json_contains_runnable_project(self):
        g = sample_graph()
        rep = json.loads(report.to_json(report.build_report(g)))
        g2 = Graph.from_dict(rep["flow"])                         # the report can be turned back into the same flow
        self.assertEqual({i: n.params for i, n in g2.nodes.items()}, {i: n.params for i, n in g.nodes.items()})
        self.assertEqual(g2.edges, g.edges)
        self.assertTrue(g2.nodes["edge"].bypass)

    def test_csv_has_one_row_per_parameter_and_parses(self):
        g = sample_graph()
        text = report.to_csv(report.build_report(g))
        rows = list(csv.DictReader(io.StringIO(text)))
        expected = sum(max(len(n.PARAMS), 1) for n in g.nodes.values())
        self.assertEqual(len(rows), expected)
        hrow = next(r for r in rows if r["node_id"] == "hsv" and r["param_key"] == "h")
        self.assertEqual((hrow["value"], hrow["changed"]), ("[170, 10]", "True"))
        self.assertEqual(next(r for r in rows if r["node_id"] == "edge")["disabled"], "True")

    def test_markdown_structure_marks_and_preview_reference(self):
        g = sample_graph()
        md = report.to_markdown(report.build_report(g, {"ms": {"src": 1.0}, "infos": {}, "errors": {}}), "r_preview.png")
        for needle in ("# SeeLab 實驗報告", "## 環境", "## 連線", "## 節點與參數", "![預覽](r_preview.png)", "✱", "`h`", "**[170, 10]**", "已停用"):
            self.assertIn(needle, md)
        self.assertIn("src (檔案來源) · 影像 → hsv (HSV 色彩篩選) · 影像", md)

    def test_report_follows_ui_language(self):
        g = sample_graph()
        try:
            i18n.set_lang("en")
            node_mod.NAME_MODE = "en"
            rep = report.build_report(g)
            md = report.to_markdown(rep)
            self.assertIn("# SeeLab experiment report", md)
            self.assertIn("## Environment", md)
            self.assertIn("File source (image / video)", md)
            self.assertEqual(rep["language"], "en")
            import re
            self.assertIsNone(re.search(r"[㐀-鿿]", md.replace("\\", "")), "no Chinese expected in the English report")
        finally:
            i18n.set_lang("zh")
            node_mod.NAME_MODE = "zh"

    def test_write_report_by_extension_and_preview(self):
        g = sample_graph()
        saved = []
        for ext in (".md", ".csv", ".json"):
            p = os.path.join(TMP, "out", f"r{ext}")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            report.write_report(p, g, None, (lambda q: (saved.append(q), open(q, "wb").write(b"x"))) if ext == ".md" else None, "demo.seelab.json")
            self.assertGreater(os.path.getsize(p), 100)
        self.assertEqual([os.path.basename(s) for s in saved], ["r_preview.png"])
        self.assertTrue(open(os.path.join(TMP, "out", "r.csv"), "rb").read().startswith(b"\xef\xbb\xbf"))   # BOM so Excel reads UTF-8
        self.assertEqual(json.load(open(os.path.join(TMP, "out", "r.json"), encoding="utf-8"))["project"], "demo.seelab.json")


class BatchRecordTest(unittest.TestCase):
    def test_batch_writes_experiment_files_with_run_info(self):
        d = os.path.join(TMP, "imgs"); os.makedirs(d, exist_ok=True)
        for i in range(2):
            png(os.path.join("imgs", f"i{i}.png"), 60 * (i + 1))
        g = Graph()
        g.add_node("file", "src", {"path": os.path.join(d, "i0.png")})
        g.add_node("threshold", "th", {"method": "binary_inv"})
        g.connect("src", "th")
        proj = os.path.join(TMP, "b.seelab.json"); g.save(proj)
        out = os.path.join(TMP, "bout")
        self.assertEqual(batch.main([proj, "--input", d, "--out", out]), 0)
        exp = json.load(open(os.path.join(out, "experiment.json"), encoding="utf-8"))
        self.assertEqual(exp["batch"]["inputs"], 2)
        self.assertEqual(exp["batch"]["summary"]["processed"], 2)
        self.assertEqual(exp["project"], "b.seelab.json")
        self.assertIn("th", [n["id"] for n in exp["nodes"]])
        self.assertTrue(os.path.isfile(os.path.join(out, "experiment.md")))

    def test_sweep_records_the_sweep_spec_and_rows(self):
        d = os.path.join(TMP, "imgs"); os.makedirs(d, exist_ok=True)
        png(os.path.join("imgs", "s.png"), 100)
        g = Graph()
        g.add_node("file", "src", {"path": os.path.join(d, "s.png")})
        g.add_node("threshold", "th")
        g.connect("src", "th")
        proj = os.path.join(TMP, "s.seelab.json"); g.save(proj)
        out = os.path.join(TMP, "sout")
        self.assertEqual(batch.main([proj, "--input", os.path.join(d, "s.png"), "--out", out, "--sweep", "th.thresh=50,150"]), 0)
        exp = json.load(open(os.path.join(out, "experiment.json"), encoding="utf-8"))
        self.assertEqual(exp["batch"]["sweep"], "th.thresh=50,150")
        self.assertEqual([r["thresh"] for r in exp["batch"]["sweep_rows"]], ["50", "150"])


class GuiExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def make(self):
        from seelab.ui.main_window import MainWindow
        w = MainWindow(sample_graph())
        w.ask_to_save = False
        w.autosave_dir = os.path.join(TMP, "auto")
        w.show()
        return w

    def test_export_action_writes_markdown_with_preview_and_last_run(self):
        from PyQt6.QtWidgets import QFileDialog
        w = self.make()
        w.step(); w.runner.wait(); self.app.processEvents()
        path = os.path.join(TMP, "gui_report.md")
        orig = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (path, ""))
        try:
            w.export_flow_report()
        finally:
            QFileDialog.getSaveFileName = orig
        md = open(path, encoding="utf-8").read()
        self.assertIn("上次執行", md)                                # timings of the run that just happened
        self.assertIn("gui_report_preview.png", md)
        self.assertTrue(os.path.isfile(os.path.join(TMP, "gui_report_preview.png")))
        w.close()

    def test_empty_flow_shows_message_instead_of_writing(self):
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        w = self.make()
        w.set_graph(Graph())
        shown = []
        o1, o2 = QMessageBox.information, QFileDialog.getSaveFileName
        QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
        QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("dialog must not open")))
        try:
            w.export_flow_report()
        finally:
            QMessageBox.information, QFileDialog.getSaveFileName = o1, o2
        self.assertEqual(len(shown), 1)
        w.close()

    def test_menu_entry_and_shortcut(self):
        from PyQt6.QtGui import QAction
        w = self.make()
        acts = {a.text(): a.shortcut().toString() for a in w.findChildren(QAction) if "Markdown" in a.text()}
        self.assertEqual(list(acts.values()), ["Ctrl+Shift+E"])
        w.close()


class ReportDiffTest(unittest.TestCase):
    def test_identical_reports_have_no_differences(self):
        a = report.build_report(sample_graph())
        d = report.diff_reports(a, json.loads(report.to_json(a)))
        self.assertEqual((d["params"], d["nodes_only_in_a"], d["nodes_only_in_b"], d["edges_only_in_a"], d["edges_only_in_b"], d["packages"]), ([], [], [], [], [], []))
        self.assertIn("完全相同", report.diff_to_markdown(d))

    def test_changed_parameter_node_disable_and_edge_are_found(self):
        g1, g2 = sample_graph(), sample_graph()
        g2.nodes["hsv"].set_param("h", [0, 20])
        g2.nodes["edge"].bypass = False
        g2.add_node("blur", "extra", pos=(1200, 0))
        g2.connect("edge", "extra")
        d = report.diff_reports(report.build_report(g1), report.build_report(g2))
        self.assertEqual([(r["node"], r["key"]) for r in d["params"]], [("hsv", "h")])
        self.assertEqual(d["params"][0]["a"], "[170, 10]")
        self.assertEqual(d["params"][0]["b"], "[0, 20]")
        self.assertEqual(d["disabled"], [{"node": "edge", "a": True, "b": False}])
        self.assertEqual(d["nodes_only_in_b"], ["extra"])
        self.assertEqual(len(d["edges_only_in_b"]), 1)
        md = report.diff_to_markdown(d, "run1", "run2")
        self.assertIn("run1", md)
        self.assertIn("`h`", md)

    def test_software_version_difference_is_listed(self):
        a = report.build_report(sample_graph())
        b = json.loads(report.to_json(a))
        b["environment"]["opencv"] = "0.0.1"
        d = report.diff_reports(a, b)
        self.assertEqual([p["name"] for p in d["packages"]], ["opencv"])

    def test_compare_tool_runs_on_batch_records(self):
        import subprocess
        files = []
        for i, thr in enumerate((50, 150)):
            g = Graph()
            g.add_node("file", "src", {"path": png()}, (0, 0))
            g.add_node("threshold", "th", {"thresh": thr}, (300, 0))
            g.connect("src", "th")
            out = os.path.join(TMP, f"cmp{i}")
            batch.write_experiment(g, out, {"project": "x"})
            files.append(os.path.join(out, "experiment.json"))
        root = os.path.join(os.path.dirname(__file__), "..")
        r = subprocess.run([sys.executable, os.path.join(root, "tools", "compare_reports.py"), *files], capture_output=True, text=True, encoding="utf-8", cwd=root)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("thresh", r.stdout)


if __name__ == "__main__":
    unittest.main()
