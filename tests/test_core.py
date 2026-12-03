"""Core layer tests (no Qt and no camera needed). Run: python -m unittest discover -s tests -v

Structure:
    ParamTest / GraphTest / StatsTest / CatalogTest   infrastructure
    ContractTest      runs over every registered node and checks that the number and types of outputs match the declaration (new nodes are included automatically)
    FunctionalTest    correctness of key nodes (synthetic images with known answers)
    ModelTest         nodes that need model files; verified with the YOLOv8n already on the user's computer, skipped when the file is absent
"""
import importlib.util
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from samples.make_samples import make_cups, make_scene       # noqa: E402
from seelab.core import Graph, NODE_TYPES                 # noqa: E402
from seelab.core.catalog import CATEGORY_ORDER, missing_requirements, search    # noqa: E402
from seelab.core.demo import default_graph                # noqa: E402
from seelab.core.node import compatible                   # noqa: E402
from seelab.core.params import Param, normalize           # noqa: E402
from seelab.core.stats import hsv_mask, suggest_hsv_range  # noqa: E402

TMP = tempfile.gettempdir()
CUPS = make_cups(os.path.join(TMP, "seelab_cups.png"))
SCENE = make_scene(os.path.join(TMP, "seelab_scene.png"))


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def build(*specs, edges=()):
    """Quick graph builder: specs = (id, type, params); edges = (src, dst, dport[, sport])."""
    g = Graph()
    for nid, t, p in specs:
        g.add_node(t, nid, p)
    for e in edges:
        assert g.connect(*e), f"連線失敗 {e}"
    return g


def run_node(type_, params=None, inputs=None, frames=1):
    """Call process directly on a single node; returns (node, last output)."""
    n = NODE_TYPES[type_]("t", params)
    out = None
    for _ in range(frames):
        out = n.process(inputs)
    return n, out


class ParamTest(unittest.TestCase):
    def test_odd_and_clamp(self):
        p = Param("k", "k", "int", 5, 1, 31, odd=True)
        self.assertEqual(normalize(p, 4), 5)
        self.assertEqual(normalize(p, 99), 31)
        self.assertEqual(normalize(p, -3), 1)

    def test_range_wrap(self):
        w = Param("h", "h", "range", [0, 179], 0, 179, wrap=True)
        n = Param("s", "s", "range", [0, 255], 0, 255)
        self.assertEqual(normalize(w, [170, 10]), [170, 10])
        self.assertEqual(normalize(n, [200, 10]), [10, 200])

    def test_bad_choice(self):
        with self.assertRaises(ValueError):
            normalize(Param("m", "m", "choice", "a", choices=("a", "b")), "z")


class GraphTest(unittest.TestCase):
    def test_connect_rules(self):
        g = Graph()
        g.add_node("file", "a"); g.add_node("blur", "b"); g.add_node("hsv", "c")
        self.assertTrue(g.connect("a", "b"))
        self.assertTrue(g.connect("b", "c"))
        self.assertFalse(g.connect("c", "a"))        # A source node has no input port
        self.assertFalse(g.connect("b", "b"))
        g.add_node("blur", "d")
        self.assertTrue(g.connect("c", "d"))
        self.assertFalse(g.connect("d", "b"))        # Would form a cycle
        self.assertTrue(g.connect("a", "c"))         # Replaces the input of c
        self.assertEqual([e for e in g.edges if e[2] == "c"], [("a", 0, "c", 0)])

    def test_type_check(self):
        g = Graph()
        g.add_node("file", "a"); g.add_node("contours", "c"); g.add_node("hull", "h"); g.add_node("drawboxes", "d")
        g.connect("a", "c")
        self.assertFalse(g.connect("a", "h"))            # An image cannot connect to a contours input
        self.assertTrue(g.connect("c", "h", 0, 1))       # Contours output (port 1) -> convex hull
        self.assertFalse(g.connect("c", "d", 1, 0))      # Contours cannot connect to an image input (port 0)
        self.assertTrue(g.connect("c", "d", 1, 2))       # Boxes (port 2) -> boxes input of the box-drawing node (port 1)
        self.assertTrue(compatible("boxes", "any"))
        self.assertFalse(compatible("boxes", "points"))

    def test_remove_node_drops_edges(self):
        g = default_graph(CUPS)
        g.remove_node("gray")
        self.assertTrue(all("gray" not in (e[0], e[2]) for e in g.edges))

    def test_roundtrip(self):
        g = build(("s", "file", {"path": CUPS}), ("h", "hsv", {"h": [170, 8]}), ("c", "contours", {}),
                  edges=[("s", "h", 0), ("h", "c", 0), ("s", "c", 1)])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.json")
            g.save(path)
            g2 = Graph.load(path)
        self.assertEqual(g.to_dict(), g2.to_dict())
        self.assertEqual(g2.nodes["h"].params["h"], [170, 8])

    def test_error_does_not_stop_graph(self):
        g = default_graph("")                        # The file source has no file chosen
        g.nodes["src"].close()
        g.remove_node("src"); g.add_node("file", "src"); g.connect("src", "gray")
        out = g.run()
        self.assertIsNone(out["edge"][0])
        self.assertIn("尚未選擇檔案", g.nodes["src"].error)
        self.assertEqual(g.nodes["edge"].error, "")

    def test_timings_and_last_inputs(self):
        g = default_graph(CUPS)
        g.run()
        self.assertEqual(set(g.timings), {"src", "gray", "edge"})
        self.assertIsNotNone(g.last_inputs["edge"][0])

    def test_multi_output_routing(self):
        """Multi-output nodes: every output port connects independently."""
        g = build(("s", "file", {"path": SCENE}), ("sp", "split", {}), ("a", "blur", {}), ("b", "blur", {}),
                  edges=[("s", "sp", 0), ("sp", "a", 0, 0), ("sp", "b", 0, 2)])
        out = g.run()
        self.assertEqual(out["sp"][0].ndim, 2)
        self.assertEqual(len(out["sp"]), 3)
        self.assertFalse(np.array_equal(out["a"][0], out["b"][0]))


class StatsTest(unittest.TestCase):
    def test_suggest_wraps_for_red(self):
        hsv = cv2.cvtColor(imread(CUPS), cv2.COLOR_BGR2HSV)
        r = suggest_hsv_range(hsv[110:150, 270:310])
        lo, hi = r["h"]
        self.assertTrue(lo > hi or lo <= 175 <= hi, r)
        mask = hsv_mask(hsv, r["h"], r["s"], r["v"])
        self.assertGreater(mask[130, 290], 0)
        self.assertEqual(mask[340, 160], 0)

    def test_suggest_full_hue_when_spread(self):
        hsv = np.zeros((10, 180, 3), np.uint8)
        hsv[..., 0] = np.arange(180)[None, :]
        self.assertEqual(suggest_hsv_range(hsv, margin=(10, 25, 25))["h"], [0, 179])


class CatalogTest(unittest.TestCase):
    def test_metadata_complete(self):
        for t, c in NODE_TYPES.items():
            self.assertIn(c.CATEGORY, CATEGORY_ORDER, t)
            self.assertTrue(c.DESC, t)
            self.assertTrue(c.KEYWORDS or c.CATEGORY, t)
            self.assertEqual(set(c("x").params), {p.key for p in c.PARAMS}, t)

    def test_search(self):
        titles = lambda q: {c.TYPE for c in search(q)}      # noqa: E731
        self.assertIn("canny", titles("canny"))
        self.assertIn("canny", titles("邊緣"))
        self.assertIn("qr", titles("QR"))
        self.assertIn("haar", titles("人臉"))
        self.assertIn("yolo", titles("yolo 偵測"))
        self.assertIn("tracker", titles("追蹤"))
        self.assertEqual(titles("zzzz不存在"), set())
        self.assertEqual(len(search("")), len(NODE_TYPES))
        self.assertEqual(search("canny")[0].TYPE, "canny")  # A name match is ranked first

    def test_readme_lists_every_node(self):
        """The node table in the README must list all nodes (forgetting to update the docs after adding a node is caught here)."""
        readme = open(os.path.join(os.path.dirname(__file__), "..", "README.md"), encoding="utf-8").read()
        missing = [c.TITLE for c in NODE_TYPES.values() if f"| {c.TITLE} |" not in readme]
        self.assertEqual(missing, [])
        self.assertIn(f"收錄 {len(NODE_TYPES)} 個節點", readme)

    def test_readme_table_is_current(self):
        """The node table in the README must match what the registry generates exactly (run tools/gen_node_table.py to update it)."""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
        import gen_node_table
        readme = open(os.path.join(os.path.dirname(__file__), "..", "README.md"), encoding="utf-8").read()
        start, end = readme.index("<!-- NODE_TABLE_START -->"), readme.index("<!-- NODE_TABLE_END -->")
        expected = "<!-- NODE_TABLE_START -->\n\n" + gen_node_table.build_table()
        self.assertEqual(readme[start:end].strip(), expected.strip())

    def test_node_count_is_substantial(self):
        self.assertGreaterEqual(len(NODE_TYPES), 70)


# ---------------------------------------------------------------- Contract tests
def _fake(tp, img):
    h, w = img.shape[:2]
    if tp == "image":
        return img
    if tp in ("boxes", "any"):
        return [(10, 10, 60, 50, 0.9, "a"), (100, 80, 70, 70, 0.8, "b")]
    if tp == "points":
        return np.array([[10, 10], [50, 60], [100, 120]], np.float32)
    if tp == "contours":
        m = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 120, 255, cv2.THRESH_BINARY_INV)[1]
        return cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if tp == "lines":
        return [(0, 0, 100, 100), (10, 200, 300, 220)]
    if tp == "value":
        return 3
    raise AssertionError(tp)


def _check_type(testcase, value, tp, where):
    if tp == "image":
        testcase.assertIsInstance(value, np.ndarray, where)
        testcase.assertEqual(value.dtype, np.uint8, where)
        testcase.assertIn(value.ndim, (2, 3), where)
    elif tp == "boxes":
        testcase.assertIsInstance(value, list, where)
        for b in value:
            testcase.assertEqual(len(b), 6, where)
    elif tp == "points":
        testcase.assertIsInstance(value, np.ndarray, where)
        testcase.assertEqual(value.ndim, 2, where)
        testcase.assertEqual(value.shape[1], 2, where)
    elif tp in ("contours", "lines"):
        testcase.assertIsInstance(value, (list, tuple), where)
    elif tp == "value":
        testcase.assertIsInstance(value, (int, float, str), where)


class ContractTest(unittest.TestCase):
    """For every node: it runs, the number and types of outputs match the declaration, and two runs in a row (stateful nodes) do not fail."""

    def test_every_node(self):
        img = cv2.resize(imread(SCENE), (400, 300))
        skip_special = {"file", "folder", "recorder"}       # Needs a file parameter, tested separately
        tested = 0
        for t, cls in sorted(NODE_TYPES.items()):
            if cls.NEEDS_HARDWARE or cls.NEEDS_MODEL or t in skip_special or missing_requirements(cls):
                continue
            with self.subTest(node=t):
                n = cls("x")
                ins = [_fake(tp, img) for _, tp in cls.INPUTS]
                for frame in range(2):
                    if frame:                                # Second image: shifted, so frame difference, optical flow and background models have something to compute
                        ins = [np.roll(i, 7, axis=1) if isinstance(i, np.ndarray) and i.ndim >= 2 and i.shape[-1] != 2 else i for i in ins]
                    out = n.process(ins)
                    outs = [out] if len(cls.OUTPUTS) == 1 else list(out)
                    self.assertEqual(len(outs), len(cls.OUTPUTS), t)
                    for v, (name, tp) in zip(outs, cls.OUTPUTS):
                        _check_type(self, v, tp, f"{t}.{name}")
                n.close()
                tested += 1
        self.assertGreaterEqual(tested, 60)

    def test_input_not_modified(self):
        """Convention: a node must not modify its input in place."""
        img = cv2.resize(imread(SCENE), (400, 300))
        for t, cls in sorted(NODE_TYPES.items()):
            if cls.NEEDS_HARDWARE or cls.NEEDS_MODEL or t in {"file", "folder", "recorder"} or missing_requirements(cls):
                continue
            with self.subTest(node=t):
                ins = [_fake(tp, img) for _, tp in cls.INPUTS]
                before = [i.copy() if isinstance(i, np.ndarray) else None for i in ins]
                n = cls("x")
                n.process(ins)
                for a, b in zip(ins, before):
                    if b is not None:
                        self.assertTrue(np.array_equal(a, b), f"{t} 修改了輸入")
                n.close()


# ---------------------------------------------------------------- Functional tests
class FunctionalTest(unittest.TestCase):
    def setUp(self):
        self.scene = imread(SCENE)
        self.cups = imread(CUPS)

    def test_hsv_red_wrap_counts_three(self):
        g = build(("s", "file", {"path": CUPS}), ("h", "hsv", {"h": [168, 12], "s": [120, 255], "v": [60, 255]}),
                  ("c", "contours", {"min_area": 1500}), edges=[("s", "h", 0), ("h", "c", 0)])
        g.run()
        self.assertEqual(g.nodes["c"].info["count"], 3)

    def test_hsv_without_wrap_misses_one(self):
        g = build(("s", "file", {"path": CUPS}), ("h", "hsv", {"h": [0, 12], "s": [120, 255], "v": [60, 255]}),
                  ("c", "contours", {"min_area": 1500}), edges=[("s", "h", 0), ("h", "c", 0)])
        g.run()
        self.assertEqual(g.nodes["c"].info["count"], 2)

    def test_hsv_sample_hook(self):
        n = NODE_TYPES["hsv"]("h")
        n.apply_sample(self.cups, (270, 110, 310, 150))
        mask = n.process([self.cups])
        self.assertGreater(mask[130, 290], 0)
        self.assertEqual(mask[340, 160], 0)

    def test_threshold_otsu_separates(self):
        n, m = run_node("threshold", {"method": "otsu"}, [self.cups])
        self.assertEqual(set(np.unique(m)), {0, 255})
        self.assertIn("實際門檻", n.info["text"])

    def test_canny_finds_edges_of_shapes(self):
        _, e = run_node("canny", None, [self.scene])
        self.assertGreater(np.count_nonzero(e), 500)

    def test_shapes_classification(self):
        g = build(("s", "file", {"path": SCENE}), ("t", "threshold", {"method": "binary_inv", "thresh": 120}),
                  ("c", "contours", {"min_area": 3000}), ("sh", "shapes", {}),
                  edges=[("s", "t", 0), ("t", "c", 0), ("c", "sh", 0, 1)])
        g.run()
        labels = {b[5] for b in g.run()["sh"][1]}
        self.assertTrue({"triangle", "square", "circle"} <= labels, labels)

    def test_hough_circles(self):
        n, (_, boxes) = run_node("houghcircles", {"min_r": 30, "max_r": 70}, [self.scene])
        self.assertTrue(any(abs(b[0] + b[2] / 2 - 390) < 8 and abs(b[1] + b[3] / 2 - 160) < 8 for b in boxes), boxes)

    def test_hough_lines(self):
        _, e = run_node("canny", None, [self.scene])
        n, (_, lines) = run_node("houghlines", {"min_len": 150}, [e])
        self.assertGreaterEqual(len(lines), 2)

    def test_qr_all_engines(self):
        for eng in ("aruco", "wechat", "basic"):
            with self.subTest(engine=eng):
                n, (_, boxes) = run_node("qr", {"engine": eng}, [self.scene])
                self.assertIn("SEE-123", [b[5] for b in boxes])

    def test_aruco_id(self):
        n, (_, boxes, quads) = run_node("aruco", {"dict": "DICT_4X4_50"}, [self.scene])
        self.assertEqual([b[5] for b in boxes], ["id 7"])
        self.assertEqual(len(quads), 1)

    def test_template_match_from_roi_and_from_input(self):
        n = NODE_TYPES["template"]("t")
        n.apply_sample(self.scene, (560, 40, 560 + 164, 40 + 164))            # Box the QR code as the template
        _, boxes = n.process([self.scene, None])
        self.assertTrue(any(abs(b[0] - 560) <= 3 and abs(b[1] - 40) <= 3 for b in boxes), boxes)
        patch = self.scene[90:230, 330:450]                                  # Border between the circle and the white background, so there are edges
        _, (_, boxes2) = run_node("template", {"threshold": 0.9}, [self.scene, patch])
        self.assertTrue(any(abs(b[0] - 330) <= 3 and abs(b[1] - 90) <= 3 for b in boxes2), boxes2)
        flat = self.scene[120:200, 210:290]                                  # A solid-color square
        with self.assertRaises(ValueError):
            run_node("template", {}, [self.scene, flat])

    def test_template_multiscale(self):
        small = cv2.resize(self.scene[90:230, 330:450], None, fx=0.8, fy=0.8)
        _, (_, boxes) = run_node("template", {"threshold": 0.85, "multiscale": True}, [self.scene, small])
        self.assertTrue(boxes)

    def test_feature_match_with_rotation_and_scale(self):
        ref = self.scene[30:215, 550:740]                                    # The area of the QR code, rich in texture
        h, w = self.scene.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 0.8)
        scene2 = cv2.warpAffine(self.scene, m, (w, h), borderValue=(255, 255, 255))
        n, (_, quads, boxes) = run_node("featurematch", {"method": "orb", "min_inliers": 12}, [scene2, ref])
        self.assertEqual(len(boxes), 1, n.info)
        center = np.array([[[645, 122]]], np.float32)
        expect = cv2.transform(center, m).ravel()
        got = np.array([boxes[0][0] + boxes[0][2] / 2, boxes[0][1] + boxes[0][3] / 2])
        self.assertLess(np.linalg.norm(got - expect), 25)

    def test_feature_match_rejects_unrelated(self):
        ref = self.scene[30:215, 550:740]
        noise = np.random.default_rng(1).integers(0, 255, self.scene.shape, dtype=np.uint8)
        n, (_, quads, boxes) = run_node("featurematch", {"method": "orb"}, [noise, ref])
        self.assertEqual(boxes, [])

    def test_keypoint_methods_all_run(self):
        for m in ("orb", "akaze", "brisk", "sift", "kaze", "fast", "harris", "shitomasi"):
            with self.subTest(method=m):
                n, (_, pts) = run_node("keypoints", {"method": m, "threshold": 5}, [self.scene])
                self.assertGreater(len(pts), 0, m)

    def test_framediff_and_bgsub_detect_motion(self):
        bg = np.full((240, 320, 3), 120, np.uint8)
        moving = bg.copy()
        cv2.rectangle(moving, (100, 80), (180, 160), (255, 255, 255), -1)
        for t in ("framediff", "bgsub"):
            with self.subTest(node=t):
                n = NODE_TYPES[t]("m")
                for _ in range(10):
                    n.process([bg])
                mask = n.process([moving])
                self.assertGreater(np.count_nonzero(mask), 3000)

    def test_optical_flow_measures_shift(self):
        rng = np.random.default_rng(0)
        a = cv2.GaussianBlur(rng.integers(0, 255, (240, 320), dtype=np.uint8), (5, 5), 0)
        b = np.roll(a, 4, axis=1)
        for method in ("farneback", "dis", "lk"):
            with self.subTest(method=method):
                n = NODE_TYPES["opticalflow"]("o", {"method": method})
                n.process([a])
                n.process([b])
                self.assertNotIn("平均位移 0.0", n.info["text"])
                self.assertNotIn("平均速度 0.00", n.info["text"])

    def test_tracker_follows_square(self):
        def frame(x):
            f = np.full((240, 320, 3), 90, np.uint8)
            f[...] += np.random.default_rng(5).integers(0, 20, f.shape, dtype=np.uint8)
            cv2.rectangle(f, (x, 100), (x + 50, 150), (30, 60, 230), -1)
            cv2.circle(f, (x + 25, 125), 10, (255, 255, 255), -1)
            return f
        for algo in ("csrt", "kcf", "mil"):
            with self.subTest(algo=algo):
                n = NODE_TYPES["tracker"]("t", {"algo": algo})
                n.apply_sample(frame(50), (50, 100, 100, 150))
                for x in range(50, 130, 8):
                    _, boxes = n.process([frame(x), None])
                self.assertEqual(len(boxes), 1)
                self.assertLess(abs(boxes[0][0] - 122), 20, boxes)

    def test_connected_components_and_watershed(self):
        m = np.zeros((200, 300), np.uint8)
        cv2.circle(m, (80, 100), 40, 255, -1)
        cv2.circle(m, (140, 100), 40, 255, -1)                              # Two circles touching
        _, (_, boxes) = run_node("components", {"min_area": 100}, [m])
        self.assertEqual(len(boxes), 1)
        _, (_, boxes) = run_node("watershed", {"seed": 75}, [m, None])
        self.assertEqual(len(boxes), 2)

    def test_template_without_template_gives_clear_error(self):
        g = build(("s", "file", {"path": SCENE}), ("t", "template", {}), edges=[("s", "t", 0)])
        g.run()
        self.assertIn("尚無模板", g.nodes["t"].error)

    def test_boxes_pipeline_filter_crop_count(self):
        g = build(("s", "file", {"path": SCENE}), ("t", "threshold", {"method": "binary_inv", "thresh": 120}),
                  ("c", "contours", {"min_area": 100}), ("f", "filterboxes", {"min_area": 5000}),
                  ("n", "count", {}), ("x", "cropbox", {"pad": 2}),
                  edges=[("s", "t", 0), ("t", "c", 0), ("c", "f", 0, 2), ("f", "n", 0), ("s", "x", 0), ("f", "x", 1)])
        out = g.run()
        self.assertEqual(out["n"][0], len(out["f"][0]))
        self.assertGreater(out["n"][0], 0)
        self.assertEqual(out["x"][0].ndim, 3)

    def test_text_overlay_with_value(self):
        n, out = run_node("text", {"text": "n={v}"}, [np.zeros((60, 200, 3), np.uint8), 7])
        self.assertGreater(out.sum(), 0)

    def test_recorder_writes_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as d:
            n = NODE_TYPES["recorder"]("r", {"path": d, "every": 1})
            n.process([self.cups])
            self.assertEqual(os.listdir(d), [])
            n.set_param("enabled", True)
            n.process([self.cups]); n.process([self.cups])
            self.assertEqual(len(os.listdir(d)), 2)
            n.set_param("mode", "video")
            n.process([self.cups]); n.close()
            self.assertTrue(any(f.endswith(".mp4") for f in os.listdir(d)))

    def test_folder_source_cycles(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(3):
                cv2.imencode(".png", np.full((20, 30, 3), i * 50, np.uint8))[1].tofile(os.path.join(d, f"{i}.png"))
            n = NODE_TYPES["folder"]("f", {"path": d, "every": 1})
            vals = [int(n.process([])[0, 0, 0]) for _ in range(4)]
            self.assertEqual(vals, [0, 50, 100, 0])

    def test_screen_source_shape_only(self):
        n = NODE_TYPES["screen"]("s", {"width": 64, "height": 48})
        frame = n.process([])
        self.assertEqual(frame.shape, (48, 64, 3))                           # Only the shape is checked, the content is not kept
        n.close()

    def test_quality_metrics_sharp_vs_blur(self):
        sharp = run_node("quality", None, [self.scene])[0].info["text"]
        blur = run_node("quality", None, [cv2.GaussianBlur(self.scene, (31, 31), 0)])[0].info["text"]
        num = lambda s: float(s.split("清晰度")[1].split()[0])               # noqa: E731
        self.assertGreater(num(sharp), num(blur) * 5)

    def test_similarity_identical_is_one(self):
        n, v = run_node("similarity", None, [self.cups, self.cups])
        self.assertAlmostEqual(v, 1.0, places=3)


# ---------------------------------------------------------------- Model tests
# Optional real models for the slower tests; point these environment variables at your own copies (the tests are skipped when unset)
YOLO_ONNX = os.environ.get("SEELAB_TEST_YOLO_ONNX", "")      # yolov8n.onnx exported at 320; a yolov8n_640.onnx next to it enables the 640 case
YOLO_PT = os.environ.get("SEELAB_TEST_YOLO_PT", "")          # yolov8n.pt


def _bus_image():
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or not spec.submodule_search_locations:
        return None
    p = os.path.join(spec.submodule_search_locations[0], "assets", "bus.jpg")
    return imread(p) if os.path.isfile(p) else None


class ModelTest(unittest.TestCase):
    def test_missing_model_gives_clear_error(self):
        for t in ("yolo", "yoloonnx", "yunet"):
            with self.subTest(node=t):
                g = build(("s", "file", {"path": CUPS}), ("m", t, {"model": os.path.join(TMP, "不存在的模型.onnx")}),
                          edges=[("s", "m", 0)])
                g.run()
                self.assertIn("請在參數指定", g.nodes["m"].error)

    def test_hough_circles_downscale_keeps_coordinates(self):
        """A large image is shrunk before computing (so one image does not take tens of seconds); the center and radius must be converted back to original image coordinates."""
        img = np.full((1200, 1600, 3), 255, np.uint8)
        cv2.circle(img, (1000, 600), 240, (0, 0, 0), 12)
        _, (_, boxes) = run_node("houghcircles", {"min_r": 100, "max_r": 400, "param2": 40}, [img])
        self.assertTrue(boxes)
        x, y, w, h = boxes[0][:4]
        self.assertLess(abs(x + w / 2 - 1000), 20)
        self.assertLess(abs(y + h / 2 - 600), 20)

    @unittest.skipUnless(os.path.isfile(YOLO_ONNX) and _bus_image() is not None, "沒有 yolov8n.onnx 或範例圖")
    def test_yolo_onnx_detects_bus_and_people(self):
        # Two files with different input sizes (320 and 640), both called with the default imgsz=640: the 320 one must switch to 320 by itself
        for path, size in ((YOLO_ONNX, 320), (YOLO_ONNX.replace("yolov8n.onnx", "yolov8n_640.onnx"), 640)):
            with self.subTest(model=os.path.basename(path)):
                n, (_, boxes) = run_node("yoloonnx", {"model": path, "imgsz": 640}, [_bus_image()])
                labels = [b[5] for b in boxes]
                self.assertEqual(n._size, size)
                self.assertIn("bus", labels)
                self.assertGreaterEqual(labels.count("person"), 3, labels)

    @unittest.skipUnless(os.path.isfile(YOLO_PT) and _bus_image() is not None, "沒有 yolov8n.pt 或範例圖")
    def test_yolo_ultralytics_detects_bus_and_people(self):
        n, (_, boxes, _) = run_node("yolo", {"model": YOLO_PT, "device": "cpu"}, [_bus_image()])
        labels = [b[5] for b in boxes]
        self.assertIn("bus", labels)
        self.assertGreaterEqual(labels.count("person"), 3, labels)
        n2, (_, boxes2, _) = run_node("yolo", {"model": YOLO_PT, "device": "cpu", "classes": "bus"}, [_bus_image()])
        self.assertEqual({b[5] for b in boxes2}, {"bus"})


if __name__ == "__main__":
    unittest.main()
