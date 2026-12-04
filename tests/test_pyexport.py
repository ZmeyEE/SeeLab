"""Python export: the script produced for a flow must give the same results as the flow itself, node by node, and be code a person can maintain
(core/pyexport.py)."""
import ast
import os
import re
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from tests import _env
except ImportError:
    import _env
HOME = tempfile.mkdtemp(prefix="seelab_pyexport_")
_env.isolate_home(HOME)
from seelab import bootstrap                              # noqa: E402
from seelab.core import Graph, NODE_TYPES, pyexport      # noqa: E402
from seelab.core.nodes.util import encode_blob           # noqa: E402

bootstrap.init()


def picture(seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.clip(np.full((120, 160, 3), (120, 110, 100), np.float32) + rng.normal(0, 7, (120, 160, 3)), 0, 255).astype(np.uint8)
    cv2.circle(img, (45, 60), 22, (0, 0, 210), -1)
    cv2.rectangle(img, (95, 25), (145, 75), (200, 90, 20), -1)
    cv2.circle(img, (110, 95), 14, (40, 190, 60), -1)
    cv2.line(img, (5, 110), (150, 100), (240, 240, 240), 3)
    return img


def png(name, img) -> str:
    path = os.path.join(HOME, name)
    cv2.imencode(".png", img)[1].tofile(path)
    return path


def same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def load_script(code: str) -> dict:
    ns = {"__name__": "generated_flow"}
    exec(compile(code, "generated_flow.py", "exec"), ns)
    return ns


# the label colors of SeeLab come from hash(), which Python randomizes per run, so the exported script uses a stable one on purpose: those pictures cannot be equal
COLOR_BY_LABEL_HASH = {("components", 0), ("shapes", 0), ("tracker", 0), ("haar", 0), ("hog", 0)}
# k-means starts from random centers inside OpenCV: two runs of the same node already differ
RANDOM_OUTPUTS = {("kmeans", 0)}


class Compare:
    """Run a graph with the real nodes and as a script and demand the same value on every output of every node."""

    @staticmethod
    def check(case: unittest.TestCase, g: Graph, frames: list[np.ndarray] | None = None, src="s", need=2, others: dict | None = None):
        """others = {source node id: picture} for the flow's other sources (the script's run_flow takes one picture per source, in the order of the names)."""
        res = pyexport.export(g)
        ns = load_script(res.code)
        img_path = g.nodes[src].params["path"]
        frames = frames or [cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)]
        compared = 0
        for k, fr in enumerate(frames):
            if k:
                png(f"frame{k}.png", fr)
                g.nodes[src].set_param("path", os.path.join(HOME, f"frame{k}.png"))
            real = g.run()
            pictures = {src: fr, **(others or {})}
            order = sorted(pictures, key=lambda nid: res.names[f"{nid}.0"])
            got = ns["run_flow"](*[pictures[nid] for nid in order])
            for nid, outs in real.items():
                if g.nodes[nid].error or nid not in res.exported:
                    continue                                          # SeeLab shows the error on the node; the script raises instead
                for i, v in enumerate(outs):
                    t = g.nodes[nid].TYPE
                    if (t, i) in COLOR_BY_LABEL_HASH or (t, i) in RANDOM_OUTPUTS:
                        continue
                    case.assertTrue(same(v, got[res.names[f"{nid}.{i}"]]), f"frame {k}: {t} {nid} output {i} differs")
                    compared += 1
        case.assertGreaterEqual(compared, need, "nothing was compared: every node failed in the real flow?")
        g.close_all()
        return res


def flow_with(types_and_params, wire):
    """A graph with a file source "s" and the nodes; wire = [(src, dst, dst_port, src_port)]."""
    g = Graph()
    g.add_node("file", "s", {"path": png("base.png", picture())})
    for nid, t, params in types_and_params:
        g.add_node(t, nid, params or {})
    for src, dst, dport, sport in wire:
        g.connect(src, dst, dport, sport)
    return g


def all_variants(node_type):
    """The defaults, then every other option of every choice and every on/off switch turned the other way, one change at a time."""
    cls = NODE_TYPES[node_type]
    out = [{}]
    for p in cls.PARAMS:
        if p.kind == "choice":
            out += [{p.key: c} for c in p.choices if c != p.default]
        elif p.kind == "bool":
            out.append({p.key: not p.default})
    return out


SINGLE_INPUT_IMAGE = ["cvtcolor", "split", "inrange", "equalize", "clahe", "brightness", "normalize", "invert", "whitebalance", "hsv", "kmeans", "blur", "bilateral",
                      "sharpen", "nlmeans", "meanshift", "filter2d", "morph", "distance", "skeleton", "threshold", "adaptive", "canny", "sobel", "laplacian", "lsd",
                      "resize", "rotate", "crop", "perspective", "houghcircles", "houghlines", "components", "blob", "mser", "keypoints", "haar", "hog", "qr",
                      "barcode", "aruco", "histogram", "fft", "quality", "runningavg", "framediff", "bgsub", "opticalflow"]


class SingleNodeTest(unittest.TestCase):
    def test_every_option_of_every_single_input_node(self):
        """The big one: each node on its own, with its defaults and then with every choice option and every switch turned the other way."""
        checked = 0
        for t in SINGLE_INPUT_IMAGE:
            self.assertIn(t, pyexport.EMITTERS)
            for variant in all_variants(t):
                with self.subTest(node=t, variant=variant):
                    g = flow_with([("n", t, variant)], [("s", "n", 0, 0)])
                    try:
                        Compare.check(self, g, need=1)
                    except AssertionError as e:
                        if "nothing was compared" in str(e):          # the real node fails with this setting on this picture (for example a missing contrib module)
                            continue
                        raise
                    checked += 1
        self.assertGreater(checked, 120)

    def test_other_settings(self):
        cases = [("cvtcolor", {"to": "hsv"}), ("cvtcolor", {"to": "lab"}), ("blur", {"method": "median", "ksize": 5}), ("blur", {"method": "box", "ksize": 7}),
                 ("threshold", {"method": "otsu_inv"}), ("threshold", {"method": "triangle"}), ("adaptive", {"invert": True, "method": "mean"}),
                 ("sobel", {"kind": "scharr", "direction": "x"}), ("sobel", {"direction": "y"}), ("resize", {"mode": "size", "width": 100, "height": 70, "interp": "cubic"}),
                 ("rotate", {"angle": 30.0, "expand": True}), ("rotate", {"angle": 15.0, "flip": "both"}), ("crop", {"x": 10, "y": 10, "w": 50, "h": 40}),
                 ("morph", {"op": "gradient", "shape": "cross", "ksize": 3}), ("filter2d", {"preset": "emboss"}), ("filter2d", {"preset": "custom", "custom": "1 0; 0 -1"}),
                 ("keypoints", {"method": "harris", "threshold": 20}), ("brightness", {"alpha": 1.3, "beta": 10, "gamma": 1.8}),
                 ("inrange", {"space": "lab", "c1": [0, 200], "c2": [100, 255], "c3": [50, 255]}), ("hsv", {"h": [170, 10]}), ("hsv", {"h": [10, 40], "s": [50, 200]}),
                 ("nlmeans", {"max_side": 100}), ("nlmeans", {"max_side": 0}), ("meanshift", {"max_side": 0}), ("distance", {"metric": "l1"}),
                 ("components", {"connectivity": "4", "min_area": 20}), ("houghlines", {"threshold": 40}), ("houghcircles", {"max_side": 0, "min_r": 8, "max_r": 40}),
                 ("split", {"space": "hsv"}), ("bilateral", {"d": 5}), ("sharpen", {"amount": 2.0}), ("lsd", {"min_len": 5}), ("mser", {"delta": 3}),
                 ("blob", {"circularity": 0.5, "dark": False}), ("clahe", {"clip": 4.0, "tile": 4}), ("framediff", {"blur": 1}), ("bgsub", {"method": "knn"})]
        for t, params in cases:
            with self.subTest(node=t, params=params):
                Compare.check(self, flow_with([("n", t, params)], [("s", "n", 0, 0)]), need=1)


class FlowTest(unittest.TestCase):
    def test_color_segmentation_flow_with_drawing_and_counting(self):
        g = flow_with([("h", "hsv", {"h": [170, 10], "s": [100, 255], "v": [60, 255]}), ("m", "morph", {"op": "open", "ksize": 3}),
                       ("c", "contours", {"min_area": 100}), ("f", "filterboxes", {"min_area": 200, "nms": 0.5}), ("d", "drawboxes", {}),
                       ("n", "count", {}), ("t", "text", {"text": "found {v}"})],
                      [("s", "h", 0, 0), ("h", "m", 0, 0), ("m", "c", 0, 0), ("s", "c", 1, 0), ("c", "f", 0, 2), ("s", "d", 0, 0), ("f", "d", 1, 0),
                       ("f", "n", 0, 0), ("d", "t", 0, 0), ("n", "t", 1, 0)])
        res = Compare.check(self, g)
        self.assertEqual(res.skipped, [])

    def test_filterboxes_label_and_two_input_nodes(self):
        g = flow_with([("g", "cvtcolor", {"to": "gray"}), ("t", "threshold", {"method": "otsu"}), ("b", "blur", {}),
                       ("bl", "blend", {"alpha": 0.3}), ("ad", "absdiff", {}), ("mo", "maskop", {"op": "xor"}), ("am", "applymask", {"dim": 0.2}),
                       ("st", "stack", {"direction": "vertical"}), ("sm", "similarity", {})],
                      [("s", "g", 0, 0), ("g", "t", 0, 0), ("s", "b", 0, 0), ("s", "bl", 0, 0), ("b", "bl", 1, 0), ("s", "ad", 0, 0), ("b", "ad", 1, 0),
                       ("t", "mo", 0, 0), ("g", "mo", 1, 0), ("s", "am", 0, 0), ("t", "am", 1, 0), ("s", "st", 0, 0), ("t", "st", 1, 0), ("b", "st", 2, 0),
                       ("s", "sm", 0, 0), ("b", "sm", 1, 0)])
        Compare.check(self, g)
        for op in ("and", "or", "sub"):
            Compare.check(self, flow_with([("g", "cvtcolor", {"to": "gray"}), ("t", "threshold", {}), ("mo", "maskop", {"op": op})],
                                          [("s", "g", 0, 0), ("g", "t", 0, 0), ("t", "mo", 0, 0), ("g", "mo", 1, 0)]), need=1)
        Compare.check(self, flow_with([("st", "stack", {"direction": "horizontal"})], [("s", "st", 0, 0), ("s", "st", 1, 0)]), need=1)
        g2 = flow_with([("h", "hsv", {"h": [170, 10]}), ("c", "contours", {}), ("f", "filterboxes", {"label": "a,b", "min_score": 0.5, "max_area": 9000})],
                       [("s", "h", 0, 0), ("h", "c", 0, 0), ("c", "f", 0, 2)])
        Compare.check(self, g2, need=1)

    def test_shapes_circles_template_and_crop_of_a_detected_box(self):
        base = picture()
        tpl = encode_blob(base[35:85, 20:70])
        g = flow_with([("g", "cvtcolor", {"to": "gray"}), ("hc", "houghcircles", {"min_r": 8, "max_r": 40, "max_side": 0}), ("t", "template", {"template": tpl, "threshold": 0.7}),
                       ("cb", "cropbox", {"pick": "largest", "pad": 3}), ("dp", "drawpoints", {"number": True}), ("kp", "keypoints", {}), ("dc", "drawcontours", {}),
                       ("ct", "contours", {"mode": "tree", "draw_contour": True, "max_area": 9000}), ("th", "threshold", {}), ("hu", "hull", {}), ("mr", "minrect", {}),
                       ("sh", "shapes", {}), ("ws", "watershed", {"seed": 40}), ("dl", "drawlines", {}), ("hl", "houghlines", {"threshold": 40})],
                      [("s", "g", 0, 0), ("g", "hc", 0, 0), ("s", "t", 0, 0), ("s", "cb", 0, 0), ("hc", "cb", 1, 1), ("s", "kp", 0, 0), ("s", "dp", 0, 0), ("kp", "dp", 1, 1),
                       ("g", "th", 0, 0), ("th", "ct", 0, 0), ("s", "dc", 0, 0), ("ct", "dc", 1, 1), ("ct", "hu", 0, 1), ("hu", "mr", 0, 0), ("s", "mr", 1, 0),
                       ("hu", "sh", 0, 0), ("s", "sh", 1, 0), ("th", "ws", 0, 0), ("s", "ws", 1, 0), ("g", "hl", 0, 0), ("s", "dl", 0, 0), ("hl", "dl", 1, 1)])
        res = Compare.check(self, g, need=10)
        self.assertEqual(res.skipped, [])
        for pick in ("first", "best_score"):
            g.nodes["cb"].set_param("pick", pick)
            Compare.check(self, g, need=5)
        g.nodes["t"].set_param("multiscale", True)
        g.nodes["t"].set_param("method", "sqdiff")
        Compare.check(self, g, need=5)

    def test_features_and_markers_and_trackers(self):
        base = picture()
        g = Graph()
        g.add_node("file", "s", {"path": png("base.png", base)})
        ref = base[20:90, 15:80]
        g.add_node("file", "r", {"path": png("ref.png", ref)})
        g.add_node("featurematch", "fm", {"min_inliers": 4})
        g.add_node("tracker", "tr", {"algo": "kcf"})
        g.add_node("contours", "ct", {})
        g.add_node("threshold", "th", {})
        g.connect("s", "fm", 0)
        g.connect("r", "fm", 1)
        g.connect("s", "th")
        g.connect("th", "ct", 0)
        g.connect("s", "tr", 0)
        g.connect("ct", "tr", 1, 2)
        Compare.check(self, g, need=3, others={"r": ref})
        for method in ("akaze", "brisk"):
            g.nodes["fm"].set_param("method", method)
            Compare.check(self, g, need=3, others={"r": ref})

    def test_nodes_that_remember_the_previous_frame(self):
        g = flow_with([("fd", "framediff", {"threshold": 10}), ("bg", "bgsub", {"method": "mog2", "history": 50}), ("ra", "runningavg", {"alpha": 0.3}),
                       ("of", "opticalflow", {"method": "lk"})], [("s", "fd", 0, 0), ("s", "bg", 0, 0), ("s", "ra", 0, 0), ("s", "of", 0, 0)])
        res = Compare.check(self, g, [picture(1), picture(2), picture(3), picture(4)])
        self.assertEqual(res.skipped, [])
        for method in ("farneback", "dis"):
            Compare.check(self, flow_with([("of", "opticalflow", {"method": method})], [("s", "of", 0, 0)]), [picture(1), picture(2), picture(3)], need=2)

    def test_unsupported_nodes_become_stubs_and_the_rest_still_runs(self):
        g = flow_with([("k", "mp_hands", {}), ("b", "blur", {}), ("c", "canny", {})], [("s", "k", 0, 0), ("k", "b", 0, 0), ("s", "c", 0, 0)])
        res = pyexport.export(g)
        self.assertEqual(sorted(t for _n, t in res.skipped), ["mp_hands"])
        self.assertIn("NOT EXPORTED", res.code)
        self.assertIn("# TODO: implement mp_hands", res.code)
        out = load_script(res.code)["run_flow"](picture())
        self.assertIsNone(out[res.names["k.0"]])
        self.assertIsNone(out[res.names["b.0"]])                            # needs the stub's output: skipped, as SeeLab skips a node without input
        self.assertIsNotNone(out[res.names["c.0"]])                         # a branch that does not use it runs normally
        self.assertIn("is not None", res.code)

    def test_disabled_and_unconnected_nodes_behave_like_seelab(self):
        g = flow_with([("b", "blur", {}), ("c", "canny", {}), ("ab", "absdiff", {})], [("s", "b", 0, 0), ("b", "c", 0, 0), ("s", "ab", 0, 0)])
        g.nodes["b"].bypass = True
        Compare.check(self, g)                                              # blur is skipped: canny works on the original; absdiff lacks its 2nd input

    def test_script_runs_on_its_own_from_the_command_line(self):
        g = flow_with([("g", "cvtcolor", {"to": "gray"}), ("c", "canny", {})], [("s", "g", 0, 0), ("g", "c", 0, 0)])
        script = os.path.join(HOME, "flow_out.py")
        open(script, "w", encoding="utf-8").write(pyexport.export(g).code)
        out_png = os.path.join(HOME, "flow_result.png")
        r = subprocess.run([sys.executable, "-I", script, "--input", png("cli.png", picture()), "--out", out_png], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("processed 1", r.stdout)
        got = cv2.imdecode(np.fromfile(out_png, np.uint8), cv2.IMREAD_COLOR)
        real = Graph()
        real.add_node("file", "s", {"path": os.path.join(HOME, "cli.png")})
        real.add_node("cvtcolor", "g", {"to": "gray"})
        real.add_node("canny", "c", {})
        real.connect("s", "g")
        real.connect("g", "c")
        self.assertTrue(np.array_equal(got[..., 0], real.run()["c"][0]))   # the saved picture is the real flow's result
        real.close_all()

    def test_every_node_is_either_exportable_or_knowingly_left_out(self):
        known_left_out = {t for t in NODE_TYPES if t not in pyexport.supported_types()}
        self.assertGreaterEqual(len(pyexport.EMITTERS), 65)
        self.assertTrue({"yolo", "mp_hands", "hf_depth", "slic", "ocr"} <= known_left_out)          # deep learning and packages beyond OpenCV are not exported
        for t in pyexport.EMITTERS:
            self.assertIn(t, NODE_TYPES)                                    # no writer for a node that does not exist


class ReadabilityTest(unittest.TestCase):
    """The exported script has to be code a person can maintain: these tests are the style rules."""

    @classmethod
    def setUpClass(cls):
        tpl = encode_blob(picture()[30:80, 20:70])
        g = flow_with([("bl", "blur", {"method": "gaussian", "ksize": 5}), ("hs", "hsv", {"h": [170, 10]}), ("mo", "morph", {"op": "open"}),
                       ("ct", "contours", {"min_area": 300}), ("db", "drawboxes", {}), ("tp", "template", {"template": tpl}), ("fd", "framediff", {}),
                       ("ca", "canny", {}), ("rs", "resize", {"scale": 0.5})],
                      [("s", "bl", 0, 0), ("bl", "hs", 0, 0), ("hs", "mo", 0, 0), ("mo", "ct", 0, 0), ("s", "ct", 1, 0), ("s", "db", 0, 0), ("ct", "db", 1, 2),
                       ("s", "tp", 0, 0), ("s", "fd", 0, 0), ("s", "ca", 0, 0), ("ca", "rs", 0, 0)])
        cls.res = pyexport.export(g)
        cls.code = cls.res.code
        cls.lines = cls.code.split("\n")
        cls.tree = ast.parse(cls.code)

    def test_node_function_holds_only_the_chosen_option(self):
        blur = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == "blur_1")
        src = ast.unparse(blur)
        self.assertIn("cv2.GaussianBlur(img, (5, 5), 0)", src)
        self.assertNotIn("medianBlur", src)                                 # the median and box branches of the node are not there
        self.assertNotIn('p["', src)                                        # settings are written in, not looked up in a dictionary
        self.assertNotIn("PARAMS_", self.code)

    def test_readable_names_and_a_docstring_on_every_function(self):
        names = [n.name for n in self.tree.body if isinstance(n, ast.FunctionDef)]
        for want in ("blur_1", "hsv_1", "morph_1", "contours_1", "drawboxes_1", "template_1", "framediff_1", "run_flow", "main"):
            self.assertIn(want, names)
        for n in self.tree.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                self.assertTrue(ast.get_docstring(n), f"{n.name} has no docstring")
        self.assertIn("blur_1_image = blur_1(file_1_image)", self.code)       # the flow reads top to bottom with names a person understands
        self.assertIn("contours_1_boxes", self.code)

    def test_pep8_layout(self):
        for i, line in enumerate(self.lines, 1):
            if line.startswith("    ('file_"):                                # a source line holds the file path of the flow, which can be any length
                continue
            self.assertLessEqual(len(line), 120, f"line {i} is {len(line)} characters: {line[:60]}")
            self.assertEqual(line, line.rstrip(), f"line {i} has trailing spaces")
        for m in re.finditer(r"(?m)^(def |class )", self.code):
            before = self.code[:m.start()]
            self.assertTrue(before.endswith("\n\n\n") or before.endswith('"""\n') is False and before.count("\n") < 3,
                            f"two blank lines are needed before: {self.code[m.start():m.start() + 40]!r}")
        self.assertTrue(self.code.endswith("\n") and not self.code.endswith("\n\n"))

    def test_nothing_unused(self):
        try:
            import pyflakes.api
            import pyflakes.reporter
        except ImportError:
            self.skipTest("pyflakes is not installed")
        import io
        out = io.StringIO()
        n = pyflakes.api.check(self.code, "generated_flow.py", pyflakes.reporter.Reporter(out, out))
        self.assertEqual(n, 0, out.getvalue())

    def test_only_the_helpers_in_use_are_included(self):
        defs = {n.name for n in self.tree.body if isinstance(n, ast.FunctionDef)}
        self.assertNotIn("poly_boxes", defs)                                # this flow has no node that needs these
        self.assertNotIn("same_size", defs)
        self.assertIn("draw_boxes", defs)
        self.assertIn("decode_png", defs)                                   # the template node's picture is decoded

    def test_state_of_remembering_nodes_is_a_named_dict_next_to_the_function(self):
        self.assertIn("framediff_1_state = {}", self.code)

    def test_header_says_what_it_needs(self):
        self.assertIn("Needs: opencv-python and numpy.", self.code)
        g = flow_with([("tr", "tracker", {"algo": "csrt"})], [("s", "tr", 0, 0)])
        self.assertIn("opencv-contrib-python", pyexport.export(g).code)    # a node that is only in the contrib build says so


if __name__ == "__main__":
    unittest.main()
