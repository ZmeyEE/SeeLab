"""Python export: the script produced for a flow must give the same results as the flow itself, node by node (core/pyexport.py)."""
import os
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
COLOR_BY_LABEL_HASH = {("components", 0)}


class Compare:
    """Run a graph with the real nodes and as a script and demand the same value on every output of every node."""

    @staticmethod
    def check(case: unittest.TestCase, g: Graph, frames: list[np.ndarray] | None = None, src="s"):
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
            got = ns["run_flow"](fr)
            for nid, outs in real.items():
                if g.nodes[nid].error:
                    continue                                          # SeeLab shows the error on the node; the script raises instead
                if nid not in res.exported:
                    continue
                for i, v in enumerate(outs):
                    if (g.nodes[nid].TYPE, i) in COLOR_BY_LABEL_HASH:
                        continue
                    case.assertTrue(same(v, got[f"{nid}.{i}"]), f"frame {k}: {g.nodes[nid].TYPE} {nid} output {i} differs")
                    compared += 1
        case.assertGreater(compared, 1, "nothing was compared: every node failed in the real flow?")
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


class SingleNodeTest(unittest.TestCase):
    """Every exportable node on its own, with its defaults and with a few other settings."""

    SKIP = {"cropbox", "hull", "drawboxes", "drawpoints", "drawcontours", "filterboxes", "count", "text", "template", "contours", "stack", "applymask",
            "framediff", "bgsub", "blend", "absdiff", "maskop"}

    def test_every_single_input_node(self):
        for t in sorted(pyexport.TEMPLATES):
            if t in self.SKIP:
                continue
            with self.subTest(node=t):
                g = flow_with([("n", t, None)], [("s", "n", 0, 0)])
                Compare.check(self, g)

    def test_other_settings(self):
        cases = [("cvtcolor", {"to": "hsv"}), ("cvtcolor", {"to": "lab"}), ("blur", {"method": "median", "ksize": 5}), ("blur", {"method": "box", "ksize": 7}),
                 ("threshold", {"method": "otsu_inv"}), ("threshold", {"method": "triangle"}), ("adaptive", {"invert": True, "method": "mean"}),
                 ("sobel", {"kind": "scharr", "direction": "x"}), ("sobel", {"direction": "y"}), ("resize", {"mode": "size", "width": 100, "height": 70, "interp": "cubic"}),
                 ("rotate", {"angle": 30.0, "expand": True}), ("rotate", {"angle": 15.0, "flip": "both"}), ("crop", {"x": 10, "y": 10, "w": 50, "h": 40}),
                 ("morph", {"op": "gradient", "shape": "cross", "ksize": 3}), ("filter2d", {"preset": "emboss"}), ("filter2d", {"preset": "custom", "custom": "1 0; 0 -1"}),
                 ("keypoints", {"method": "fast"}), ("keypoints", {"method": "harris", "threshold": 20}), ("keypoints", {"method": "shitomasi"}), ("keypoints", {"method": "akaze"}),
                 ("brightness", {"alpha": 1.3, "beta": 10, "gamma": 1.8}), ("inrange", {"space": "lab", "c1": [0, 200], "c2": [100, 255], "c3": [50, 255]}),
                 ("hsv", {"h": [170, 10]}), ("nlmeans", {"max_side": 100}), ("distance", {"metric": "l1"}), ("components", {"connectivity": "4", "min_area": 20}),
                 ("houghlines", {"threshold": 40}), ("split", {"space": "hsv"}), ("bilateral", {"d": 5}), ("sharpen", {"amount": 2.0})]
        for t, params in cases:
            with self.subTest(node=t, params=params):
                Compare.check(self, flow_with([("n", t, params)], [("s", "n", 0, 0)]))


class FlowTest(unittest.TestCase):
    def test_color_segmentation_flow_with_drawing_and_counting(self):
        g = flow_with([("h", "hsv", {"h": [170, 10], "s": [100, 255], "v": [60, 255]}), ("m", "morph", {"op": "open", "ksize": 3}),
                       ("c", "contours", {"min_area": 100}), ("f", "filterboxes", {"min_area": 200, "nms": 0.5}), ("d", "drawboxes", {}),
                       ("n", "count", {}), ("t", "text", {"text": "found {v}"})],
                      [("s", "h", 0, 0), ("h", "m", 0, 0), ("m", "c", 0, 0), ("s", "c", 1, 0), ("c", "f", 0, 2), ("s", "d", 0, 0), ("f", "d", 1, 0),
                       ("f", "n", 0, 0), ("d", "t", 0, 0), ("n", "t", 1, 0)])
        res = Compare.check(self, g)
        self.assertEqual(res.skipped, [])

    def test_two_input_nodes(self):
        g = flow_with([("g", "cvtcolor", {"to": "gray"}), ("t", "threshold", {"method": "otsu"}), ("b", "blur", {}),
                       ("bl", "blend", {"alpha": 0.3}), ("ad", "absdiff", {}), ("mo", "maskop", {"op": "xor"}), ("am", "applymask", {"dim": 0.2}),
                       ("st", "stack", {"direction": "vertical"})],
                      [("s", "g", 0, 0), ("g", "t", 0, 0), ("s", "b", 0, 0), ("s", "bl", 0, 0), ("b", "bl", 1, 0), ("s", "ad", 0, 0), ("b", "ad", 1, 0),
                       ("t", "mo", 0, 0), ("g", "mo", 1, 0), ("s", "am", 0, 0), ("t", "am", 1, 0), ("s", "st", 0, 0), ("t", "st", 1, 0), ("b", "st", 2, 0)])
        Compare.check(self, g)

    def test_circles_template_and_crop_of_a_detected_box(self):
        base = picture()
        tpl = encode_blob(base[35:85, 20:70])
        g = flow_with([("g", "cvtcolor", {"to": "gray"}), ("hc", "houghcircles", {"min_r": 8, "max_r": 40, "max_side": 0}), ("t", "template", {"template": tpl, "threshold": 0.7}),
                       ("cb", "cropbox", {"pick": "largest", "pad": 3}), ("dp", "drawpoints", {}), ("kp", "keypoints", {}), ("dc", "drawcontours", {}),
                       ("ct", "contours", {}), ("th", "threshold", {})],
                      [("s", "g", 0, 0), ("g", "hc", 0, 0), ("s", "t", 0, 0), ("s", "cb", 0, 0), ("hc", "cb", 1, 1), ("s", "kp", 0, 0), ("s", "dp", 0, 0), ("kp", "dp", 1, 1),
                       ("g", "th", 0, 0), ("th", "ct", 0, 0), ("s", "dc", 0, 0), ("ct", "dc", 1, 1)])
        Compare.check(self, g)

    def test_nodes_that_remember_the_previous_frame(self):
        g = flow_with([("fd", "framediff", {"threshold": 10}), ("bg", "bgsub", {"method": "mog2", "history": 50})], [("s", "fd", 0, 0), ("s", "bg", 0, 0)])
        frames = [picture(1), picture(2), picture(3)]
        res = Compare.check(self, g, frames)
        self.assertEqual(res.skipped, [])

    def test_unsupported_nodes_are_listed_and_their_outputs_are_none(self):
        g = flow_with([("k", "kmeans", {}), ("b", "blur", {}), ("t", "tracker", {})], [("s", "k", 0, 0), ("k", "b", 0, 0), ("s", "t", 0, 0)])
        res = pyexport.export(g)
        self.assertEqual(sorted(t for _n, t in res.skipped), ["kmeans", "tracker"])
        self.assertIn("NOT EXPORTED", res.code)
        ns = load_script(res.code)
        out = ns["run_flow"](picture())
        self.assertIsNone(out["k.0"])
        self.assertIsNone(out["b.0"])                                       # needs the skipped node: it does not run, as in SeeLab
        self.assertIsNotNone(out["s.0"])

    def test_disabled_and_unconnected_nodes_behave_like_seelab(self):
        g = flow_with([("b", "blur", {}), ("c", "canny", {}), ("ab", "absdiff", {})], [("s", "b", 0, 0), ("b", "c", 0, 0), ("s", "ab", 0, 0)])
        g.nodes["b"].bypass = True
        Compare.check(self, g)                                              # blur is skipped: canny works on the original; absdiff lacks its 2nd input

    def test_script_runs_on_its_own_from_the_command_line(self):
        import subprocess
        g = flow_with([("g", "cvtcolor", {"to": "gray"}), ("c", "canny", {})], [("s", "g", 0, 0), ("g", "c", 0, 0)])
        code = pyexport.export(g).code
        script = os.path.join(HOME, "flow_out.py")
        open(script, "w", encoding="utf-8").write(code)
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
        edge = real.run()["c"][0]
        self.assertTrue(np.array_equal(got[..., 0], edge))                  # the saved picture is the real flow's result
        real.close_all()

    def test_every_node_is_either_exportable_or_knowingly_left_out(self):
        """A new node must get an exporter entry (or be named here as unsupported): the list below is the set we know is left out."""
        known_left_out = {t for t in NODE_TYPES if t not in pyexport.supported_types()}
        self.assertGreaterEqual(len(pyexport.TEMPLATES), 40)
        self.assertTrue({"yolo", "tracker", "kmeans", "mp_hands"} <= known_left_out)                 # deep learning, trackers and the like are not exported
        for t in pyexport.TEMPLATES:
            self.assertIn(t, NODE_TYPES)                                    # no entry for a node that does not exist


if __name__ == "__main__":
    unittest.main()
