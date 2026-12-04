"""Export a flow as a stand-alone Python script that needs only OpenCV and NumPy (no SeeLab), for pasting into a robot or other project.

What the script looks like:
    helpers       only the small helper functions the nodes in the flow use (gray, bgr, draw_boxes ...)
    parameters    one dict per node at the top (PARAMS_<id>): change a value there and the node changes
    node functions  one function per node, the same OpenCV calls as the node makes inside SeeLab
    run_flow      wires the nodes together in the order of the flow: run_flow(frame) -> {"<id>.<port>": value}
    main          reads the source(s) of the flow (image, video file or camera), runs run_flow on every frame, and can show or save the result
Nodes that are not supported (deep learning, MediaPipe, tracker, ...) are left out: their outputs are None and nodes that need them are skipped, the same
way SeeLab skips nodes whose input is missing; the script's header lists them, and export() returns the list so the UI can tell the user.

Faithfulness: every node body is copied from the node's own process() with self.params -> p[...] and the SeeLab-only parts (info text, translations) removed; tests/test_pyexport.py
runs a script and the real flow on the same pictures and demands identical results, node by node.
Differences on purpose: an error inside a node raises (SeeLab shows it on the node and goes on); box label colors use a stable hash (SeeLab's change from run to run);
stateful nodes (frame difference, background subtraction) keep their state in the module (_STATE), one set per script.
shortcut: this is a table of supported nodes (TEMPLATES), not a general compiler; a new node needs an entry here to be exportable, and a test fails until it has one or is listed in UNSUPPORTED_OK.
"""
import re

from . import node as node_mod
from .graph import Graph
from .nodes import util


class Tpl:
    """The code of one node type: arguments, output count, function body (indented by the generator), the helpers and constants it needs."""

    def __init__(self, args, outputs, body, helpers=(), consts=(), state=False):
        self.args, self.outputs, self.body = tuple(args), outputs, body.strip("\n")
        self.helpers, self.consts, self.state = tuple(helpers), tuple(consts), state


# ---------------------------------------------------------------- helpers and constants copied into the script when used
HELPERS = {
    "gray": ('def gray(img):\n    """Any image -> single channel."""\n    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)\n', ()),
    "bgr": ('def bgr(img):\n    """Any image -> three-channel BGR (a single channel is replicated)."""\n    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img\n', ()),
    "to_u8": ('def to_u8(a):\n    """Any numeric array -> uint8 in 0..255 (linear stretch)."""\n    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)\n', ()),
    "shrink": ('''def shrink(img, max_side):
    """Scale down so the longest side is at most max_side (0 = never). Returns (image, original (h, w) or None)."""
    h, w = img.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return img, None
    k = max_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA), (h, w)
''', ()),
    "grow": ('''def grow(img, size, nearest=False):
    """Undo shrink()."""
    if size is None:
        return img
    return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
''', ()),
    "nms_boxes": ('''def nms_boxes(boxes, iou=0.5):
    """Non-maximum suppression of boxes (x, y, w, h, score, label): higher scores win."""
    if not boxes:
        return []
    rects = [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes]
    scores = [float(b[4]) if len(b) > 4 else 1.0 for b in boxes]
    keep = cv2.dnn.NMSBoxes(rects, scores, 0.0, iou)
    return [boxes[i] for i in np.array(keep).reshape(-1)]
''', ()),
    "label_color": ('''def label_color(label):
    return PALETTE[zlib.crc32(str(label).encode("utf-8")) % len(PALETTE)] if label not in ("", None) else PALETTE[0]
''', ("PALETTE",)),
    "draw_boxes": ('''def draw_boxes(img, boxes, thickness=2, show_label=True):
    """Draw boxes (x, y, w, h, score, label) and their labels on a copy of the image."""
    out = bgr(img).copy()
    for b in boxes or []:
        x, y, w, h = (int(v) for v in b[:4])
        score, label = (b[4] if len(b) > 4 else 0.0), (b[5] if len(b) > 5 else "")
        color = label_color(label)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        if show_label and (label or score):
            txt = f"{label} {score:.2f}" if score else str(label)
            cv2.putText(out, txt, (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
''', ("bgr", "label_color")),
    "decode_blob": ('def decode_blob(s):\n    """base64 PNG string -> image (an empty string gives None)."""\n    if not s:\n        return None\n    return cv2.imdecode(np.frombuffer(base64.b64decode(s), np.uint8), cv2.IMREAD_UNCHANGED)\n', ()),
    "hsv_mask": ('''def hsv_mask(hsv, h, s, v):
    """0/255 mask; when the hue lower bound is above the upper bound the range wraps around (red)."""
    lo, hi = h
    if lo <= hi:
        return cv2.inRange(hsv, (lo, s[0], v[0]), (hi, s[1], v[1]))
    a = cv2.inRange(hsv, (lo, s[0], v[0]), (179, s[1], v[1]))
    b = cv2.inRange(hsv, (0, s[0], v[0]), (hi, s[1], v[1]))
    return cv2.bitwise_or(a, b)
''', ()),
    "external_contours": ('''def external_contours(mask, mode="external"):
    m = {"external": cv2.RETR_EXTERNAL, "list": cv2.RETR_LIST, "tree": cv2.RETR_TREE}[mode]
    return cv2.findContours(gray(mask), m, cv2.CHAIN_APPROX_SIMPLE)[0]
''', ("gray",)),
    "same_size": ('''def same_size(a, b):
    """Resize b to the size of a and match the channel count of a."""
    if b.shape[:2] != a.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    if a.ndim == 3 and b.ndim == 2:
        b = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    elif a.ndim == 2 and b.ndim == 3:
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return b
''', ()),
    "make_detector": ('''def make_detector(name, n):
    if name == "orb":
        return cv2.ORB_create(n)
    if name == "akaze":
        return cv2.AKAZE_create()
    if name == "brisk":
        return cv2.BRISK_create()
    if name == "sift":
        return cv2.SIFT_create(n)
    if name == "kaze":
        return cv2.KAZE_create()
    raise ValueError(name)
''', ()),
}

CONSTS = {
    "PALETTE": lambda: "PALETTE = " + repr(list(util._PALETTE)) + "\n",
    "SPACES": lambda: ("SPACES = {\"hsv\": cv2.COLOR_BGR2HSV, \"lab\": cv2.COLOR_BGR2LAB, \"ycrcb\": cv2.COLOR_BGR2YCrCb, \"rgb\": cv2.COLOR_BGR2RGB,\n"
                       "          \"hls\": cv2.COLOR_BGR2HLS, \"luv\": cv2.COLOR_BGR2LUV}\n"),
    "KERNELS": lambda: "KERNELS = " + repr(dict(__import__("seelab.core.nodes.filters", fromlist=["_KERNELS"])._KERNELS)) + "\n",
    "INTERP": lambda: "INTERP = {\"linear\": cv2.INTER_LINEAR, \"nearest\": cv2.INTER_NEAREST, \"area\": cv2.INTER_AREA, \"cubic\": cv2.INTER_CUBIC}\n",
    "MORPH": lambda: ("MORPH_OPS = {\"open\": cv2.MORPH_OPEN, \"close\": cv2.MORPH_CLOSE, \"erode\": cv2.MORPH_ERODE, \"dilate\": cv2.MORPH_DILATE,\n"
                      "             \"gradient\": cv2.MORPH_GRADIENT, \"tophat\": cv2.MORPH_TOPHAT, \"blackhat\": cv2.MORPH_BLACKHAT}\n"
                      "MORPH_SHAPES = {\"rect\": cv2.MORPH_RECT, \"ellipse\": cv2.MORPH_ELLIPSE, \"cross\": cv2.MORPH_CROSS}\n"),
    "TM": lambda: "TM_METHODS = {\"ccoeff\": cv2.TM_CCOEFF_NORMED, \"ccorr\": cv2.TM_CCORR_NORMED, \"sqdiff\": cv2.TM_SQDIFF_NORMED}\n",
}

# ---------------------------------------------------------------- node bodies (copied from each node's process())
TEMPLATES: dict[str, Tpl] = {
    "cvtcolor": Tpl(("img",), 1, '''
to = p["to"]
if to == "gray":
    return gray(img)
return cv2.cvtColor(bgr(img), SPACES[to])''', ("gray", "bgr"), ("SPACES",)),
    "split": Tpl(("img",), 3, '''
img = bgr(img)
if p["space"] != "bgr":
    img = cv2.cvtColor(img, SPACES[p["space"]])
a, b, c = cv2.split(img)
return a, b, c''', ("bgr",), ("SPACES",)),
    "inrange": Tpl(("img",), 1, '''
img = bgr(img)
if p["space"] != "bgr":
    img = cv2.cvtColor(img, SPACES[p["space"]])
return cv2.inRange(img, (p["c1"][0], p["c2"][0], p["c3"][0]), (p["c1"][1], p["c2"][1], p["c3"][1]))''', ("bgr",), ("SPACES",)),
    "equalize": Tpl(("img",), 1, '''
if img.ndim == 2:
    return cv2.equalizeHist(img)
ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)'''),
    "clahe": Tpl(("img",), 1, '''
c = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=(p["tile"], p["tile"]))
if img.ndim == 2:
    return c.apply(img)
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
lab[..., 0] = c.apply(lab[..., 0])
return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)'''),
    "brightness": Tpl(("img",), 1, '''
out = cv2.convertScaleAbs(img, alpha=p["alpha"], beta=p["beta"])
if p["gamma"] != 1.0:
    lut = (np.linspace(0, 1, 256) ** (1.0 / p["gamma"]) * 255).astype(np.uint8)
    out = cv2.LUT(out, lut)
return out'''),
    "normalize": Tpl(("img",), 1, "return to_u8(img)", ("to_u8",)),
    "invert": Tpl(("img",), 1, "return cv2.bitwise_not(img)"),
    "whitebalance": Tpl(("img",), 1, '''
img = bgr(img).astype(np.float32)
means = img.reshape(-1, 3).mean(0)
scale = means.mean() / np.maximum(means, 1e-6)
return np.clip(img * scale, 0, 255).astype(np.uint8)''', ("bgr",)),
    "hsv": Tpl(("img",), 1, '''
if img.ndim != 3:
    raise ValueError("HSV filter needs a color image")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
return hsv_mask(hsv, p["h"], p["s"], p["v"])''', ("hsv_mask",)),
    "blur": Tpl(("img",), 1, '''
k, m = p["ksize"], p["method"]
if m == "median":
    return cv2.medianBlur(img, min(k, 255))
if m == "box":
    return cv2.blur(img, (k, k))
return cv2.GaussianBlur(img, (k, k), 0)'''),
    "bilateral": Tpl(("img",), 1, 'return cv2.bilateralFilter(img, p["d"], p["sigma_color"], p["sigma_space"])'),
    "sharpen": Tpl(("img",), 1, '''
blur = cv2.GaussianBlur(img, (0, 0), p["sigma"])
return cv2.addWeighted(img, 1 + p["amount"], blur, -p["amount"], 0)'''),
    "nlmeans": Tpl(("img",), 1, '''
img, size = shrink(img, p["max_side"])
h = p["h"]
if img.ndim == 2:
    return grow(cv2.fastNlMeansDenoising(img, None, h, 7, 21), size)
return grow(cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21), size)''', ("shrink", "grow")),
    "filter2d": Tpl(("img",), 1, '''
text = p["custom"] if p["preset"] == "custom" else KERNELS[p["preset"]]
rows = [[float(v) for v in r.split()] for r in text.split(";") if r.strip()]
if not rows or len({len(r) for r in rows}) != 1:
    raise ValueError("every row of the kernel needs the same number of values")
k = np.array(rows, np.float32) / p["divisor"]
return cv2.filter2D(img, -1, k)''', (), ("KERNELS",)),
    "morph": Tpl(("img",), 1, '''
kernel = cv2.getStructuringElement(MORPH_SHAPES[p["shape"]], (p["ksize"], p["ksize"]))
return cv2.morphologyEx(img, MORPH_OPS[p["op"]], kernel, iterations=p["iterations"])''', (), ("MORPH",)),
    "distance": Tpl(("img",), 1, '''
m = {"l1": cv2.DIST_L1, "l2": cv2.DIST_L2, "chessboard": cv2.DIST_C}[p["metric"]]
d = cv2.distanceTransform((gray(img) > 0).astype(np.uint8), m, 3)
return to_u8(d)''', ("gray", "to_u8")),
    "threshold": Tpl(("img",), 1, '''
m, t = p["method"], p["thresh"]
flags = {"binary": cv2.THRESH_BINARY, "binary_inv": cv2.THRESH_BINARY_INV, "tozero": cv2.THRESH_TOZERO,
         "otsu": cv2.THRESH_BINARY | cv2.THRESH_OTSU, "otsu_inv": cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
         "triangle": cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE}[m]
used, out = cv2.threshold(gray(img), t, 255, flags)
return out''', ("gray",)),
    "adaptive": Tpl(("img",), 1, '''
m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if p["method"] == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
t = cv2.THRESH_BINARY_INV if p["invert"] else cv2.THRESH_BINARY
return cv2.adaptiveThreshold(gray(img), 255, m, t, p["block"], p["c"])''', ("gray",)),
    "canny": Tpl(("img",), 1, 'return cv2.Canny(gray(img), p["t1"], p["t2"], apertureSize=p["aperture"], L2gradient=p["l2"])', ("gray",)),
    "sobel": Tpl(("img",), 1, '''
g = gray(img)

def d(dx, dy):
    if p["kind"] == "scharr":
        return cv2.Scharr(g, cv2.CV_32F, dx, dy)
    return cv2.Sobel(g, cv2.CV_32F, dx, dy, ksize=p["ksize"])
if p["direction"] == "x":
    return to_u8(np.abs(d(1, 0)))
if p["direction"] == "y":
    return to_u8(np.abs(d(0, 1)))
return to_u8(cv2.magnitude(d(1, 0), d(0, 1)))''', ("gray", "to_u8")),
    "laplacian": Tpl(("img",), 1, '''
lap = cv2.Laplacian(gray(img), cv2.CV_32F, ksize=p["ksize"])
return to_u8(np.abs(lap))''', ("gray", "to_u8")),
    "resize": Tpl(("img",), 1, '''
if p["mode"] == "scale":
    return cv2.resize(img, None, fx=p["scale"], fy=p["scale"], interpolation=INTERP[p["interp"]])
return cv2.resize(img, (p["width"], p["height"]), interpolation=INTERP[p["interp"]])''', (), ("INTERP",)),
    "rotate": Tpl(("img",), 1, '''
if p["flip"] != "none":
    img = cv2.flip(img, {"horizontal": 1, "vertical": 0, "both": -1}[p["flip"]])
if p["angle"] % 360 == 0:
    return img
h, w = img.shape[:2]
m = cv2.getRotationMatrix2D((w / 2, h / 2), p["angle"], 1.0)
if not p["expand"]:
    return cv2.warpAffine(img, m, (w, h))
c, s = abs(m[0, 0]), abs(m[0, 1])
nw, nh = int(h * s + w * c), int(h * c + w * s)
m[0, 2] += nw / 2 - w / 2
m[1, 2] += nh / 2 - h / 2
return cv2.warpAffine(img, m, (nw, nh))'''),
    "crop": Tpl(("img",), 1, '''
H, W = img.shape[:2]
x, y = min(p["x"], W - 1), min(p["y"], H - 1)
w = p["w"] or W - x
h = p["h"] or H - y
return img[y:y + h, x:x + w]'''),
    "cropbox": Tpl(("img", "boxes"), 1, '''
if not boxes:
    raise ValueError("no box to crop")
key = {"largest": lambda b: b[2] * b[3], "best_score": lambda b: b[4] if len(b) > 4 else 0, "first": lambda b: 0}[p["pick"]]
b = max(boxes, key=key) if p["pick"] != "first" else boxes[0]
H, W = img.shape[:2]
pad = p["pad"]
x0, y0 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
x1, y1 = min(W, int(b[0] + b[2]) + pad), min(H, int(b[1] + b[3]) + pad)
if x1 <= x0 or y1 <= y0:
    raise ValueError("the box is outside the picture")
return img[y0:y1, x0:x1]'''),
    "contours": Tpl(("mask", "bg"), 3, '''
canvas = bgr(bg).copy() if bg is not None else bgr(mask).copy()
lo, hi = p["min_area"], p["max_area"]
keep, boxes = [], []
for c in external_contours(mask, p["mode"]):
    area = cv2.contourArea(c)
    if area < lo or (hi and area > hi):
        continue
    keep.append(c)
    x, y, w, h = cv2.boundingRect(c)
    boxes.append((x, y, w, h, float(area), ""))
if p["draw_contour"]:
    cv2.drawContours(canvas, keep, -1, (0, 255, 255), 2)
for i, b in enumerate(boxes, 1):
    cv2.rectangle(canvas, (b[0], b[1]), (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 2)
    cv2.putText(canvas, f"#{i} {int(b[4])}", (b[0], max(14, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
cv2.putText(canvas, f"count: {len(boxes)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
return canvas, keep, boxes''', ("bgr", "external_contours")),
    "houghcircles": Tpl(("img",), 2, '''
g = cv2.medianBlur(gray(img), 5)
s = min(1.0, p["max_side"] / max(g.shape[:2])) if p["max_side"] else 1.0
if s < 1.0:
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
found = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, p["dp"], max(1, p["min_dist"] * s), param1=p["param1"],
                         param2=p["param2"], minRadius=int(p["min_r"] * s), maxRadius=int(p["max_r"] * s))
if found is not None and s < 1.0:
    found = found / s
boxes = []
if found is not None:
    for x, y, r in found[0]:
        boxes.append((int(x - r), int(y - r), int(2 * r), int(2 * r), 1.0, "circle"))
out = bgr(img).copy()
if found is not None:
    for x, y, r in found[0]:
        cv2.circle(out, (int(x), int(y)), int(r), (0, 255, 0), 2)
        cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), 3)
return out, boxes''', ("gray", "bgr")),
    "houghlines": Tpl(("img",), 2, '''
found = cv2.HoughLinesP(gray(img), p["rho"], np.deg2rad(p["theta"]), p["threshold"], minLineLength=p["min_len"], maxLineGap=p["max_gap"])
lines = [tuple(float(v) for v in l[0]) for l in found] if found is not None else []
out = bgr(img).copy()
for x1, y1, x2, y2 in lines:
    cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2, cv2.LINE_AA)
return out, lines''', ("gray", "bgr")),
    "components": Tpl(("img",), 2, '''
mask = (gray(img) > 0).astype(np.uint8)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=int(p["connectivity"]))
out = np.zeros((*mask.shape, 3), np.uint8)
boxes = []
for i in range(1, n):
    x, y, w, h, a = (int(v) for v in stats[i])
    if a < p["min_area"]:
        continue
    out[labels == i] = label_color(i)
    boxes.append((x, y, w, h, float(a), ""))
return out, boxes''', ("gray", "label_color")),
    "hull": Tpl(("contours",), 1, "return [cv2.convexHull(c) for c in contours]"),
    "blend": Tpl(("a", "b"), 1, '''
a = bgr(a)
b = bgr(same_size(a, b))
return cv2.addWeighted(a, p["alpha"], b, 1 - p["alpha"], 0)''', ("bgr", "same_size")),
    "absdiff": Tpl(("a", "b"), 1, "return cv2.absdiff(a, same_size(a, b))", ("same_size",)),
    "maskop": Tpl(("a", "b"), 1, '''
a, b = gray(a), gray(same_size(gray(a), b))
return {"and": cv2.bitwise_and, "or": cv2.bitwise_or, "xor": cv2.bitwise_xor,
        "sub": lambda x, y: cv2.bitwise_and(x, cv2.bitwise_not(y))}[p["op"]](a, b)''', ("gray", "same_size")),
    "applymask": Tpl(("img", "mask"), 1, '''
m = (gray(same_size(gray(img), mask)) > 0).astype(np.uint8)
out = img.copy()
outside = m == 0
out[outside] = (img[outside] * p["dim"]).astype(img.dtype)
return out''', ("gray", "same_size")),
    "stack": Tpl(("a", "b", "c"), 1, '''
imgs = [bgr(i) for i in (a, b, c) if i is not None]
ref = imgs[0]
if p["direction"] == "horizontal":
    imgs = [cv2.resize(i, (int(i.shape[1] * ref.shape[0] / i.shape[0]), ref.shape[0])) for i in imgs]
    return cv2.hconcat(imgs)
imgs = [cv2.resize(i, (ref.shape[1], int(i.shape[0] * ref.shape[1] / i.shape[1]))) for i in imgs]
return cv2.vconcat(imgs)''', ("bgr",)),
    "drawboxes": Tpl(("img", "boxes"), 1, 'return draw_boxes(img, boxes, p["thickness"], p["labels"])', ("draw_boxes",)),
    "drawpoints": Tpl(("img", "points"), 1, '''
out = bgr(img).copy()
for i, (x, y) in enumerate(np.asarray(points).reshape(-1, 2)):
    cv2.circle(out, (int(x), int(y)), p["radius"], (0, 0, 255), -1, cv2.LINE_AA)
    if p["number"]:
        cv2.putText(out, str(i), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
return out''', ("bgr",)),
    "drawcontours": Tpl(("img", "contours"), 1, '''
t = p["thickness"]
return cv2.drawContours(bgr(img).copy(), contours, -1, (0, 255, 255), -1 if t == 0 else t)''', ("bgr",)),
    "filterboxes": Tpl(("boxes",), 1, '''
keys = [k.strip().lower() for k in p["label"].split(",") if k.strip()]
out = []
for b in boxes:
    area = b[2] * b[3]
    score = b[4] if len(b) > 4 else 0.0
    label = str(b[5]).lower() if len(b) > 5 else ""
    if keys and not any(k in label for k in keys):
        continue
    if score < p["min_score"] or area < p["min_area"] or (p["max_area"] and area > p["max_area"]):
        continue
    out.append(b)
if p["nms"] < 1.0:
    out = nms_boxes(out, p["nms"])
return out''', ("nms_boxes",)),
    "count": Tpl(("data",), 1, '''
return 1 if isinstance(data, np.ndarray) and data.ndim >= 2 and data.shape[-1] != 2 else len(data)'''),
    "text": Tpl(("img", "v"), 1, '''
txt = p["text"].replace("{v}", "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)))
out = bgr(img).copy()
cv2.putText(out, txt, (p["x"], p["y"]), cv2.FONT_HERSHEY_SIMPLEX, p["scale"], (0, 0, 0), 4, cv2.LINE_AA)
cv2.putText(out, txt, (p["x"], p["y"]), cv2.FONT_HERSHEY_SIMPLEX, p["scale"], (0, 255, 255), 2, cv2.LINE_AA)
return out''', ("bgr",)),
    "template": Tpl(("scene", "tpl_in"), 2, '''
tpl = tpl_in if tpl_in is not None else decode_blob(p["template"])
if tpl is None:
    raise ValueError("no template: connect the second input or put one in the parameters")
if gray(tpl).std() < 1.0:
    raise ValueError("the template is one flat color: there is no texture to match")
g, boxes = gray(scene), []
scales = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4] if p["multiscale"] else [1.0]
for s in scales:
    t = gray(tpl) if s == 1.0 else cv2.resize(gray(tpl), None, fx=s, fy=s)
    th, tw = t.shape[:2]
    if th < 4 or tw < 4 or th > g.shape[0] or tw > g.shape[1]:
        continue
    res = cv2.matchTemplate(g, t, TM_METHODS[p["method"]])
    score = 1 - res if p["method"] == "sqdiff" else res
    ys, xs = np.where(score >= p["threshold"])
    boxes += [(int(x), int(y), tw, th, float(score[y, x]), "") for x, y in zip(xs, ys)]
boxes = sorted(nms_boxes(boxes, p["iou"]), key=lambda b: -b[4])[:p["max_n"]]
return draw_boxes(scene, boxes), boxes''', ("gray", "decode_blob", "nms_boxes", "draw_boxes"), ("TM",)),
    "keypoints": Tpl(("img",), 2, '''
g, m = gray(img), p["method"]
if m == "fast":
    kps = cv2.FastFeatureDetector_create(p["threshold"]).detect(g)
    pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)[:p["n"]]
elif m == "harris":
    r = cv2.cornerHarris(np.float32(g), 2, 3, 0.04)
    ys, xs = np.where(r > r.max() * p["threshold"] / 1000)
    order = np.argsort(r[ys, xs])[::-1][:p["n"]]
    pts = np.stack([xs[order], ys[order]], 1).astype(np.float32)
elif m == "shitomasi":
    c = cv2.goodFeaturesToTrack(g, p["n"], 0.01, 8)
    pts = c.reshape(-1, 2).astype(np.float32) if c is not None else np.zeros((0, 2), np.float32)
else:
    kps = make_detector(m, p["n"]).detect(g, None)
    pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    out = cv2.drawKeypoints(bgr(img), kps, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return out, pts
out = bgr(img).copy()
for x, y in pts:
    cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), 1, cv2.LINE_AA)
return out, pts''', ("gray", "bgr", "make_detector")),
    "framediff": Tpl(("img",), 1, '''
g = gray(img)
if p["blur"] > 1:
    g = cv2.GaussianBlur(g, (p["blur"], p["blur"]), 0)
prev = state.get("prev")
if prev is None or prev.shape != g.shape:
    state["prev"] = g
    return np.zeros_like(g)
mask = cv2.threshold(cv2.absdiff(g, prev), p["threshold"], 255, cv2.THRESH_BINARY)[1]
state["prev"] = g
return mask''', ("gray",), (), True),
    "bgsub": Tpl(("img",), 1, '''
key = (p["method"], p["history"], p["threshold"], p["shadows"])
if state.get("bg") is None or key != state.get("key"):
    m = p["method"]
    if m == "mog2":
        state["bg"] = cv2.createBackgroundSubtractorMOG2(p["history"], p["threshold"], p["shadows"])
    elif m == "knn":
        state["bg"] = cv2.createBackgroundSubtractorKNN(p["history"], p["threshold"] * 25, p["shadows"])
    elif m == "cnt":
        state["bg"] = cv2.bgsegm.createBackgroundSubtractorCNT()
    else:
        state["bg"] = cv2.bgsegm.createBackgroundSubtractorGSOC()
    state["key"] = key
mask = state["bg"].apply(bgr(img), learningRate=p["lr"])
return cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]      # 127 is shadow; keep only the foreground at 255''', ("bgr",), (), True),
}

SOURCES = ("file", "camera")            # exported as readers in main()
UNSUPPORTED_OK = set()                  # node types the exporter knowingly leaves out (everything not in TEMPLATES or SOURCES is left out anyway)


def supported_types() -> set[str]:
    return set(TEMPLATES) | set(SOURCES)


def _var(node_id: str) -> str:
    return "n_" + re.sub(r"\W", "_", node_id)


def _fn(node_id: str) -> str:
    return "node_" + re.sub(r"\W", "_", node_id)


def _indent(text: str, n: int = 4) -> str:
    return "\n".join((" " * n + line) if line.strip() else "" for line in text.split("\n"))


def _need(helpers: set, name: str):
    """Add a helper and, first, the helpers it needs."""
    if name in helpers:
        return
    for dep in HELPERS[name][1]:
        if dep not in CONSTS:
            _need(helpers, dep)
    helpers.add(name)


class Result:
    def __init__(self, code: str, skipped: list[tuple[str, str]], exported: list[str]):
        self.code, self.skipped, self.exported = code, skipped, exported      # skipped: [(node id, node type)]


def export(graph: Graph) -> Result:
    """The script for the flow, with the lists of exported and skipped nodes."""
    order = graph.topo_order()
    incoming: dict[str, dict[int, tuple[str, int]]] = {n: {} for n in graph.nodes}
    for s, sp, d, dp in graph.edges:
        incoming[d][dp] = (s, sp)
    helpers: set[str] = set()
    consts: list[str] = []
    param_lines, funcs, flow = [], [], []
    skipped, exported, sources = [], [], []
    for nid in order:
        node = graph.nodes[nid]
        t = node.TYPE
        v = _var(nid)
        n_out = max(len(node.OUTPUTS), 1)
        outs = [f"{v}_{i}" for i in range(n_out)]
        ins = []
        for i in range(len(node.INPUTS)):
            src = incoming[nid].get(i)
            ins.append(f"{_var(src[0])}_{src[1]}" if src else "None")
        title = f"{node.TITLE} ({t}, id {nid})"
        if t in SOURCES:
            exported.append(nid)
            sources.append((nid, t, dict(node.params)))
            flow.append(f"    # {title}\n    {outs[0]} = frames.get({nid!r})")
            continue
        if node.bypass:                                                      # a disabled node passes its first input image on (see Graph._passthrough)
            first = next((x for (_n, tp), x in zip(node.INPUTS, ins) if tp == "image" and x != "None"), "None")
            vals = [first if tp == "image" else "None" for _n, tp in node.OUTPUTS] or ["None"]
            flow.append(f"    # {title} is disabled: passes its input through\n    " + ", ".join(outs) + " = " + ", ".join(vals))
            continue
        tpl = TEMPLATES.get(t)
        if tpl is None:
            skipped.append((nid, t))
            flow.append(f"    # {title}: NOT EXPORTED (not supported by the exporter); its outputs are None\n    " + " = ".join(outs) + " = None")
            continue
        exported.append(nid)
        for h in tpl.helpers:
            _need(helpers, h)
        for c in tpl.consts:
            if c not in consts:
                consts.append(c)
        pname = "PARAMS_" + re.sub(r"\W", "_", nid).upper()
        param_lines.append(f"{pname} = {node.params!r}          # {title}")
        args = ", ".join(tpl.args) + (", state" if tpl.state else "")
        fn = _fn(nid)
        funcs.append(f"def {fn}({args}):\n    p = {pname}\n" + _indent(tpl.body) + "\n")
        call_args = ", ".join(ins) + (f", _STATE.setdefault({nid!r}, {{}})" if tpl.state else "")
        required = [x for x in ins[:node.REQUIRED] if x != "None"]
        missing = any(x == "None" for x in ins[:node.REQUIRED])
        lhs = ", ".join(outs)
        none_rhs = ", ".join(["None"] * n_out) if n_out > 1 else "None"
        if missing:                                                          # a required input is not connected: SeeLab does not run the node either
            flow.append(f"    # {title}: a required input is not connected, so it does not run\n    {lhs} = {none_rhs}")
        elif required:
            cond = " and ".join(f"{x} is not None" for x in required)
            none_part = f"({none_rhs})" if n_out > 1 else "None"
            flow.append(f"    # {title}\n    {lhs} = {fn}({call_args}) if {cond} else {none_part}")
        else:
            flow.append(f"    # {title}\n    {lhs} = {fn}({call_args})")
    code = _assemble(helpers, consts, param_lines, funcs, flow, sources, skipped, graph, order)
    return Result(code, skipped, exported)


def _assemble(helpers, consts, param_lines, funcs, flow, sources, skipped, graph, order) -> str:
    uses_b64 = "decode_blob" in helpers
    uses_zlib = "label_color" in helpers
    out = ['"""Generated by SeeLab: this flow as a Python script (needs only opencv-python and numpy).',
           "",
           "Run it:   python this_script.py --input picture_or_video.mp4 [--show] [--out result.png]",
           "Use it:   from this_script import run_flow;  results = run_flow(frame)   # results[\"<node id>.<output number>\"]",
           "Change a node by editing its PARAMS_<ID> dictionary below."]
    if skipped:
        out += ["", "NOT EXPORTED (not supported by the exporter, their outputs are None and nodes that need them do not run):"]
        out += [f"    {nid}  ({t})" for nid, t in skipped]
    out += ['"""', "import argparse"]
    if uses_b64:
        out.append("import base64")
    out += ["import os", "import sys"]
    if uses_zlib:
        out.append("import zlib")
    out += ["", "import cv2", "import numpy as np", "", "_STATE = {}                  # per-node memory of the nodes that need the previous frame", "", ""]
    if consts or helpers:
        out.append("# " + "-" * 30 + " helpers " + "-" * 30)
    for c in consts:
        out.append(CONSTS[c]().rstrip("\n"))
    if "label_color" in helpers and "PALETTE" not in consts:
        out.append(CONSTS["PALETTE"]().rstrip("\n"))
    if consts or "label_color" in helpers:
        out.append("")
    ordered = []
    for name in HELPERS:                                               # a stable order that already has dependencies first
        if name in helpers:
            ordered.append(name)
    for name in ordered:
        out += ["", HELPERS[name][0].rstrip("\n"), ""]
    out += ["", "# " + "-" * 30 + " parameters (edit here) " + "-" * 30, *param_lines, "", "",
            "# " + "-" * 30 + " one function per node " + "-" * 30, ""]
    out += [f.rstrip("\n") + "\n\n" for f in funcs]
    src_ids = [s[0] for s in sources]
    out += ["# " + "-" * 30 + " the flow " + "-" * 30, "",
            f"SOURCE_IDS = {src_ids!r}", "",
            "def run_flow(frames):",
            '    """Run the whole flow once. frames: the picture (numpy array) when the flow has one source, or {source node id: picture}."""',
            "    if isinstance(frames, np.ndarray):",
            "        frames = {SOURCE_IDS[0]: frames}",
            *flow]
    results = []
    for nid in order:
        node = graph.nodes[nid]
        for i in range(max(len(node.OUTPUTS), 1)):
            results.append(f"        {f'{nid}.{i}'!r}: {_var(nid)}_{i},")
    out += ["    return {", *results, "    }", "", ""]
    out.append(_main_code(sources, graph, order))
    return "\n".join(out).replace("\n\n\n\n", "\n\n\n") + "\n"


def _main_code(sources, graph, order) -> str:
    lines = [f"SOURCES = {[(s[0], s[1], s[2]) for s in sources]!r}      # (node id, kind, parameters) of the flow's sources", "",
             "IMAGE_EXTS = (\".png\", \".jpg\", \".jpeg\", \".bmp\", \".tif\", \".tiff\", \".webp\")", "", "",
             "class Reader:",
             '    """One source: an image (read once), a video file or a camera."""',
             "",
             "    def __init__(self, kind, params, override=None):",
             "        self.image, self.cap = None, None",
             '        target = override if override is not None else (params.get("path") if kind == "file" else params.get("device", 0))',
             '        if kind == "file" and os.path.splitext(str(target))[1].lower() in IMAGE_EXTS:',
             "            self.image = cv2.imdecode(np.fromfile(str(target), np.uint8), cv2.IMREAD_COLOR)",
             "            if self.image is None:",
             '                raise FileNotFoundError(f"cannot read {target}")',
             "        else:",
             "            self.cap = cv2.VideoCapture(int(target) if str(target).isdigit() else str(target))",
             "            if not self.cap.isOpened():",
             '                raise RuntimeError(f"cannot open {target}")',
             '            if kind == "camera":',
             '                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, params.get("width", 640))',
             '                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, params.get("height", 480))',
             "",
             "    @property",
             "    def is_still(self):",
             "        return self.image is not None",
             "",
             "    def read(self):",
             '        """The next frame, or None when a video has ended."""',
             "        if self.image is not None:",
             "            return self.image.copy()",
             "        ok, frame = self.cap.read()",
             "        return frame if ok else None",
             "",
             "    def close(self):",
             "        if self.cap is not None:",
             "            self.cap.release()",
             "", "",
             "def last_image(results):",
             '    """The first image of the last node that nothing else uses (what main() shows or saves)."""',
             "    for key in reversed(list(results)):",
             "        v = results[key]",
             "        if isinstance(v, np.ndarray) and v.ndim in (2, 3) and v.shape[-1] != 2:",
             "            return v if v.ndim == 3 else cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)",
             "    return None",
             "", "",
             "def main():",
             "    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])",
             '    ap.add_argument("--input", help="picture, video file or camera number; replaces the first source of the flow")',
             '    ap.add_argument("--show", action="store_true", help="show the result in a window (q quits)")',
             '    ap.add_argument("--out", help="save the last result image to this file (a picture) or write every frame to it (a video, .mp4/.avi)")',
             "    args = ap.parse_args()",
             "    if not SOURCES:",
             '        sys.exit("this flow has no source node: call run_flow(frame) from your own code")',
             "    readers = {sid: Reader(kind, params, args.input if i == 0 else None) for i, (sid, kind, params) in enumerate(SOURCES)}",
             "    writer, n = None, 0",
             "    try:",
             "        while True:",
             "            frames = {sid: r.read() for sid, r in readers.items()}",
             "            if any(f is None for f in frames.values()):",
             "                break",
             "            results = run_flow(frames)",
             "            shown = last_image(results)",
             "            n += 1",
             "            if shown is not None and args.out:",
             '                if args.out.lower().endswith((".mp4", \".avi\")):',
             "                    if writer is None:",
             '                        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (shown.shape[1], shown.shape[0]))',
             "                    writer.write(shown)",
             "                else:",
             "                    cv2.imencode(os.path.splitext(args.out)[1] or \".png\", shown)[1].tofile(args.out)",
             "            if args.show and shown is not None:",
             '                cv2.imshow("flow", shown)',
             '                if cv2.waitKey(1 if not all(r.is_still for r in readers.values()) else 0) & 0xFF == ord("q"):',
             "                    break",
             "            if all(r.is_still for r in readers.values()):",
             "                break                                                  # only pictures: one pass is the whole job",
             "    finally:",
             "        for r in readers.values():",
             "            r.close()",
             "        if writer is not None:",
             "            writer.release()",
             "        cv2.destroyAllWindows()",
             '    print(f"processed {n} frame(s)")',
             "", "",
             'if __name__ == "__main__":',
             "    main()"]
    return "\n".join(lines)
