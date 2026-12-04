"""Export a flow as a stand-alone Python script that needs only OpenCV and NumPy (no SeeLab), for pasting into a robot or other project.

The goal is a script a person can keep maintaining, so it is written like hand-written code and not like a dump:
    one function per node   named <type>_<number> (blur_1, hsv_1, contours_1), with a docstring saying what it is
    no dead code            the node's settings are written into the function: a Gaussian blur of 5 is one cv2.GaussianBlur(img, (5, 5), 0), the median
                            and box branches of the node are not there; the numbers sit where they are used, with keyword names where OpenCV has them
    run_flow                reads top to bottom in the order of the flow: blur_1_image = blur_1(source_1_image) ...; its result dict is keyed by those names
    helpers                 only the few small helper functions the nodes in the flow use (gray, bgr, draw_boxes ...)
    main                    reads the source(s) of the flow (picture, video file or camera) and can show or save the result
    layout                  PEP 8 spacing, no line over 120 characters, no unused import (tests check these)
Nodes the exporter does not support (deep learning, MediaPipe, packages beyond OpenCV and NumPy) get a stub function marked TODO that returns None; nodes that need
their output are skipped (a guard in run_flow), the same way SeeLab skips a node whose input is missing. export() returns the list so the UI can tell the user.

Faithfulness: every node body is the node's own process() with the settings fixed; tests/test_pyexport.py runs the real flow and the script on the same pictures
and demands identical results for every output of every node, for every option of every choice setting.
Differences on purpose: an error inside a node raises (SeeLab shows it on the node and goes on); the label colors of boxes use a stable hash (SeeLab's change from run to
run); state of nodes that need the previous frame lives in a module-level dict next to the node function, so one script handles one video.
shortcut: this is a table of node writers (EMITTERS), not a general compiler; a new node needs a writer here to be exportable, and a test fails until it has one
or is named as knowingly left out.
"""
import re

from .graph import Graph
from .nodes import util


class Emit:
    """The code of one node: argument names, body lines, a short description, and what it needs (helpers, module-level lines, contrib build, state)."""

    def __init__(self, args, body, doc="", helpers=(), module=(), contrib=False, state=False):
        self.args, self.body, self.doc = tuple(args), list(body), doc
        self.helpers, self.module, self.contrib, self.state = tuple(helpers), list(module), contrib, state


class Ctx:
    """What a writer may use: the function name, and the name of the node's state dict."""

    def __init__(self, fn):
        self.fn = fn
        self.state = f"{fn}_state"


# ---------------------------------------------------------------- helpers copied into the script when used
HELPERS = {
    "gray": ('def gray(img):\n    """Any image -> a single channel."""\n    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)\n', ()),
    "bgr": ('def bgr(img):\n    """Any image -> three channels (BGR); a single channel is replicated."""\n'
            '    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img\n', ()),
    "to_u8": ('def to_u8(a):\n    """Any numeric array -> uint8 stretched to 0..255."""\n'
              '    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)\n', ()),
    "shrink": ('''def shrink(img, max_side):
    """Scale an image down so that its longer side is at most max_side. Returns (image, original (h, w) or None)."""
    h, w = img.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return img, None
    k = max_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA), (h, w)
''', ()),
    "grow": ('''def grow(img, size):
    """Undo shrink(): scale back to the original (h, w)."""
    if size is None:
        return img
    return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
''', ()),
    "nms_boxes": ('''def nms_boxes(boxes, iou=0.5):
    """Non-maximum suppression of boxes (x, y, w, h, score, label): the highest scores win."""
    if not boxes:
        return []
    rects = [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes]
    scores = [float(b[4]) if len(b) > 4 else 1.0 for b in boxes]
    keep = cv2.dnn.NMSBoxes(rects, scores, 0.0, iou)
    return [boxes[i] for i in np.array(keep).reshape(-1)]
''', ()),
    "label_color": ('''def label_color(label):
    """A fixed color per label."""
    if label in ("", None):
        return PALETTE[0]
    return PALETTE[zlib.crc32(str(label).encode("utf-8")) % len(PALETTE)]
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
            text = f"{label} {score:.2f}" if score else str(label)
            cv2.putText(out, text, (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
''', ("bgr", "label_color")),
    "decode_png": ('def decode_png(text):\n    """A base64 PNG string -> image."""\n'
                   '    return cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_UNCHANGED)\n', ()),
    "same_size": ('''def same_size(a, b):
    """Resize b to the size of a and give it the channel count of a."""
    if b.shape[:2] != a.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    if a.ndim == 3 and b.ndim == 2:
        b = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    elif a.ndim == 2 and b.ndim == 3:
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return b
''', ()),
    "poly_boxes": ('''def poly_boxes(img, polys, labels):
    """Draw polygons (four corners) with their labels and return (image, boxes)."""
    out, boxes = bgr(img).copy(), []
    for pts, label in zip(polys, labels):
        pi = np.asarray(pts, np.float32).reshape(-1, 2).astype(np.int32)
        cv2.polylines(out, [pi.reshape(-1, 1, 2)], True, (0, 255, 0), 2, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(pi)
        boxes.append((x, y, w, h, 1.0, str(label)))
        cv2.putText(out, str(label), (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2, cv2.LINE_AA)
    return out, boxes
''', ("bgr",)),
}

def _palette_lines() -> str:
    """The box color palette as a wrapped list (four colors a line)."""
    colors = [repr(c) for c in util._PALETTE]
    rows = [", ".join(colors[i:i + 4]) + "," for i in range(0, len(colors), 4)]
    return "PALETTE = [" + "\n" + "\n".join("    " + r for r in rows) + "\n]"


MODULE_CONSTS = {"PALETTE": _palette_lines}

# OpenCV color conversions by name (what the cvtcolor, split and inrange nodes use)
_CONV = {"hsv": "cv2.COLOR_BGR2HSV", "lab": "cv2.COLOR_BGR2LAB", "ycrcb": "cv2.COLOR_BGR2YCrCb", "rgb": "cv2.COLOR_BGR2RGB",
         "hls": "cv2.COLOR_BGR2HLS", "luv": "cv2.COLOR_BGR2LUV"}
_INTERP = {"linear": "cv2.INTER_LINEAR", "nearest": "cv2.INTER_NEAREST", "area": "cv2.INTER_AREA", "cubic": "cv2.INTER_CUBIC"}
_KERNELS = {"sharpen": "0 -1 0; -1 5 -1; 0 -1 0", "emboss": "-2 -1 0; -1 1 1; 0 1 2", "edge": "-1 -1 -1; -1 8 -1; -1 -1 -1",
            "ridge": "0 -1 0; -1 4 -1; 0 -1 0", "box3": "1 1 1; 1 1 1; 1 1 1"}
_MORPH_OPS = {"open": "MORPH_OPEN", "close": "MORPH_CLOSE", "erode": "MORPH_ERODE", "dilate": "MORPH_DILATE", "gradient": "MORPH_GRADIENT",
              "tophat": "MORPH_TOPHAT", "blackhat": "MORPH_BLACKHAT"}


def _b64_lines(name: str, text: str) -> list[str]:
    """A long base64 string as a tidy parenthesised constant (lines of 76 characters)."""
    if not text:
        return [f"{name} = ''"]
    parts = [text[i:i + 76] for i in range(0, len(text), 76)]
    return [f"{name} = ("] + [f"    {part!r}" for part in parts] + [")"]


# ---------------------------------------------------------------- the writers: one per node type, each takes the settings p and the context c
def w_cvtcolor(p, c):
    if p["to"] == "gray":
        return Emit(("img",), ["return gray(img)"], "convert to gray", ("gray",))
    return Emit(("img",), [f"return cv2.cvtColor(bgr(img), {_CONV[p['to']]})"], f"convert to {p['to']}", ("bgr",))


def w_split(p, c):
    body = ["img = bgr(img)"]
    if p["space"] != "bgr":
        body.append(f"img = cv2.cvtColor(img, {_CONV[p['space']]})")
    body.append("return tuple(cv2.split(img))")
    return Emit(("img",), body, f"split into the three channels of {p['space']}", ("bgr",))


def w_inrange(p, c):
    body = ["img = bgr(img)"]
    if p["space"] != "bgr":
        body.append(f"img = cv2.cvtColor(img, {_CONV[p['space']]})")
    lo, hi = (p["c1"][0], p["c2"][0], p["c3"][0]), (p["c1"][1], p["c2"][1], p["c3"][1])
    body.append(f"return cv2.inRange(img, {lo}, {hi})")
    return Emit(("img",), body, f"mask of the pixels inside a range in {p['space']}", ("bgr",))


def w_equalize(p, c):
    return Emit(("img",), ["if img.ndim == 2:", "    return cv2.equalizeHist(img)", "ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)",
                           "ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])", "return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)"], "equalize the histogram")


def w_clahe(p, c):
    return Emit(("img",), [f"clahe = cv2.createCLAHE(clipLimit={p['clip']!r}, tileGridSize=({p['tile']}, {p['tile']}))", "if img.ndim == 2:",
                           "    return clahe.apply(img)", "lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)", "lab[..., 0] = clahe.apply(lab[..., 0])",
                           "return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)"], "local contrast (CLAHE)")


def w_brightness(p, c):
    body = [f"out = cv2.convertScaleAbs(img, alpha={p['alpha']!r}, beta={p['beta']!r})"]
    if p["gamma"] != 1.0:
        body += [f"lut = (np.linspace(0, 1, 256) ** (1.0 / {p['gamma']!r}) * 255).astype(np.uint8)", "out = cv2.LUT(out, lut)"]
    body.append("return out")
    return Emit(("img",), body, "brightness, contrast and gamma")


def w_normalize(p, c):
    return Emit(("img",), ["return to_u8(img)"], "stretch the values to 0..255", ("to_u8",))


def w_invert(p, c):
    return Emit(("img",), ["return cv2.bitwise_not(img)"], "invert")


def w_whitebalance(p, c):
    return Emit(("img",), ["img = bgr(img).astype(np.float32)", "means = img.reshape(-1, 3).mean(0)", "scale = means.mean() / np.maximum(means, 1e-6)",
                           "return np.clip(img * scale, 0, 255).astype(np.uint8)"], "gray-world white balance", ("bgr",))


def w_hsv(p, c):
    (hl, hh), (sl, sh), (vl, vh) = p["h"], p["s"], p["v"]
    body = ["if img.ndim != 3:", '    raise ValueError("an HSV filter needs a color image")', "hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)"]
    if hl <= hh:
        body.append(f"return cv2.inRange(hsv, ({hl}, {sl}, {vl}), ({hh}, {sh}, {vh}))")
        doc = f"mask of hue {hl}..{hh}, saturation {sl}..{sh}, value {vl}..{vh}"
    else:                                             # the hue range wraps around 179 -> 0 (reds)
        body += [f"low = cv2.inRange(hsv, ({hl}, {sl}, {vl}), (179, {sh}, {vh}))", f"high = cv2.inRange(hsv, (0, {sl}, {vl}), ({hh}, {sh}, {vh}))",
                 "return cv2.bitwise_or(low, high)"]
        doc = f"mask of hue {hl}..179 and 0..{hh} (wraps around), saturation {sl}..{sh}, value {vl}..{vh}"
    return Emit(("img",), body, doc)


def w_blur(p, c):
    k, m = p["ksize"], p["method"]
    if m == "median":
        return Emit(("img",), [f"return cv2.medianBlur(img, {min(k, 255)})"], f"median blur, kernel {k}")
    if m == "box":
        return Emit(("img",), [f"return cv2.blur(img, ({k}, {k}))"], f"box blur, kernel {k}")
    return Emit(("img",), [f"return cv2.GaussianBlur(img, ({k}, {k}), 0)"], f"Gaussian blur, kernel {k}")


def w_bilateral(p, c):
    return Emit(("img",), [f"return cv2.bilateralFilter(img, {p['d']}, {p['sigma_color']!r}, {p['sigma_space']!r})"], "edge-preserving smoothing")


def w_sharpen(p, c):
    return Emit(("img",), [f"blurred = cv2.GaussianBlur(img, (0, 0), {p['sigma']!r})",
                           f"return cv2.addWeighted(img, {1 + p['amount']!r}, blurred, {-p['amount']!r}, 0)"], "unsharp mask")


def w_nlmeans(p, c):
    h, ms = p["h"], p["max_side"]
    if ms > 0:
        body = [f"img, size = shrink(img, {ms})", "if img.ndim == 2:", f"    return grow(cv2.fastNlMeansDenoising(img, None, {h!r}, 7, 21), size)",
                f"return grow(cv2.fastNlMeansDenoisingColored(img, None, {h!r}, {h!r}, 7, 21), size)"]
        return Emit(("img",), body, "non-local means denoising (on a reduced copy)", ("shrink", "grow"))
    body = ["if img.ndim == 2:", f"    return cv2.fastNlMeansDenoising(img, None, {h!r}, 7, 21)", f"return cv2.fastNlMeansDenoisingColored(img, None, {h!r}, {h!r}, 7, 21)"]
    return Emit(("img",), body, "non-local means denoising")


def w_meanshift(p, c):
    ms = p["max_side"]
    if ms > 0:
        return Emit(("img",), [f"img, size = shrink(bgr(img), {ms})", f"return grow(cv2.pyrMeanShiftFiltering(img, {p['sp']!r}, {p['sr']!r}), size)"],
                    "mean-shift smoothing (on a reduced copy)", ("bgr", "shrink", "grow"))
    return Emit(("img",), [f"return cv2.pyrMeanShiftFiltering(bgr(img), {p['sp']!r}, {p['sr']!r})"], "mean-shift smoothing", ("bgr",))


def w_filter2d(p, c):
    text = p["custom"] if p["preset"] == "custom" else _KERNELS[p["preset"]]
    rows = [[float(v) for v in r.split()] for r in text.split(";") if r.strip()]
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError("every row of the kernel needs the same number of values")
    kernel = "[" + ", ".join("[" + ", ".join(repr(v) for v in r) + "]" for r in rows) + "]"
    return Emit(("img",), [f"kernel = np.array({kernel}, np.float32) / {p['divisor']!r}", "return cv2.filter2D(img, -1, kernel)"], f"convolution ({p['preset']} kernel)")


def w_morph(p, c):
    return Emit(("img",), [f"kernel = cv2.getStructuringElement(cv2.MORPH_{p['shape'].upper()}, ({p['ksize']}, {p['ksize']}))",
                           f"return cv2.morphologyEx(img, cv2.{_MORPH_OPS[p['op']]}, kernel, iterations={p['iterations']})"], f"{p['op']} with a {p['shape']} kernel of {p['ksize']}, {p['iterations']} time(s)")


def w_distance(p, c):
    flag = {"l1": "cv2.DIST_L1", "l2": "cv2.DIST_L2", "chessboard": "cv2.DIST_C"}[p["metric"]]
    return Emit(("img",), [f"dist = cv2.distanceTransform((gray(img) > 0).astype(np.uint8), {flag}, 3)", "return to_u8(dist)"],
                "distance to the nearest zero pixel", ("gray", "to_u8"))


def w_skeleton(p, c):
    return Emit(("img",), ["return cv2.ximgproc.thinning((gray(img) > 0).astype(np.uint8) * 255)"], "thin shapes to one-pixel skeletons", ("gray",), contrib=True)


def w_threshold(p, c):
    flags = {"binary": "cv2.THRESH_BINARY", "binary_inv": "cv2.THRESH_BINARY_INV", "tozero": "cv2.THRESH_TOZERO", "otsu": "cv2.THRESH_BINARY | cv2.THRESH_OTSU",
             "otsu_inv": "cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU", "triangle": "cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE"}[p["method"]]
    return Emit(("img",), [f"return cv2.threshold(gray(img), {p['thresh']}, 255, {flags})[1]"], f"threshold ({p['method']})", ("gray",))


def w_adaptive(p, c):
    m = "cv2.ADAPTIVE_THRESH_GAUSSIAN_C" if p["method"] == "gaussian" else "cv2.ADAPTIVE_THRESH_MEAN_C"
    t = "cv2.THRESH_BINARY_INV" if p["invert"] else "cv2.THRESH_BINARY"
    return Emit(("img",), [f"return cv2.adaptiveThreshold(gray(img), 255, {m}, {t}, {p['block']}, {p['c']})"], "adaptive threshold", ("gray",))


def w_canny(p, c):
    return Emit(("img",), [f"return cv2.Canny(gray(img), {p['t1']}, {p['t2']}, apertureSize={p['aperture']}, L2gradient={p['l2']})"], "Canny edges", ("gray",))


def w_sobel(p, c):
    def deriv(dx, dy):
        return f"cv2.Scharr(g, cv2.CV_32F, {dx}, {dy})" if p["kind"] == "scharr" else f"cv2.Sobel(g, cv2.CV_32F, {dx}, {dy}, ksize={p['ksize']})"
    body = ["g = gray(img)"]
    if p["direction"] == "x":
        body.append(f"return to_u8(np.abs({deriv(1, 0)}))")
    elif p["direction"] == "y":
        body.append(f"return to_u8(np.abs({deriv(0, 1)}))")
    else:
        body.append(f"return to_u8(cv2.magnitude({deriv(1, 0)}, {deriv(0, 1)}))")
    return Emit(("img",), body, f"{p['kind']} gradient ({p['direction']})", ("gray", "to_u8"))


def w_laplacian(p, c):
    return Emit(("img",), [f"return to_u8(np.abs(cv2.Laplacian(gray(img), cv2.CV_32F, ksize={p['ksize']})))"], "Laplacian edges", ("gray", "to_u8"))


def w_lsd(p, c):
    body = ["detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)", "found = detector.detect(gray(img))[0]", "lines = []", "out = bgr(img).copy()",
            "for line in (found.reshape(-1, 4) if found is not None else []):",
            f"    if np.hypot(line[2] - line[0], line[3] - line[1]) >= {p['min_len']!r}:",
            "        lines.append(tuple(float(v) for v in line))",
            "        cv2.line(out, (int(line[0]), int(line[1])), (int(line[2]), int(line[3])), (0, 200, 0), 1, cv2.LINE_AA)", "return out, lines"]
    return Emit(("img",), body, "line segment detector", ("gray", "bgr"))


def w_resize(p, c):
    flag = _INTERP[p["interp"]]
    if p["mode"] == "scale":
        return Emit(("img",), [f"return cv2.resize(img, None, fx={p['scale']!r}, fy={p['scale']!r}, interpolation={flag})"], f"scale by {p['scale']}")
    return Emit(("img",), [f"return cv2.resize(img, ({p['width']}, {p['height']}), interpolation={flag})"], f"resize to {p['width']}x{p['height']}")


def w_rotate(p, c):
    body = []
    if p["flip"] != "none":
        body.append(f"img = cv2.flip(img, {({'horizontal': 1, 'vertical': 0, 'both': -1})[p['flip']]})")
    if p["angle"] % 360 == 0:
        body.append("return img")
    else:
        body += ["h, w = img.shape[:2]", f"m = cv2.getRotationMatrix2D((w / 2, h / 2), {p['angle']!r}, 1.0)"]
        if not p["expand"]:
            body.append("return cv2.warpAffine(img, m, (w, h))")
        else:
            body += ["c, s = abs(m[0, 0]), abs(m[0, 1])", "new_w, new_h = int(h * s + w * c), int(h * c + w * s)", "m[0, 2] += new_w / 2 - w / 2",
                     "m[1, 2] += new_h / 2 - h / 2", "return cv2.warpAffine(img, m, (new_w, new_h))"]
    return Emit(("img",), body, f"rotate by {p['angle']} degrees, flip {p['flip']}")


def w_crop(p, c):
    return Emit(("img",), ["height, width = img.shape[:2]", f"x, y = min({p['x']}, width - 1), min({p['y']}, height - 1)",
                           f"w = {p['w'] or 'width - x'}", f"h = {p['h'] or 'height - y'}", "return img[y:y + h, x:x + w]"], "crop a rectangle")


def w_cropbox(p, c):
    pick = {"largest": "max(boxes, key=lambda b: b[2] * b[3])", "best_score": "max(boxes, key=lambda b: b[4] if len(b) > 4 else 0)", "first": "boxes[0]"}[p["pick"]]
    pad = p["pad"]
    body = ["if not boxes:", '    raise ValueError("no box to crop")', f"b = {pick}", "height, width = img.shape[:2]",
            f"x0, y0 = max(0, int(b[0]) - {pad}), max(0, int(b[1]) - {pad})", f"x1, y1 = min(width, int(b[0] + b[2]) + {pad}), min(height, int(b[1] + b[3]) + {pad})",
            "if x1 <= x0 or y1 <= y0:", '    raise ValueError("the box is outside the picture")', "return img[y0:y1, x0:x1]"]
    return Emit(("img", "boxes"), body, f"crop the {p['pick']} box")


def w_perspective(p, c):
    src = [[p[f"x{i}"], p[f"y{i}"]] for i in range(1, 5)]
    ow, oh = p["out_w"], p["out_h"]
    return Emit(("img",), [f"src = np.float32({src})", f"dst = np.float32([[0, 0], [{ow}, 0], [{ow}, {oh}], [0, {oh}]])",
                           "m = cv2.getPerspectiveTransform(src, dst)", f"return cv2.warpPerspective(img, m, ({ow}, {oh}))"], "straighten a four-corner area")


def w_contours(p, c):
    mode = {"external": "cv2.RETR_EXTERNAL", "list": "cv2.RETR_LIST", "tree": "cv2.RETR_TREE"}[p["mode"]]
    lo, hi = p["min_area"], p["max_area"]
    body = ["canvas = bgr(bg).copy() if bg is not None else bgr(mask).copy()", "keep, boxes = [], []",
            f"for contour in cv2.findContours(gray(mask), {mode}, cv2.CHAIN_APPROX_SIMPLE)[0]:", "    area = cv2.contourArea(contour)",
            f"    if area < {lo}" + (f" or area > {hi}:" if hi else ":"), "        continue", "    keep.append(contour)", "    x, y, w, h = cv2.boundingRect(contour)",
            '    boxes.append((x, y, w, h, float(area), ""))']
    if p["draw_contour"]:
        body.append("cv2.drawContours(canvas, keep, -1, (0, 255, 255), 2)")
    body += ["for i, b in enumerate(boxes, 1):", "    cv2.rectangle(canvas, (b[0], b[1]), (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 2)",
             '    cv2.putText(canvas, f"#{i} {int(b[4])}", (b[0], max(14, b[1] - 6)),',
             "                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)",
             'cv2.putText(canvas, f"count: {len(boxes)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)', "return canvas, keep, boxes"]
    return Emit(("mask", "bg"), body, f"find shapes in a mask (area {lo}" + (f"..{hi}" if hi else " and up") + ")", ("gray", "bgr"))


def w_hull(p, c):
    return Emit(("contours",), ["return [cv2.convexHull(contour) for contour in contours]"], "convex hull of each contour")


def w_minrect(p, c):
    body = ["canvas = bgr(bg).copy() if bg is not None else np.zeros((480, 640, 3), np.uint8)", "out = []", "for contour in contours:",
            f"    if cv2.contourArea(contour) < {p['min_area']}:", "        continue", "    rect = cv2.minAreaRect(contour)",
            "    box = cv2.boxPoints(rect).astype(np.int32).reshape(-1, 1, 2)", "    out.append(box)", "    cv2.polylines(canvas, [box], True, (0, 200, 0), 2)",
            "    corner = tuple(int(v) for v in rect[0])",
            '    cv2.putText(canvas, f"{rect[2]:.0f}deg", corner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)',
            "return canvas, out"]
    return Emit(("contours", "bg"), body, "minimum-area rotated rectangles", ("bgr",))


def w_shapes(p, c):
    body = ["canvas = bgr(bg).copy() if bg is not None else np.zeros((480, 640, 3), np.uint8)", "boxes = []", "for contour in contours:",
            "    perimeter = cv2.arcLength(contour, True)", "    area = cv2.contourArea(contour)", "    if perimeter == 0:", "        continue",
            "    circularity = 4 * np.pi * area / (perimeter * perimeter)",
            f"    corners = len(cv2.approxPolyDP(contour, {p['epsilon']!r} / 100 * perimeter, True))", "    x, y, w, h = cv2.boundingRect(contour)",
            f"    if circularity >= {p['circle']!r} and corners > 5:", '        name = "circle"', "    elif corners == 3:", '        name = "triangle"',
            "    elif corners == 4:", '        name = "square" if 0.9 <= w / max(h, 1) <= 1.1 else "rectangle"', "    elif corners == 5:", '        name = "pentagon"',
            "    else:", '        name = f"{corners}-gon"', "    boxes.append((x, y, w, h, float(circularity), name))", "return draw_boxes(canvas, boxes), boxes"]
    return Emit(("contours", "bg"), body, "name the shape of each contour (circle, triangle, square ...)", ("bgr", "draw_boxes"))


def w_houghcircles(p, c):
    body = ["g = cv2.medianBlur(gray(img), 5)"]
    if p["max_side"]:
        body += [f"scale = min(1.0, {p['max_side']} / max(g.shape[:2]))", "if scale < 1.0:", "    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)"]
    else:
        body.append("scale = 1.0")
    body += [f"found = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, {p['dp']!r}, max(1, {p['min_dist']} * scale), param1={p['param1']}, param2={p['param2']},",
             f"                         minRadius=int({p['min_r']} * scale), maxRadius=int({p['max_r']} * scale))", "if found is not None and scale < 1.0:",
             "    found = found / scale", "boxes = []", "out = bgr(img).copy()", "if found is not None:", "    for x, y, r in found[0]:",
             '        boxes.append((int(x - r), int(y - r), int(2 * r), int(2 * r), 1.0, "circle"))',
             "        cv2.circle(out, (int(x), int(y)), int(r), (0, 255, 0), 2)", "        cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), 3)", "return out, boxes"]
    return Emit(("img",), body, "Hough circles", ("gray", "bgr"))


def w_houghlines(p, c):
    body = [f"found = cv2.HoughLinesP(gray(img), {p['rho']!r}, np.deg2rad({p['theta']!r}), {p['threshold']}, minLineLength={p['min_len']}, maxLineGap={p['max_gap']})",
            "lines = [tuple(float(v) for v in line[0]) for line in found] if found is not None else []", "out = bgr(img).copy()", "for x1, y1, x2, y2 in lines:",
            "    cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2, cv2.LINE_AA)", "return out, lines"]
    return Emit(("img",), body, "Hough line segments", ("gray", "bgr"))


def w_components(p, c):
    body = ["mask = (gray(img) > 0).astype(np.uint8)", f"n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity={int(p['connectivity'])})",
            "out = np.zeros((*mask.shape, 3), np.uint8)", "boxes = []", "for i in range(1, n):", "    x, y, w, h, area = (int(v) for v in stats[i])",
            f"    if area < {p['min_area']}:", "        continue", "    out[labels == i] = label_color(i)", '    boxes.append((x, y, w, h, float(area), ""))', "return out, boxes"]
    return Emit(("img",), body, "connected components", ("gray", "label_color"))


def w_blob(p, c):
    body = ["params = cv2.SimpleBlobDetector_Params()", f"params.filterByArea, params.minArea, params.maxArea = True, {p['min_area']}, {p['max_area']}",
            f"params.filterByColor, params.blobColor = True, {0 if p['dark'] else 255}"]
    if p["circularity"] > 0:
        body += ["params.filterByCircularity = True", f"params.minCircularity = {p['circularity']!r}"]
    else:
        body.append("params.filterByCircularity = False")
    body += ["keypoints = cv2.SimpleBlobDetector_create(params).detect(gray(img))", "points = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)",
             "out = cv2.drawKeypoints(bgr(img), keypoints, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)", "return out, points"]
    return Emit(("img",), body, "blob centers", ("gray", "bgr"))


def w_mser(p, c):
    body = [f"mser = cv2.MSER_create({p['delta']}, {p['min_area']}, {p['max_area']})", "_, rects = mser.detectRegions(gray(img))",
            'boxes = [(int(x), int(y), int(w), int(h), 1.0, "") for x, y, w, h in rects]', "return draw_boxes(img, boxes, 1, False), boxes"]
    return Emit(("img",), body, "stable regions (MSER)", ("gray", "draw_boxes"))


def w_watershed(p, c):
    body = ["m = (gray(mask) > 0).astype(np.uint8) * 255", "canvas = bgr(bg).copy() if bg is not None else bgr(m).copy()",
            "dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)", "if dist.max() == 0:", "    return canvas, []",
            f"_, seeds = cv2.threshold(dist, dist.max() * {p['seed']} / 100, 255, cv2.THRESH_BINARY)", "seeds = seeds.astype(np.uint8)",
            "unknown = cv2.subtract(m, seeds)", "n, markers = cv2.connectedComponents(seeds)", "markers = markers + 1", "markers[unknown == 255] = 0",
            "markers = cv2.watershed(bgr(canvas).copy(), markers.astype(np.int32))", "boxes = []", "for i in range(2, n + 1):",
            "    region = (markers == i).astype(np.uint8)", f"    if region.sum() < {p['min_area']}:", "        continue", "    x, y, w, h = cv2.boundingRect(region)",
            '    boxes.append((x, y, w, h, float(region.sum()), ""))', "canvas[markers == -1] = (0, 0, 255)", "return draw_boxes(canvas, boxes), boxes"]
    return Emit(("mask", "bg"), body, "split touching shapes (watershed)", ("gray", "bgr", "draw_boxes"))


def w_kmeans(p, c):
    body = ["img = bgr(img)", "h, w = img.shape[:2]", "scale = min(1.0, 160 / max(w, 1))",
            "small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)",
            "criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)",
            f"_, _, centers = cv2.kmeans(small, {p['k']}, None, criteria, 2, cv2.KMEANS_PP_CENTERS)", "flat = img.reshape(-1, 1, 3).astype(np.float32)",
            "distance = np.linalg.norm(flat - centers[None, :, :], axis=2)", "return centers[distance.argmin(1)].astype(np.uint8).reshape(h, w, 3)"]
    return Emit(("img",), body, f"reduce to {p['k']} colors", ("bgr",))


def w_framediff(p, c):
    body = ["g = gray(img)"]
    if p["blur"] > 1:
        body.append(f"g = cv2.GaussianBlur(g, ({p['blur']}, {p['blur']}), 0)")
    body += [f'previous = {c.state}.get("previous")', "if previous is None or previous.shape != g.shape:", f'    {c.state}["previous"] = g', "    return np.zeros_like(g)",
             f"mask = cv2.threshold(cv2.absdiff(g, previous), {p['threshold']}, 255, cv2.THRESH_BINARY)[1]", f'{c.state}["previous"] = g', "return mask"]
    return Emit(("img",), body, "pixels that changed since the previous frame", ("gray",), state=True)


def w_bgsub(p, c):
    m = p["method"]
    create = {"mog2": f"cv2.createBackgroundSubtractorMOG2({p['history']}, {p['threshold']!r}, {p['shadows']})",
              "knn": f"cv2.createBackgroundSubtractorKNN({p['history']}, {p['threshold'] * 25!r}, {p['shadows']})",
              "cnt": "cv2.bgsegm.createBackgroundSubtractorCNT()", "gsoc": "cv2.bgsegm.createBackgroundSubtractorGSOC()"}[m]
    body = [f'subtractor = {c.state}.get("subtractor")', "if subtractor is None:", f"    subtractor = {c.state}['subtractor'] = {create}",
            f"mask = subtractor.apply(bgr(img), learningRate={p['lr']!r})", "return cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]      # 127 is shadow"]
    return Emit(("img",), body, f"moving foreground ({m} background model)", ("bgr",), contrib=m in ("cnt", "gsoc"), state=True)


def w_runningavg(p, c):
    body = [f'average = {c.state}.get("average")', "if average is None or average.shape != img.shape:", f"    average = {c.state}['average'] = img.astype(np.float32)",
            f"cv2.accumulateWeighted(img, average, {p['alpha']!r})", "return cv2.convertScaleAbs(average)"]
    return Emit(("img",), body, "running average of the frames", state=True)


def w_opticalflow(p, c):
    st = c.state
    head = ["g = gray(img)", "out = bgr(img).copy()", f'previous = {st}.get("previous")', "if previous is None or previous.shape != g.shape:",
            f'    {st}["previous"], {st}["points"] = g, None', "    return out, np.zeros((0, 2), np.float32)"]
    if p["method"] == "lk":
        body = head + [f'points = {st}.get("points")', "if points is None or len(points) < 10:", f"    points = cv2.goodFeaturesToTrack(previous, {p['max_points']}, 0.01, 8)",
                       "if points is None:", f'    {st}["previous"] = g', "    return out, np.zeros((0, 2), np.float32)",
                       "new, status, _ = cv2.calcOpticalFlowPyrLK(previous, g, points, None, winSize=(21, 21), maxLevel=3)",
                       "good_new, good_old = new[status.ravel() == 1], points[status.ravel() == 1]",
                       "for a, b in zip(good_new.reshape(-1, 2), good_old.reshape(-1, 2)):",
                       "    cv2.line(out, (int(b[0]), int(b[1])), (int(a[0]), int(a[1])), (0, 255, 0), 2, cv2.LINE_AA)",
                       "    cv2.circle(out, (int(a[0]), int(a[1])), 3, (0, 0, 255), -1)", f'{st}["points"] = good_new.reshape(-1, 1, 2)', f'{st}["previous"] = g',
                       "return out, good_new.reshape(-1, 2).astype(np.float32)"]
        return Emit(("img",), body, "sparse optical flow (Lucas-Kanade tracks)", ("gray", "bgr"), state=True)
    if p["method"] == "farneback":
        flow = ["flow = cv2.calcOpticalFlowFarneback(previous, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)"]
    else:
        flow = [f'dis = {st}.get("dis")', "if dis is None:", f'    dis = {st}["dis"] = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)', "flow = dis.calc(previous, g, None)"]
    body = head + flow + ["mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])", "hsv = np.zeros((*g.shape, 3), np.uint8)", "hsv[..., 0] = ang * 180 / np.pi / 2",
                          "hsv[..., 1] = 255", "hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)", f'{st}["previous"] = g',
                          "return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), np.zeros((0, 2), np.float32)"]
    return Emit(("img",), body, f"dense optical flow ({p['method']}), direction as hue", ("gray", "bgr"), state=True)


def w_tracker(p, c):
    make = {"csrt": "cv2.TrackerCSRT_create()", "kcf": "cv2.TrackerKCF_create()", "mil": "cv2.TrackerMIL_create()"}[p["algo"]]
    st = c.state
    body = ["frame = bgr(img)", f'tracker = {st}.get("tracker")', "if tracker is None and boxes:", f"    tracker = {st}['tracker'] = {make}",
            "    tracker.init(frame, (int(boxes[0][0]), int(boxes[0][1]), int(boxes[0][2]), int(boxes[0][3])))", "if tracker is None:", "    return frame.copy(), []",
            "ok, box = tracker.update(frame)", "if not ok:", f'    {st}["tracker"] = None', "    return frame.copy(), []", "x, y, w, h = (int(v) for v in box)",
            'tracked = [(x, y, w, h, 1.0, "track")]', "return draw_boxes(frame, tracked), tracked"]
    return Emit(("img", "boxes"), body, f"follow one object ({p['algo']}); starts on the first box it is given", ("bgr", "draw_boxes"),
                contrib=p["algo"] in ("csrt", "kcf"), state=True)


def w_blend(p, c):
    return Emit(("a", "b"), ["a = bgr(a)", "b = bgr(same_size(a, b))", f"return cv2.addWeighted(a, {p['alpha']!r}, b, {1 - p['alpha']!r}, 0)"],
                "weighted mix of two images", ("bgr", "same_size"))


def w_absdiff(p, c):
    return Emit(("a", "b"), ["return cv2.absdiff(a, same_size(a, b))"], "absolute difference of two images", ("same_size",))


def w_maskop(p, c):
    op = {"and": "cv2.bitwise_and(a, b)", "or": "cv2.bitwise_or(a, b)", "xor": "cv2.bitwise_xor(a, b)", "sub": "cv2.bitwise_and(a, cv2.bitwise_not(b))"}[p["op"]]
    return Emit(("a", "b"), ["a, b = gray(a), gray(same_size(gray(a), b))", f"return {op}"], f"combine two masks ({p['op']})", ("gray", "same_size"))


def w_applymask(p, c):
    return Emit(("img", "mask"), ["inside = gray(same_size(gray(img), mask)) > 0", "out = img.copy()", "outside = ~inside",
                                  f"out[outside] = (img[outside] * {p['dim']!r}).astype(img.dtype)", "return out"], "keep only the part of the image inside a mask",
                ("gray", "same_size"))


def w_stack(p, c):
    body = ["images = [bgr(i) for i in (a, b, c) if i is not None]", "ref = images[0]"]
    if p["direction"] == "horizontal":
        body += ["images = [cv2.resize(i, (int(i.shape[1] * ref.shape[0] / i.shape[0]), ref.shape[0])) for i in images]", "return cv2.hconcat(images)"]
    else:
        body += ["images = [cv2.resize(i, (ref.shape[1], int(i.shape[0] * ref.shape[1] / i.shape[1]))) for i in images]", "return cv2.vconcat(images)"]
    return Emit(("a", "b", "c"), body, f"put images side by side ({p['direction']})", ("bgr",))


def w_histogram(p, c):
    if p["mode"] == "gray":
        pick = ["channels = [(gray(img), (60, 60, 60))]"]
    else:
        pick = ["if img.ndim == 2:", "    channels = [(gray(img), (60, 60, 60))]", "else:",
                "    channels = [(img[..., i], color) for i, color in enumerate([(255, 80, 0), (0, 180, 0), (0, 0, 255)])]"]
    body = ["plot = np.full((300, 512, 3), 245, np.uint8)", *pick, "for channel, color in channels:",
            "    hist = cv2.calcHist([channel], [0], None, [256], [0, 256]).ravel()", "    hist = hist / max(hist.max(), 1) * 280",
            "    points = np.array([[i * 2, 295 - int(v)] for i, v in enumerate(hist)], np.int32)", "    cv2.polylines(plot, [points], False, color, 2, cv2.LINE_AA)",
            "return plot"]
    return Emit(("img",), body, "histogram plot", ("gray",))


def w_fft(p, c):
    return Emit(("img",), ["spectrum = np.fft.fftshift(np.fft.fft2(gray(img).astype(np.float32)))", "return to_u8(np.log1p(np.abs(spectrum)))"],
                "frequency spectrum", ("gray", "to_u8"))


def w_similarity(p, c):
    body = ["a, b = gray(img_a), gray(same_size(gray(img_a), img_b))", "hist_a, hist_b = (cv2.calcHist([x], [0], None, [64], [0, 256]) for x in (a, b))",
            "return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))"]
    return Emit(("img_a", "img_b"), body, "histogram correlation of two images (1 = the same)", ("gray", "same_size"))


def w_quality(p, c):
    return Emit(("img",), ["return img"], "pass the image on unchanged (SeeLab only shows sharpness and exposure numbers here)")


def w_drawboxes(p, c):
    return Emit(("img", "boxes"), [f"return draw_boxes(img, boxes, {p['thickness']}, {p['labels']})"], "boxes with their labels and scores drawn on the picture", ("draw_boxes",))


def w_drawpoints(p, c):
    body = ["out = bgr(img).copy()", "for i, (x, y) in enumerate(np.asarray(points).reshape(-1, 2)):",
            f"    cv2.circle(out, (int(x), int(y)), {p['radius']}, (0, 0, 255), -1, cv2.LINE_AA)"]
    if p["number"]:
        body.append("    cv2.putText(out, str(i), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)")
    body.append("return out")
    return Emit(("img", "points"), body, "mark the points on the picture", ("bgr",))


def w_drawlines(p, c):
    return Emit(("img", "lines"), ["out = bgr(img).copy()", "for x1, y1, x2, y2 in lines:",
                                   f"    cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), {p['thickness']}, cv2.LINE_AA)", "return out"],
                "line segments drawn on the picture", ("bgr",))


def w_drawcontours(p, c):
    t = p["thickness"]
    return Emit(("img", "contours"), [f"return cv2.drawContours(bgr(img).copy(), contours, -1, (0, 255, 255), {-1 if t == 0 else t})"], "outline the contours on the picture", ("bgr",))


def w_filterboxes(p, c):
    keys = [k.strip().lower() for k in p["label"].split(",") if k.strip()]
    body = ["out = []", "for b in boxes:", "    area = b[2] * b[3]", "    score = b[4] if len(b) > 4 else 0.0"]
    cond = []
    if keys:
        body.append('    label = str(b[5]).lower() if len(b) > 5 else ""')
        cond.append(f"not any(k in label for k in {keys!r})")
    cond.append(f"score < {p['min_score']!r}")
    cond.append(f"area < {p['min_area']}")
    if p["max_area"]:
        cond.append(f"area > {p['max_area']}")
    body += [f"    if {' or '.join(cond)}:", "        continue", "    out.append(b)"]
    helpers = ()
    if p["nms"] < 1.0:
        body.append(f"return nms_boxes(out, {p['nms']!r})")
        helpers = ("nms_boxes",)
    else:
        body.append("return out")
    return Emit(("boxes",), body, "keep the boxes that pass the label, score and area tests", helpers)


def w_count(p, c):
    return Emit(("data",), ["if isinstance(data, np.ndarray) and data.ndim >= 2 and data.shape[-1] != 2:", "    return 1", "return len(data)"], "how many items")


def w_text(p, c):
    body = [f"text = {p['text']!r}.replace(\"{{v}}\", \"-\" if v is None else (f\"{{v:.2f}}\" if isinstance(v, float) else str(v)))", "out = bgr(img).copy()",
            f"cv2.putText(out, text, ({p['x']}, {p['y']}), cv2.FONT_HERSHEY_SIMPLEX, {p['scale']!r}, (0, 0, 0), 4, cv2.LINE_AA)",
            f"cv2.putText(out, text, ({p['x']}, {p['y']}), cv2.FONT_HERSHEY_SIMPLEX, {p['scale']!r}, (0, 255, 255), 2, cv2.LINE_AA)", "return out"]
    return Emit(("img", "v"), body, "write text on the image", ("bgr",))


def w_template(p, c):
    const = f"{c.fn.upper()}_PNG"
    method = {"ccoeff": "cv2.TM_CCOEFF_NORMED", "ccorr": "cv2.TM_CCORR_NORMED", "sqdiff": "cv2.TM_SQDIFF_NORMED"}[p["method"]]
    if p["template"]:
        pick = f"tpl = tpl_in if tpl_in is not None else decode_png({const})"
        helpers, module = ("gray", "nms_boxes", "draw_boxes", "decode_png"), _b64_lines(const, p["template"])
    else:
        pick, helpers, module = "tpl = tpl_in", ("gray", "nms_boxes", "draw_boxes"), []
    body = [pick, "if tpl is None:", '    raise ValueError("no template: connect the second input")', "if gray(tpl).std() < 1.0:",
            '    raise ValueError("the template is one flat color: there is no texture to match")', "g, boxes = gray(scene), []"]
    if p["multiscale"]:
        body.append("for s in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4):")
        body.append("    t = gray(tpl) if s == 1.0 else cv2.resize(gray(tpl), None, fx=s, fy=s)")
    else:
        body += ["for s in (1.0,):", "    t = gray(tpl)"]
    body += ["    th, tw = t.shape[:2]", "    if th < 4 or tw < 4 or th > g.shape[0] or tw > g.shape[1]:", "        continue", f"    res = cv2.matchTemplate(g, t, {method})"]
    body.append("    score = 1 - res" if p["method"] == "sqdiff" else "    score = res")
    body += [f"    ys, xs = np.where(score >= {p['threshold']!r})", '    boxes += [(int(x), int(y), tw, th, float(score[y, x]), "") for x, y in zip(xs, ys)]',
             f"boxes = sorted(nms_boxes(boxes, {p['iou']!r}), key=lambda b: -b[4])[:{p['max_n']}]", "return draw_boxes(scene, boxes), boxes"]
    return Emit(("scene", "tpl_in"), body, "template matching", helpers, module)


def _detector(method, n):
    return {"orb": f"cv2.ORB_create({n})", "akaze": "cv2.AKAZE_create()", "brisk": "cv2.BRISK_create()", "sift": f"cv2.SIFT_create({n})", "kaze": "cv2.KAZE_create()"}[method]


def w_keypoints(p, c):
    m, n, thr = p["method"], p["n"], p["threshold"]
    if m == "fast":
        body = ["g = gray(img)", f"keypoints = cv2.FastFeatureDetector_create({thr}).detect(g)", f"points = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)[:{n}]"]
    elif m == "harris":
        body = ["g = gray(img)", "response = cv2.cornerHarris(np.float32(g), 2, 3, 0.04)", f"ys, xs = np.where(response > response.max() * {thr} / 1000)",
                f"order = np.argsort(response[ys, xs])[::-1][:{n}]", "points = np.stack([xs[order], ys[order]], 1).astype(np.float32)"]
    elif m == "shitomasi":
        body = ["g = gray(img)", f"corners = cv2.goodFeaturesToTrack(g, {n}, 0.01, 8)",
                "points = corners.reshape(-1, 2).astype(np.float32) if corners is not None else np.zeros((0, 2), np.float32)"]
    else:
        return Emit(("img",), [f"detector = {_detector(m, n)}", "keypoints = detector.detect(gray(img), None)", "points = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)",
                               "out = cv2.drawKeypoints(bgr(img), keypoints, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)", "return out, points"],
                    f"keypoints ({m})", ("gray", "bgr"))
    body += ["out = bgr(img).copy()", "for x, y in points:", "    cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), 1, cv2.LINE_AA)", "return out, points"]
    return Emit(("img",), body, f"keypoints ({m})", ("gray", "bgr"))


def w_featurematch(p, c):
    norm = "cv2.NORM_HAMMING" if p["method"] in ("orb", "akaze", "brisk") else "cv2.NORM_L2"
    body = [f"detector = {_detector(p['method'], p['n'])}", "kp_ref, des_ref = detector.detectAndCompute(gray(ref), None)", "kp_scene, des_scene = detector.detectAndCompute(gray(scene), None)",
            "out = bgr(scene).copy()", "if des_ref is None or des_scene is None or len(kp_ref) < 4 or len(kp_scene) < 4:", "    return out, [], []",
            f"pairs = cv2.BFMatcher({norm}).knnMatch(des_ref, des_scene, k=2)",
            f"good = [m for m, n in (pr for pr in pairs if len(pr) == 2) if m.distance < {p['ratio']!r} * n.distance]", f"if len(good) < {max(4, p['min_inliers'])}:",
            "    return out, [], []", "src = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)", "dst = np.float32([kp_scene[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)",
            "homography, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)", "n_inliers = int(inliers.sum()) if inliers is not None else 0",
            f"if homography is None or n_inliers < {p['min_inliers']}:", "    return out, [], []", "h, w = ref.shape[:2]",
            "quad = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), homography)", "quad_i = quad.astype(np.int32)",
            "if not cv2.isContourConvex(quad_i):", "    return out, [], []", "cv2.polylines(out, [quad_i], True, (0, 255, 0), 3, cv2.LINE_AA)", "x, y, bw, bh = cv2.boundingRect(quad_i)",
            'return out, [quad_i], [(x, y, bw, bh, n_inliers / len(good), "match")]']
    return Emit(("scene", "ref"), body, f"find a reference picture in the scene ({p['method']} features)", ("gray", "bgr"))


def w_haar(p, c):
    path = repr(p["custom"]) if p["custom"] else f'cv2.data.haarcascades + "haarcascade_{p["model"]}.xml"'
    label = repr(re.sub(r"^.*[\\/]", "", p["custom"])) if p["custom"] else repr(p["model"])
    body = [f'cascade = {c.state}.get("cascade")', "if cascade is None:", f"    path = {path}",
            f"    cascade = {c.state}['cascade'] = cv2.CascadeClassifier(path)",
            "    if cascade.empty():", '        raise FileNotFoundError("cannot load the cascade file")',
            f"rects = cascade.detectMultiScale(gray(img), {p['scale']!r}, {p['neighbors']}, minSize=({p['min_size']}, {p['min_size']}))",
            f"boxes = [(int(x), int(y), int(w), int(h), 1.0, {label}) for x, y, w, h in rects]", "return draw_boxes(img, boxes, show_label=False), boxes"]
    return Emit(("img",), body, "Haar cascade detector", ("gray", "draw_boxes"), state=True)


def w_hog(p, c):
    body = [f'hog = {c.state}.get("hog")', "if hog is None:", f"    hog = {c.state}['hog'] = cv2.HOGDescriptor()", "    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())",
            f"rects, weights = hog.detectMultiScale(bgr(img), winStride=({p['stride']}, {p['stride']}), scale={p['scale']!r}, hitThreshold={p['hit']!r})",
            'boxes = [(int(x), int(y), int(w), int(h), float(s), "person") for (x, y, w, h), s in zip(rects, np.ravel(weights))]', f"boxes = nms_boxes(boxes, {p['nms']!r})",
            "return draw_boxes(img, boxes), boxes"]
    return Emit(("img",), body, "people detector (HOG and SVM)", ("bgr", "nms_boxes", "draw_boxes"), state=True)


def w_qr(p, c):
    e = p["engine"]
    if e == "wechat":
        body = ["res, pts = cv2.wechat_qrcode_WeChatQRCode().detectAndDecode(bgr(img))", "polys, texts = list(pts), list(res)"]
    elif e == "aruco":
        body = ["polys, texts = [], []", "ok, info, pts, _ = cv2.QRCodeDetectorAruco().detectAndDecodeMulti(bgr(img))", "if ok:", "    polys, texts = list(pts), list(info)"]
    else:
        body = ["polys, texts = [], []", "text, pts, _ = cv2.QRCodeDetector().detectAndDecode(bgr(img))", "if pts is not None:", "    polys, texts = [pts], [text]"]
    body.append("return poly_boxes(img, polys, texts)")
    return Emit(("img",), body, f"QR codes ({e} engine)", ("bgr", "poly_boxes"), contrib=e == "wechat")


def w_barcode(p, c):
    body = ["ok, info, kinds, pts = cv2.barcode.BarcodeDetector().detectAndDecodeWithType(bgr(img))", "polys, labels = [], []", "if ok and pts is not None:",
            "    for points, text, kind in zip(pts, info, kinds):", "        polys.append(points)", '        labels.append(f"{text} ({kind})" if text else "(unreadable)")',
            "return poly_boxes(img, polys, labels)"]
    return Emit(("img",), body, "1D barcodes", ("bgr", "poly_boxes"), contrib=True)


def w_aruco(p, c):
    body = [f'detector = {c.state}.get("detector")', "if detector is None:", "    parameters = cv2.aruco.DetectorParameters()",
            f"    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.{p['dict']})", f"    detector = {c.state}['detector'] = cv2.aruco.ArucoDetector(dictionary, parameters)",
            "corners, ids, _ = detector.detectMarkers(gray(img))", "ids = [] if ids is None else ids.ravel().tolist()",
            'out, boxes = poly_boxes(img, corners, [f"id {i}" for i in ids])', "quads = [np.asarray(q, np.float32).reshape(-1, 1, 2).astype(np.int32) for q in corners]",
            "return out, boxes, quads"]
    return Emit(("img",), body, f"ArUco markers ({p['dict']})", ("gray", "poly_boxes"), contrib=True, state=True)


EMITTERS = {
    "cvtcolor": w_cvtcolor, "split": w_split, "inrange": w_inrange, "equalize": w_equalize, "clahe": w_clahe, "brightness": w_brightness, "normalize": w_normalize,
    "invert": w_invert, "whitebalance": w_whitebalance, "hsv": w_hsv, "kmeans": w_kmeans, "blur": w_blur, "bilateral": w_bilateral, "sharpen": w_sharpen,
    "nlmeans": w_nlmeans, "meanshift": w_meanshift, "filter2d": w_filter2d, "morph": w_morph, "distance": w_distance, "skeleton": w_skeleton, "threshold": w_threshold,
    "adaptive": w_adaptive, "canny": w_canny, "sobel": w_sobel, "laplacian": w_laplacian, "lsd": w_lsd, "resize": w_resize, "rotate": w_rotate, "crop": w_crop,
    "cropbox": w_cropbox, "perspective": w_perspective, "contours": w_contours, "hull": w_hull, "minrect": w_minrect, "shapes": w_shapes, "houghcircles": w_houghcircles,
    "houghlines": w_houghlines, "components": w_components, "blob": w_blob, "mser": w_mser, "watershed": w_watershed, "keypoints": w_keypoints,
    "featurematch": w_featurematch, "template": w_template, "haar": w_haar, "hog": w_hog, "qr": w_qr, "barcode": w_barcode, "aruco": w_aruco, "framediff": w_framediff,
    "bgsub": w_bgsub, "runningavg": w_runningavg, "opticalflow": w_opticalflow, "tracker": w_tracker, "blend": w_blend, "absdiff": w_absdiff, "maskop": w_maskop,
    "applymask": w_applymask, "stack": w_stack, "histogram": w_histogram, "fft": w_fft, "similarity": w_similarity, "quality": w_quality, "drawboxes": w_drawboxes,
    "drawpoints": w_drawpoints, "drawlines": w_drawlines, "drawcontours": w_drawcontours, "filterboxes": w_filterboxes, "count": w_count, "text": w_text,
}
SOURCES = ("file", "camera")            # exported as readers in main()
UNSUPPORTED_OK: set[str] = set()


def supported_types() -> set[str]:
    return set(EMITTERS) | set(SOURCES)


# ---------------------------------------------------------------- the generator
_PORT = {"image": "image", "boxes": "boxes", "contours": "contours", "points": "points", "lines": "lines", "value": "value"}


def _port_names(node) -> list[str]:
    """Readable output names: the port type (image, boxes ...), numbered when a type occurs more than once."""
    types = [_PORT.get(tp, "out") for _n, tp in node.OUTPUTS] or ["out"]
    return [f"{t}_{i + 1}" if types.count(t) > 1 else t for i, t in enumerate(types)]


def _title(node) -> str:
    return node.TITLE_EN or node.TITLE or node.TYPE


class Result:
    def __init__(self, code: str, skipped: list[tuple[str, str]], exported: list[str], names: dict[str, str]):
        self.code, self.skipped, self.exported = code, skipped, exported       # skipped: [(node id, node type)]
        self.names = names                                                     # "<node id>.<output number>" -> the variable name in the script


def _need(helpers: list, name: str):
    """Add a helper after the helpers it needs (so the script defines them in a working order)."""
    if name in helpers:
        return
    for dep in HELPERS[name][1]:
        if dep in HELPERS:
            _need(helpers, dep)
    helpers.append(name)


def _indent(lines, n=4) -> str:
    return "\n".join((" " * n + line) if line.strip() else "" for line in lines)


def export(graph: Graph) -> Result:
    """The script for the flow, with the lists of exported and skipped nodes and the variable name of every output."""
    order = graph.topo_order()
    incoming: dict[str, dict[int, tuple[str, int]]] = {n: {} for n in graph.nodes}
    for s, sp, d, dp in graph.edges:
        incoming[d][dp] = (s, sp)
    counters: dict[str, int] = {}
    fn_of, ports_of, names = {}, {}, {}
    for nid in order:
        t = graph.nodes[nid].TYPE
        counters[t] = counters.get(t, 0) + 1
        fn_of[nid] = re.sub(r"\W", "_", t) + f"_{counters[t]}"
        ports_of[nid] = _port_names(graph.nodes[nid])
        for i, pn in enumerate(ports_of[nid]):
            names[f"{nid}.{i}"] = f"{fn_of[nid]}_{pn}"
    helpers: list[str] = []
    module_lines: list[str] = []
    funcs, flow, skipped, exported, sources = [], [], [], [], []
    maybe_none: set[str] = set()                                         # variables that may be None in the script
    contrib = False
    for nid in order:
        node, fn = graph.nodes[nid], fn_of[nid]
        outs = [names[f"{nid}.{i}"] for i in range(len(ports_of[nid]))]
        ins = []
        for i in range(len(node.INPUTS)):
            src = incoming[nid].get(i)
            ins.append(names[f"{src[0]}.{src[1]}"] if src else "None")
        title = f"{_title(node)} (id {nid})"
        if node.TYPE in SOURCES:
            exported.append(nid)
            sources.append((fn, node.TYPE, dict(node.params)))
            flow.append(f"    {outs[0]} = {fn}")
            continue
        if node.bypass:                                                  # a disabled node passes its first image input on (see Graph._passthrough)
            first = next((x for (_n, tp), x in zip(node.INPUTS, ins) if tp == "image" and x != "None"), "None")
            vals = [first if tp == "image" else "None" for _n, tp in node.OUTPUTS] or ["None"]
            flow.append(f"    # {title}: disabled, passes its input through\n    " + ", ".join(outs) + " = " + ", ".join(vals))
            if first in maybe_none or first == "None":
                maybe_none.update(outs)
            continue
        emit = None
        writer = EMITTERS.get(node.TYPE)
        if writer is not None:
            try:
                emit = writer(node.params, Ctx(fn))
            except (ValueError, KeyError):
                emit = None
        n_out = len(outs)
        none_rhs = ", ".join(["None"] * n_out) if n_out > 1 else "None"
        if emit is None:
            skipped.append((nid, node.TYPE))
            args = ", ".join(f"input_{i + 1}" for i in range(len(node.INPUTS)))
            funcs.append(f'def {fn}({args}):\n    """{_title(node)}: NOT EXPORTED (SeeLab could not convert this node). Write it here."""\n'
                         f"    # TODO: implement {node.TYPE}; until then its outputs are None and the nodes that need them are skipped\n    return {none_rhs}\n")
            flow.append(f"    # {title}: NOT EXPORTED, see {fn}()\n    " + ", ".join(outs) + f" = {fn}(" + ", ".join(ins) + ")")
            maybe_none.update(outs)
            continue
        exported.append(nid)
        contrib = contrib or emit.contrib
        for h in emit.helpers:
            _need(helpers, h)
        for h in helpers:
            for dep in HELPERS[h][1]:
                if dep in MODULE_CONSTS:
                    line = MODULE_CONSTS[dep]()
                    if line not in module_lines:
                        module_lines.append(line)
        module_lines.extend(emit.module)
        doc = _title(node) + (f": {emit.doc}" if emit.doc else "")
        state_line = f"{fn}_state = {{}}\n\n\n" if emit.state else ""
        funcs.append(state_line + f"def {fn}({', '.join(emit.args)}):\n    \"\"\"{doc}.\"\"\"\n" + _indent(emit.body) + "\n")
        required = ins[:node.REQUIRED]
        missing = any(x == "None" for x in required)
        guards = [x for x in required if x in maybe_none]
        call = f"{fn}({', '.join(ins)})"
        lhs = ", ".join(outs)
        if missing:                                                      # a required input is not connected: SeeLab does not run the node either
            flow.append(f"    # {title}: a required input is not connected, so it does not run\n    {lhs} = {none_rhs}")
            maybe_none.update(outs)
        elif guards:
            cond = " and ".join(f"{x} is not None" for x in guards)
            none_part = f"({none_rhs})" if n_out > 1 else "None"
            flow.append(f"    # {title}\n    {lhs} = {call} if {cond} else {none_part}")
            maybe_none.update(outs)
        else:
            flow.append(f"    # {title}\n    {lhs} = {call}")
    code = _assemble(helpers, module_lines, funcs, flow, sources, skipped, order, names, ports_of, contrib)
    return Result(code, skipped, exported, names)


def _assemble(helpers, module_lines, funcs, flow, sources, skipped, order, names, ports_of, contrib) -> str:
    text = "\n".join(HELPERS[h][0] for h in helpers) + "\n".join(funcs) + "\n".join(module_lines)
    out = ['"""Generated by SeeLab: this flow as a Python script.', "",
           "Run it:  python this_script.py --input picture_or_video.mp4 [--show] [--out result.png]",
           'Use it:  from this_script import run_flow;  results = run_flow(frame);  results["<function>_<output>"]',
           "Each node is a function named <type>_<number>; its settings are written inside it,",
           "so change a number there to change the node.",
           "Needs: opencv-contrib-python and numpy." if contrib else "Needs: opencv-python and numpy."]
    if skipped:
        out += ["", "NOT EXPORTED (stub functions marked TODO; their outputs are None and the nodes that need them do not run):"]
        out += [f"    {nid}  ({t})" for nid, t in skipped]
    out += ['"""', "import argparse"]
    if "base64." in text:
        out.append("import base64")
    out += ["import os", "import sys"]
    if "zlib." in text:
        out.append("import zlib")
    out += ["", "import cv2", "import numpy as np", "", ""]
    if module_lines:
        out += module_lines + ["", ""]
    for h in helpers:
        out += [HELPERS[h][0].rstrip("\n"), "", ""]
    for f in funcs:
        out += [f.rstrip("\n"), "", ""]
    src_names = [s[0] for s in sources]
    out += ["def run_flow(" + ", ".join(src_names) + "):", '    """Run the whole flow once on the given picture(s); returns a dict of every node output by name."""', *flow]
    items = [f"        {names[f'{nid}.{i}']!r}: {names[f'{nid}.{i}']}," for nid in order for i in range(len(ports_of[nid]))]
    out += ["    return {", *items, "    }", "", ""]
    out.append(_main_code(sources))
    code = re.sub(r"\n{4,}", "\n\n\n", "\n".join(out))
    return code.rstrip("\n") + "\n"


def _main_code(sources) -> str:
    srcs = ",\n    ".join(f"({name!r}, {kind!r}, {params!r})" for name, kind, params in sources)
    lines = ["SOURCES = [" + ("\n    " + srcs + ",\n" if sources else "") + "]      # (name, kind, settings) of the flow's sources", "",
             'IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")', "", "",
             "class Reader:",
             '    """One source: a picture (read once), a video file or a camera."""',
             "",
             "    def __init__(self, kind, params, override=None):",
             "        self.image, self.cap = None, None",
             "        target = override",
             "        if target is None:",
             '            target = params.get("path") if kind == "file" else params.get("device", 0)',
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
             '    """The last picture among the results (what main() shows or saves)."""',
             "    for value in reversed(list(results.values())):",
             "        if isinstance(value, np.ndarray) and value.ndim in (2, 3) and value.shape[-1] != 2:",
             "            return value if value.ndim == 3 else cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)",
             "    return None",
             "", "",
             "def main():",
             '    """Read the source(s), run the flow on every frame, and show or save the result."""',
             "    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])",
             '    ap.add_argument("--input", help="picture, video file or camera number; replaces the first source of the flow")',
             '    ap.add_argument("--show", action="store_true", help="show the result in a window (q quits)")',
             '    ap.add_argument("--out", help="save the last result: a picture file, or every frame into a .mp4/.avi video")',
             "    args = ap.parse_args()",
             "    if not SOURCES:",
             '        sys.exit("this flow has no source node: call run_flow(...) from your own code")',
             "    readers = [Reader(kind, params, args.input if i == 0 else None) for i, (_name, kind, params) in enumerate(SOURCES)]",
             "    writer, frames_done = None, 0",
             "    try:",
             "        while True:",
             "            frames = [r.read() for r in readers]",
             "            if any(f is None for f in frames):",
             "                break",
             "            shown = last_image(run_flow(*frames))",
             "            frames_done += 1",
             "            if shown is not None and args.out:",
             '                if args.out.lower().endswith((".mp4", ".avi")):',
             "                    if writer is None:",
             "                        size = (shown.shape[1], shown.shape[0])",
             '                        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, size)',
             "                    writer.write(shown)",
             "                else:",
             '                    cv2.imencode(os.path.splitext(args.out)[1] or ".png", shown)[1].tofile(args.out)',
             "            if args.show and shown is not None:",
             '                cv2.imshow("flow", shown)',
             "                waiting = 0 if all(r.is_still for r in readers) else 1",
             '                if cv2.waitKey(waiting) & 0xFF == ord("q"):',
             "                    break",
             "            if all(r.is_still for r in readers):",
             "                break                                              # only pictures: one pass is the whole job",
             "    finally:",
             "        for r in readers:",
             "            r.close()",
             "        if writer is not None:",
             "            writer.release()",
             "        cv2.destroyAllWindows()",
             '    print(f"processed {frames_done} frame(s)")',
             "", "",
             'if __name__ == "__main__":',
             "    main()"]
    return "\n".join(lines)
