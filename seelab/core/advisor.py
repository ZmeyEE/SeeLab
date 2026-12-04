"""Technique advisor: given an image and a painted target mask, find out which recognition technique suits that target, and build the flow for it.

How it works ("try them and measure", not a fixed rule table):
    1. analyze   measure the target: color concentration (and how much of the background falls in the same color range), shape (circularity, solidity,
                 corners, aspect), texture (ORB keypoints inside / outside, Laplacian variance), contrast with the background, size
    2. candidates  build a real flow of nodes for each technique that could work (color threshold, template matching, feature matching, contour,
                 circle detection), taking its parameters from the target itself (the color range, the template crop, the radius ...)
    3. evaluate  run each flow on the image and on five variants of it (same, darker, smaller, rotated, noisy and blurred) and compare the boxes it finds with where the
                 target really is: a box on the target counts (IoU), boxes elsewhere cost points. The mean over the variants is the score (0 to 1), so a
                 technique that only works on the exact picture (a template that matches itself) does not win over one that survives change.
    4. rank      by score, then by speed. If nothing scores well, a deep-learning flow (YOLO / SAM, which need their feature packs) is offered as the next step.
Each Suggestion carries a flow fragment (Graph.fragment format) that the UI inserts into the current flow and connects to the same source.

shortcut: scoring uses one image and synthetic variants, so it says which technique is promising, not which is best on the real video; run it on the frame that
matters most and check the winner on a few other frames. The variants are cheap (no GPU); evaluating a large image (4K) takes some seconds.
"""
import hashlib
import os
import tempfile
import time

import cv2
import numpy as np

from . import sampling
from .graph import Graph
from .i18n import T
from .stats import hsv_mask, suggest_hsv_range

MIN_TARGET_PIXELS = 25                 # a target smaller than this cannot be told from noise
GOOD_SCORE = 0.7                       # below this no technique is "good": offer deep learning as well


class Suggestion:
    """One recommended technique with the flow that implements it."""

    def __init__(self, key: str, title: str, score: float, reason: str, fragment: dict | None, entries: list, exit_node: str | None,
                 boxes_port: int | None, image_port: int | None, ms: float = 0.0, per_variant: list | None = None, evaluated: bool = True):
        self.key, self.title, self.score, self.reason = key, title, score, reason
        self.fragment, self.entries = fragment, entries                    # entries: [(node id in the fragment, input port)] that receive the source image
        self.exit_node, self.boxes_port, self.image_port = exit_node, boxes_port, image_port
        self.ms, self.per_variant, self.evaluated = ms, per_variant or [], evaluated
        self.preview: np.ndarray | None = None                             # the flow's annotated output on the original image


# ---------------------------------------------------------------- 1. analyze
def analyze(img: np.ndarray, mask: np.ndarray) -> dict:
    """Numbers that describe the target (see the module text). Raises ValueError for an empty or tiny mask."""
    inside = mask > 0
    area = int(inside.sum())
    if area < MIN_TARGET_PIXELS:
        raise ValueError(T("目標太小（少於 {0} 個像素），請塗大一點", MIN_TARGET_PIXELS))
    H, W = img.shape[:2]
    box = sampling.bbox(mask)
    prof: dict = {"area": area, "frac": area / (H * W), "box": box, "w": box[2] - box[0] + 1, "h": box[3] - box[1] + 1}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    prof["contrast"] = float(abs(gray[inside].mean() - gray[~inside].mean())) if (~inside).any() else 0.0
    prof["gray_target"], prof["gray_bg"] = float(gray[inside].mean()), float(gray[~inside].mean()) if (~inside).any() else 0.0
    # color
    prof["is_color"] = img.ndim == 3
    if prof["is_color"]:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        rng = suggest_hsv_range(hsv[inside].reshape(-1, 1, 3))
        cm = hsv_mask(hsv, rng["h"], rng["s"], rng["v"]) > 0
        prof["hsv_range"] = rng
        prof["color_recall"] = float(cm[inside].mean())
        prof["color_fpr"] = float(cm[~inside].mean()) if (~inside).any() else 0.0
        prof["hue_width"] = float(rng["h"][1] - rng["h"][0]) % 180
        prof["sat_med"] = float(np.median(hsv[inside][:, 1]))
    # shape
    cnts, _ = cv2.findContours((inside * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    ca, peri = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
    hull_a = cv2.contourArea(cv2.convexHull(cnt))
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    prof["circularity"] = float(4 * np.pi * ca / (peri * peri)) if peri > 0 else 0.0
    prof["solidity"] = float(ca / hull_a) if hull_a > 0 else 1.0
    prof["corners"] = int(len(cv2.approxPolyDP(cnt, 0.02 * peri, True)))
    prof["rect_fill"] = float(ca / (rw * rh)) if rw * rh > 0 else 0.0
    prof["aspect"] = float(max(rw, rh) / max(1.0, min(rw, rh)))
    prof["radius"] = float(np.sqrt(area / np.pi))
    # texture
    orb = cv2.ORB_create(500)
    kps = orb.detect(gray, None)
    prof["kp_inside"] = sum(1 for k in kps if inside[min(H - 1, int(k.pt[1])), min(W - 1, int(k.pt[0]))])
    prof["kp_outside"] = len(kps) - prof["kp_inside"]
    x0, y0, x1, y1 = box
    prof["lap_var"] = float(cv2.Laplacian(gray[y0:y1 + 1, x0:x1 + 1], cv2.CV_64F).var())
    return prof


# ---------------------------------------------------------------- 2. candidate flows
def _chain(g: Graph, steps: list) -> list[str]:
    """Add nodes [(type, params)] to g and connect them one after another (output 0 -> input 0); returns their ids."""
    ids = []
    for t, params in steps:
        ids.append(g.add_node(t, None, params or {}).id)
        if len(ids) > 1:
            g.connect(ids[-2], ids[-1])
    return ids


def _ref_png(crop: np.ndarray) -> str:
    """The reference picture of the feature-matching flow as a file (the flow needs a file source for it); named by its content so repeated runs reuse it."""
    from . import appdata
    name = "target_" + hashlib.md5(crop.tobytes()).hexdigest()[:10] + ".png"
    path = os.path.join(appdata.sub("samples", create=True), name)
    if not os.path.exists(path):
        cv2.imencode(".png", crop)[1].tofile(path)
    return path


def _build_color(g, img, mask, prof):
    if not prof["is_color"] or prof.get("sat_med", 0) < 15:
        return T("目標幾乎沒有顏色（飽和度很低），顏色閾值分不出來")
    ids = _chain(g, [("hsv", {}), ("morph", {"op": "open", "ksize": 3, "iterations": 1}),
                     ("contours", {"min_area": max(20, int(prof["area"] * 0.3))})])
    g.nodes[ids[0]].apply_sample(img, prof["box"], mask)
    return ids, [(ids[0], 0)], ids[-1], 2, 0


def _build_template(g, img, mask, prof):
    if prof["w"] < 8 or prof["h"] < 8:
        return T("目標太小，沒有足夠的樣板")
    if cv2.cvtColor(sampling.crop_masked(img, mask), cv2.COLOR_BGR2GRAY).std() < 1.0:
        return T("目標幾乎是單一顏色，沒有紋理可比對")
    nid = g.add_node("template", None, {"threshold": 0.75}).id
    g.nodes[nid].apply_sample(img, prof["box"], mask)
    return [nid], [(nid, 0)], nid, 1, 0


def _build_features(g, img, mask, prof):
    if min(prof["w"], prof["h"]) < 72:                                      # ORB computes no keypoints within 31 px of a picture's border: a smaller reference has none
        return T("目標小於 72 像素，特徵點比對算不出特徵點")
    if prof["kp_inside"] < 12:
        return T("目標內的特徵點太少（{0} 個），沒有紋理可對應", prof["kp_inside"])
    ref = g.add_node("file", None, {"path": _ref_png(sampling.crop_masked(img, mask))}).id
    fm = g.add_node("featurematch", None, {"min_inliers": 8}).id
    g.connect(ref, fm, 1)
    return [ref, fm], [(fm, 0)], fm, 2, 0


def _build_contour(g, img, mask, prof):
    method = "otsu" if prof["gray_target"] > prof["gray_bg"] else "otsu_inv"           # the target is brighter or darker than what is around it
    a = prof["area"]
    ids = _chain(g, [("blur", {"method": "gaussian", "ksize": 5}), ("threshold", {"method": method}),
                     ("morph", {"op": "open", "ksize": 3, "iterations": 1}),
                     ("contours", {"min_area": max(20, int(a * 0.4)), "max_area": int(a * 2.5)})])
    return ids, [(ids[0], 0)], ids[-1], 2, 0


def _build_circle(g, img, mask, prof):
    if prof["circularity"] < 0.8 or prof["radius"] < 6:
        return None                                                          # not round: not worth listing
    r = prof["radius"]
    nid = g.add_node("houghcircles", None, {"min_r": max(3, int(r * 0.7)), "max_r": int(r * 1.3) + 1, "min_dist": max(10, int(r * 1.5))}).id
    return [nid], [(nid, 0)], nid, 1, 0


CANDIDATES = [("color", _build_color), ("template", _build_template), ("features", _build_features), ("contour", _build_contour), ("circle", _build_circle)]


def title_of(key: str) -> str:
    """The display name of a technique (literal T() calls, so the translation tool finds them)."""
    return {"color": T("顏色閾值（HSV）"), "template": T("樣板比對"), "features": T("特徵點比對（ORB）"),
            "contour": T("二值化加輪廓"), "circle": T("圓形偵測（霍夫）"), "deep": T("深度學習（YOLO）")}[key]


# ---------------------------------------------------------------- 3. evaluation
def variants(img: np.ndarray, mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The image as it is, and four changes a real scene brings: darker, a different distance, a turn, noise and blur. The mask moves with the picture."""
    H, W = img.shape[:2]
    out = [(img, mask)]
    out.append((cv2.convertScaleAbs(img, alpha=0.75, beta=15), mask))
    for angle, scale in ((0, 0.85), (10, 1.0)):
        m = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
        out.append((cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(mask, m, (W, H), flags=cv2.INTER_NEAREST)))
    rng = np.random.default_rng(7)
    noisy = np.clip(img.astype(np.int16) + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)
    out.append((cv2.GaussianBlur(noisy, (0, 0), 1.2), mask))
    return out


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def variant_score(boxes: list, target_box: tuple) -> float:
    """1 when exactly one box sits on the target; less for a poor fit and for every box that is somewhere else."""
    if not boxes:
        return 0.0
    tb = (target_box[0], target_box[1], target_box[2] - target_box[0] + 1, target_box[3] - target_box[1] + 1)
    ious = [_iou(b[:4], tb) for b in boxes]
    best = max(ious)
    wrong = sum(1 for v in ious if v < 0.1)
    return best / (1.0 + 0.5 * wrong)


def _run_flow(fragment: dict, entries: list, exit_node: str, boxes_port: int, image_port: int, image: np.ndarray, tmpdir: str, tag: str):
    """Run the fragment on one image: a file source is added in front of the entry nodes. Returns (boxes, annotated image, milliseconds)."""
    path = os.path.join(tmpdir, f"v_{tag}.png")
    cv2.imencode(".png", image)[1].tofile(path)
    g = Graph()
    try:
        src = g.add_node("file", "advisor_src", {"path": path}).id
        ids = g.insert_fragment(fragment)
        names = {n["id"]: new for n, new in zip(fragment["nodes"], ids)}
        for nid, port in entries:
            g.connect(src, names[nid], port)
        t0 = time.perf_counter()
        out = g.run()
        ms = (time.perf_counter() - t0) * 1000
        err = g.nodes[names[exit_node]].error
        res = out.get(names[exit_node]) or []
        boxes = res[boxes_port] if len(res) > boxes_port and res[boxes_port] else []
        shown = res[image_port] if image_port is not None and len(res) > image_port else None
        return list(boxes), shown, ms, err
    finally:
        g.close_all()


# ---------------------------------------------------------------- 4. suggest
def _reason(key: str, prof: dict, score: float, per: list[float]) -> str:
    survive = T("亮度、縮放、旋轉、雜訊下的平均分數 {0:.2f}", score) if per else ""
    if key == "color":
        return T("目標的顏色很集中（色相寬 {0:.0f}），背景只有 {1:.1%} 的像素落在同一個色彩範圍。", prof["hue_width"], prof["color_fpr"]) + survive
    if key == "template":
        return T("目標的外觀固定時最快最簡單；樣板比對不耐縮放與旋轉。") + survive
    if key == "features":
        return T("目標內有 {0} 個特徵點（背景 {1} 個），可以用特徵點對應，耐縮放與旋轉。", prof["kp_inside"], prof["kp_outside"]) + survive
    if key == "contour":
        return T("目標與背景的亮度差 {0:.0f}，可以二值化後用輪廓與面積篩選。", prof["contrast"]) + survive
    if key == "circle":
        return T("目標很圓（圓度 {0:.2f}），直接找圓最穩。", prof["circularity"]) + survive
    return survive


def suggest(img: np.ndarray, mask: np.ndarray) -> tuple[dict, list[Suggestion]]:
    """Analyze the target and rank the techniques; returns (profile, suggestions best first). Raises ValueError when the target is too small."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    prof = analyze(img, mask)
    vs = variants(img, mask)
    results: list[Suggestion] = []
    with tempfile.TemporaryDirectory(prefix="seelab_advisor_") as tmp:
        for key, builder in CANDIDATES:
            scratch = Graph()
            try:
                built = builder(scratch, img, mask, prof)
                if built is None:
                    continue
                if isinstance(built, str):                                   # not applicable: listed at the end with the reason
                    results.append(Suggestion(key, title_of(key), 0.0, built, None, [], None, None, None, evaluated=False))
                    continue
                ids, entries, exit_node, boxes_port, image_port = built
                frag = scratch.fragment(ids)
                for i, n in enumerate(frag["nodes"]):                       # lay the nodes out left to right
                    n["pos"] = [i * 300.0, 0.0]
                per, ms_total, preview, last_err = [], 0.0, None, ""
                for k, (vimg, vmask) in enumerate(vs):
                    tb = sampling.bbox(vmask)
                    if tb is None:
                        continue
                    boxes, shown, ms, err = _run_flow(frag, entries, exit_node, boxes_port, image_port, vimg, tmp, f"{key}{k}")
                    last_err = err or last_err
                    per.append(variant_score(boxes, tb))
                    ms_total += ms
                    if k == 0:
                        preview = shown
                score = float(np.mean(per)) if per else 0.0
                s = Suggestion(key, title_of(key), score, _reason(key, prof, score, per), frag, entries, exit_node, boxes_port, image_port,
                               ms_total / max(1, len(per)), per)
                s.preview = preview
                if last_err and score == 0.0:
                    s.reason += "　" + T("（執行時出錯：{0}）", last_err.splitlines()[0][:80])
                results.append(s)
            finally:
                scratch.close_all()
    results.sort(key=lambda s: (not s.evaluated, -s.score, s.ms))
    if not any(s.evaluated and s.score >= GOOD_SCORE for s in results):                          # nothing is good enough: the next step is a trained model
        deep = Graph()
        yid = deep.add_node("yolo", None, {}).id
        frag = deep.fragment([yid])
        frag["nodes"][0]["pos"] = [0.0, 0.0]
        results.append(Suggestion("deep", title_of("deep"), 0.0,
                                  T("簡單的方法都不夠穩時，改用深度學習偵測；需要先在擴充中心安裝 YOLO 功能包與模型，或用「蒐集與訓練」做自己的模型。"),
                                  frag, [(yid, 0)], yid, 1, 0, evaluated=False))
    return prof, results


def connect_entries(graph: Graph, s: Suggestion, new_ids: list[str], source_id: str | None, source_port: int = 0) -> None:
    """After the suggestion's fragment was inserted (new_ids in fragment order): feed its entry nodes from the source node's output."""
    if s.fragment is None or source_id is None or source_id not in graph.nodes:
        return
    names = {n["id"]: new for n, new in zip(s.fragment["nodes"], new_ids)}
    for nid, port in s.entries:
        graph.connect(source_id, names[nid], port, source_port)


def insert_suggestion(graph: Graph, s: Suggestion, source_id: str | None, source_port: int = 0, dx: float = 0.0, dy: float = 0.0) -> list[str]:
    """Add the suggestion's flow to the graph (shifted by dx, dy) and connect the source node to its entry nodes. Returns the new node ids."""
    if s.fragment is None:
        return []
    ids = graph.insert_fragment(s.fragment, dx, dy)
    connect_entries(graph, s, ids, source_id, source_port)
    return ids
