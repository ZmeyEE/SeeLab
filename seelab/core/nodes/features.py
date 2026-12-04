"""Feature and find-image-in-image nodes.

    KeypointNode       keypoint detection (ORB, AKAZE, BRISK, SIFT, KAZE, FAST, Harris, Shi-Tomasi)
    FeatureMatchNode   feature matching + homography: find the "reference image" in the scene (handles rotation, scale, perspective)
    TemplateMatchNode  template matching: find a small image identical to the template in the scene (no rotation; optional multi-scale)

Difference between the two "find image" nodes: template matching needs a similar size and angle, is fast and can find several matches; feature matching tolerates rotation and scale but needs enough texture.
The reference image / template can come from the second input (for example a file source); template matching can also take a box drawn in the preview as the template.
"""
import cv2
import numpy as np

from .. import sampling
from ..node import Node, register
from ..params import Param
from .util import bgr, decode_blob, draw_boxes, encode_blob, gray, nms_boxes
from ..i18n import T

_BINARY = {"orb", "akaze", "brisk"}      # Binary descriptors use Hamming distance, the rest use L2


def _make_detector(name: str, n: int):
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


@register
class KeypointNode(Node):
    TYPE = "keypoints"
    TITLE = "特徵點偵測"
    CATEGORY = "特徵"
    KEYWORDS = ("ORB", "AKAZE", "BRISK", "SIFT", "KAZE", "FAST", "Harris", "goodFeaturesToTrack", "corner", "角點", "關鍵點")
    DESC = "找出影像中容易辨認的點（角點、斑點）；各演算法速度與穩定度不同，可直接比較"
    OUTPUTS = (("標註影像", "image"), ("點", "points"))
    PARAMS = (
        Param("method", "演算法", "choice", "orb",
              choices=("orb", "akaze", "brisk", "sift", "kaze", "fast", "harris", "shitomasi")),
        Param("n", "最多點數", "int", 500, 10, 5000, 10),
        Param("threshold", "門檻（FAST／Harris 用）", "int", 30, 1, 255),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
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
            kps = _make_detector(m, p["n"]).detect(g, None)
            pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
            out = cv2.drawKeypoints(bgr(img), kps, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            self.info = {"count": len(pts), "text": T("{0} 個特徵點", len(pts))}
            return out, pts
        out = bgr(img).copy()
        for x, y in pts:
            cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), 1, cv2.LINE_AA)
        self.info = {"count": len(pts), "text": T("{0} 個特徵點", len(pts))}
        return out, pts


@register
class FeatureMatchNode(Node):
    TYPE = "featurematch"
    TITLE = "特徵比對定位"
    CATEGORY = "特徵"
    KEYWORDS = ("findHomography", "BFMatcher", "RANSAC", "object recognition", "以圖找圖", "旋轉", "縮放", "辨識物件", "logo")
    DESC = "在場景中找出參考圖（可旋轉、縮放、透視），畫出外框；參考圖要有足夠紋理"
    INPUTS = (("場景", "image"), ("參考圖", "image"))
    OUTPUTS = (("標註影像", "image"), ("輪廓", "contours"), ("框", "boxes"))
    REQUIRED = 2
    PARAMS = (
        Param("method", "特徵演算法", "choice", "orb", choices=("orb", "akaze", "brisk", "sift", "kaze")),
        Param("n", "最多特徵點（ORB／SIFT）", "int", 1000, 100, 5000, 100),
        Param("ratio", "Lowe ratio（越小越嚴格）", "float", 0.75, 0.4, 0.95, 0.01),
        Param("min_inliers", "最少內點數", "int", 10, 4, 200),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._ref_key = None
        self._ref_feat = None

    def process(self, inputs):
        scene, ref = inputs
        p = self.params
        det = _make_detector(p["method"], p["n"])
        key = (p["method"], p["n"], ref.shape, hash(ref[::8, ::8].tobytes()))
        if key != self._ref_key:                       # The reference image usually does not change, so its features are computed once
            self._ref_feat = det.detectAndCompute(gray(ref), None)
            self._ref_key = key
        kp_r, des_r = self._ref_feat
        kp_s, des_s = det.detectAndCompute(gray(scene), None)
        out = bgr(scene).copy()
        if des_r is None or des_s is None or len(kp_r) < 4 or len(kp_s) < 4:
            self.info = {"count": 0, "text": T("特徵點不足（參考圖或場景太平滑）")}
            return out, [], []
        norm = cv2.NORM_HAMMING if p["method"] in _BINARY else cv2.NORM_L2
        pairs = cv2.BFMatcher(norm).knnMatch(des_r, des_s, k=2)
        good = [m for m, n in (pr for pr in pairs if len(pr) == 2) if m.distance < p["ratio"] * n.distance]
        if len(good) < max(4, p["min_inliers"]):
            self.info = {"count": 0, "text": T("好比對 {0} 個，不足", len(good))}
            return out, [], []
        src = np.float32([kp_r[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_s[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        n_in = int(inl.sum()) if inl is not None else 0
        if H is None or n_in < p["min_inliers"]:
            self.info = {"count": 0, "text": T("內點 {0} 個，不足", n_in)}
            return out, [], []
        h, w = ref.shape[:2]
        quad = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
        quad_i = quad.astype(np.int32)
        if not cv2.isContourConvex(quad_i):
            self.info = {"count": 0, "text": T("投影外框扭曲，視為誤比對")}
            return out, [], []
        cv2.polylines(out, [quad_i], True, (0, 255, 0), 3, cv2.LINE_AA)
        x, y, bw, bh = cv2.boundingRect(quad_i)
        self.info = {"count": 1, "text": T("找到；內點 {0}／好比對 {1}", n_in, len(good))}
        return out, [quad_i], [(x, y, bw, bh, n_in / len(good), "match")]


@register
class TemplateMatchNode(Node):
    TYPE = "template"
    TITLE = "樣板比對"
    CATEGORY = "特徵"
    KEYWORDS = ("matchTemplate", "template", "以圖找圖", "樣板", "找相同", "取樣")
    DESC = "在場景中找出和樣板相同的小圖，可找多個；樣板可接第二個輸入，或在預覽框選一塊"
    INPUTS = (("場景", "image"), ("樣板（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    REQUIRED = 1
    SAMPLE = True
    SAMPLE_HINT = "在預覽圖框選一塊當樣板（會存進專案檔）"
    PARAMS = (
        Param("template", "已儲存的樣板（框選取得）", "blob", ""),
        Param("method", "比對方法", "choice", "ccoeff", choices=("ccoeff", "ccorr", "sqdiff")),
        Param("threshold", "相似度門檻", "float", 0.8, 0.1, 1.0, 0.01),
        Param("multiscale", "多尺度（0.6~1.4 倍）", "bool", False),
        Param("max_n", "最多找幾個", "int", 20, 1, 200),
        Param("iou", "重疊合併 IoU", "float", 0.3, 0.05, 0.95, 0.05),
    )
    _M = {"ccoeff": cv2.TM_CCOEFF_NORMED, "ccorr": cv2.TM_CCORR_NORMED, "sqdiff": cv2.TM_SQDIFF_NORMED}

    def process(self, inputs):
        scene, tpl_in = inputs
        tpl = tpl_in if tpl_in is not None else decode_blob(self.params["template"])
        if tpl is None:
            raise ValueError(T("尚無樣板：請接第二個輸入，或選取後在預覽框選"))
        p = self.params
        if gray(tpl).std() < 1.0:
            raise ValueError(T("樣板幾乎是單一顏色，沒有紋理可比對：請框選包含邊緣或圖案的區域"))
        g, boxes = gray(scene), []
        scales = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4] if p["multiscale"] else [1.0]
        for s in scales:
            t = gray(tpl) if s == 1.0 else cv2.resize(gray(tpl), None, fx=s, fy=s)
            th, tw = t.shape[:2]
            if th < 4 or tw < 4 or th > g.shape[0] or tw > g.shape[1]:
                continue
            res = cv2.matchTemplate(g, t, self._M[p["method"]])
            score = 1 - res if p["method"] == "sqdiff" else res
            ys, xs = np.where(score >= p["threshold"])
            boxes += [(int(x), int(y), tw, th, float(score[y, x]), "") for x, y in zip(xs, ys)]
        boxes = sorted(nms_boxes(boxes, p["iou"]), key=lambda b: -b[4])[:p["max_n"]]
        self.info = {"count": len(boxes), "text": f"找到 {len(boxes)} 個" + (f"，最高 {boxes[0][4]:.2f}" if boxes else "")}
        return draw_boxes(scene, boxes), boxes

    def apply_sample(self, frame, rect, mask=None):
        x0, y0, x1, y1 = rect
        roi = sampling.crop_masked(frame, mask) if mask is not None and mask.any() else frame[y0:y1 + 1, x0:x1 + 1]
        if roi.size:
            self.set_param("template", encode_blob(roi))
