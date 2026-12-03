"""Contour and shape nodes: turn a binary mask or an edge image into "which objects are there and what shape".

    ContourNode        find contours and filter by area; outputs annotated image, contours, boxes
    ShapeNode          shape classification (triangle, quadrilateral, square, circle, ...), outputs labeled boxes
    HullNode           convex hull
    MinRectNode        minimum-area rotated rectangle (more accurate than an axis-aligned box for tilted objects)
    HoughCirclesNode   Hough circle detection
    HoughLinesNode     probabilistic Hough line detection
    ComponentsNode     connected components (area and center of each white region)
    WatershedNode      watershed (separates touching objects)
    BlobNode           SimpleBlobDetector (filters blobs by area, circularity, inertia, ...)
    MSERNode           MSER maximally stable regions (often used to find text candidates)
The input mask can come from any single-channel image: HSV filter, threshold, Canny, background subtraction, morphology, and so on.
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, draw_boxes, gray, label_color
from ..i18n import T


def _external_contours(mask, mode="external"):
    m = {"external": cv2.RETR_EXTERNAL, "list": cv2.RETR_LIST, "tree": cv2.RETR_TREE}[mode]
    return cv2.findContours(gray(mask), m, cv2.CHAIN_APPROX_SIMPLE)[0]


@register
class ContourNode(Node):
    TYPE = "contours"
    TITLE = "輪廓偵測"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("findContours", "contour", "boundingRect", "計數", "面積", "物件", "blob")
    DESC = "找出遮罩中的每一塊物體，依面積過濾；輸出標註圖、輪廓、框（框的 score 為面積）"
    INPUTS = (("遮罩", "image"), ("背景影像（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("輪廓", "contours"), ("框", "boxes"))
    REQUIRED = 1
    PARAMS = (
        Param("mode", "取得方式", "choice", "external", choices=("external", "list", "tree")),
        Param("min_area", "最小面積 (px)", "int", 500, 0, 1000000, 50),
        Param("max_area", "最大面積 (px，0 = 不限)", "int", 0, 0, 10000000, 100),
        Param("draw_contour", "畫輪廓線", "bool", False),
    )

    def process(self, inputs):
        mask, bg = inputs[0], inputs[1]
        canvas = bgr(bg).copy() if bg is not None else bgr(mask).copy()
        lo, hi = self.params["min_area"], self.params["max_area"]
        keep, boxes = [], []
        for c in _external_contours(mask, self.params["mode"]):
            area = cv2.contourArea(c)
            if area < lo or (hi and area > hi):
                continue
            keep.append(c)
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, w, h, float(area), ""))
        if self.params["draw_contour"]:
            cv2.drawContours(canvas, keep, -1, (0, 255, 255), 2)
        for i, b in enumerate(boxes, 1):
            cv2.rectangle(canvas, (b[0], b[1]), (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 2)
            cv2.putText(canvas, f"#{i} {int(b[4])}", (b[0], max(14, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"count: {len(boxes)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        self.info = {"count": len(boxes), "text": T("共 {0} 個", len(boxes))}
        return canvas, keep, boxes


@register
class ShapeNode(Node):
    TYPE = "shapes"
    TITLE = "形狀分類"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("approxPolyDP", "shape", "triangle", "rectangle", "circle", "三角形", "四邊形", "圓形", "多邊形")
    DESC = "依輪廓的頂點數與圓度判斷三角形、四邊形、正方形、五邊形、圓形等"
    INPUTS = (("輪廓", "contours"), ("背景影像（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("epsilon", "近似精度（周長比例 %）", "float", 3.0, 0.5, 10.0, 0.5),
        Param("circle", "圓度門檻（越接近 1 越圓）", "float", 0.82, 0.5, 1.0, 0.01),
    )

    def process(self, inputs):
        contours, bg = inputs
        canvas = bgr(bg).copy() if bg is not None else np.zeros((480, 640, 3), np.uint8)
        boxes = []
        for c in contours:
            peri = cv2.arcLength(c, True)
            area = cv2.contourArea(c)
            if peri == 0:
                continue
            circ = 4 * np.pi * area / (peri * peri)
            n = len(cv2.approxPolyDP(c, self.params["epsilon"] / 100 * peri, True))
            x, y, w, h = cv2.boundingRect(c)
            if circ >= self.params["circle"] and n > 5:
                name = "circle"
            elif n == 3:
                name = "triangle"
            elif n == 4:
                name = "square" if 0.9 <= w / max(h, 1) <= 1.1 else "rectangle"
            elif n == 5:
                name = "pentagon"
            else:
                name = f"{n}-gon"
            boxes.append((x, y, w, h, float(circ), name))
        counts: dict[str, int] = {}
        for b in boxes:
            counts[b[5]] = counts.get(b[5], 0) + 1
        self.info = {"count": len(boxes), "text": "  ".join(f"{k}:{v}" for k, v in counts.items()) or "無"}
        return draw_boxes(canvas, boxes), boxes


@register
class HullNode(Node):
    TYPE = "hull"
    TITLE = "凸包"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("convexHull", "convex", "凸包", "手勢")
    DESC = "把每個輪廓包成最小凸多邊形（手勢、不規則物體常用）"
    INPUTS = (("輪廓", "contours"),)
    OUTPUTS = (("輪廓", "contours"),)

    def process(self, inputs):
        return [cv2.convexHull(c) for c in inputs[0]]


@register
class MinRectNode(Node):
    TYPE = "minrect"
    TITLE = "最小外接旋轉矩形"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("minAreaRect", "rotated rect", "旋轉框", "角度", "朝向")
    DESC = "傾斜物體的旋轉外接框，並顯示角度；輸出為四角點輪廓"
    INPUTS = (("輪廓", "contours"), ("背景影像（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("輪廓", "contours"))
    PARAMS = (Param("min_area", "最小面積 (px)", "int", 100, 0, 1000000, 50),)

    def process(self, inputs):
        contours, bg = inputs
        canvas = bgr(bg).copy() if bg is not None else np.zeros((480, 640, 3), np.uint8)
        out, texts = [], []
        for c in contours:
            if cv2.contourArea(c) < self.params["min_area"]:
                continue
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect).astype(np.int32).reshape(-1, 1, 2)
            out.append(box)
            cv2.polylines(canvas, [box], True, (0, 200, 0), 2)
            cv2.putText(canvas, f"{rect[2]:.0f}deg", tuple(int(v) for v in rect[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            texts.append(f"{rect[2]:.0f}°")
        self.info = {"count": len(out), "text": "角度 " + " ".join(texts[:8])}
        return canvas, out


@register
class HoughCirclesNode(Node):
    TYPE = "houghcircles"
    TITLE = "Hough 圓偵測"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("HoughCircles", "circle", "圓", "圓形", "硬幣", "球")
    DESC = "直接在灰階圖上找圓，不需要先二值化"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("dp", "累加器解析度倍數", "float", 1.2, 1.0, 3.0, 0.1),
        Param("min_dist", "圓心最小間距", "int", 30, 1, 2000),
        Param("param1", "Canny 高門檻", "int", 100, 10, 400),
        Param("param2", "累加器門檻（越小越多圓）", "int", 30, 5, 200),
        Param("min_r", "最小半徑", "int", 10, 0, 2000),
        Param("max_r", "最大半徑（0 = 不限）", "int", 0, 0, 4000),
        Param("max_side", "計算用最長邊（縮小加速，0 = 不縮）", "int", 480, 0, 4000),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        g = cv2.medianBlur(gray(img), 5)
        # The time of HoughCircles explodes with the number of edge points (47 s per photo at 1080 px wide), so shrink first and scale the result back.
        # Radius and distance parameters stay in original-image pixels; convert them by the same ratio here.
        # shortcut: after shrinking the position error is about 1/s pixels; set max_side to 0 when small circles must be located precisely.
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
        self.info = {"count": len(boxes), "text": T("{0} 個圓", len(boxes))}
        return out, boxes


@register
class HoughLinesNode(Node):
    TYPE = "houghlines"
    TITLE = "Hough 直線偵測"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("HoughLinesP", "line", "直線", "車道", "邊界")
    DESC = "在邊緣圖（例如 Canny 輸出）上找直線段"
    OUTPUTS = (("標註影像", "image"), ("線", "lines"))
    PARAMS = (
        Param("rho", "距離解析度 (px)", "float", 1.0, 0.5, 5.0, 0.5),
        Param("theta", "角度解析度 (度)", "float", 1.0, 0.1, 10.0, 0.1),
        Param("threshold", "投票門檻", "int", 80, 1, 500),
        Param("min_len", "最短線長", "int", 40, 1, 2000),
        Param("max_gap", "最大斷裂", "int", 10, 0, 500),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        found = cv2.HoughLinesP(gray(img), p["rho"], np.deg2rad(p["theta"]), p["threshold"],
                                minLineLength=p["min_len"], maxLineGap=p["max_gap"])
        lines = [tuple(float(v) for v in l[0]) for l in found] if found is not None else []
        out = bgr(img).copy()
        for x1, y1, x2, y2 in lines:
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2, cv2.LINE_AA)
        self.info = {"count": len(lines), "text": T("{0} 條直線", len(lines))}
        return out, lines


@register
class ComponentsNode(Node):
    TYPE = "components"
    TITLE = "連通元件"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("connectedComponentsWithStats", "labeling", "標記", "區塊", "計數")
    DESC = "替每一塊相連的白色區域編號，輸出彩色標記圖與每塊的框（score 為面積）"
    OUTPUTS = (("標記影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("min_area", "最小面積 (px)", "int", 100, 0, 1000000, 50),
        Param("connectivity", "連通性", "choice", "8", choices=("4", "8")),
    )

    def process(self, inputs):
        mask = (gray(inputs[0]) > 0).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=int(self.params["connectivity"]))
        out = np.zeros((*mask.shape, 3), np.uint8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, a = (int(v) for v in stats[i])
            if a < self.params["min_area"]:
                continue
            out[labels == i] = label_color(i)
            boxes.append((x, y, w, h, float(a), ""))
        self.info = {"count": len(boxes), "text": T("{0} 塊", len(boxes))}
        return out, boxes


@register
class WatershedNode(Node):
    TYPE = "watershed"
    TITLE = "分水嶺（分離相連物體）"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("watershed", "distanceTransform", "分離", "相連", "重疊", "硬幣", "計數")
    DESC = "遮罩中黏在一起的物體，用距離轉換找中心再切開並計數"
    INPUTS = (("遮罩", "image"), ("背景影像（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("seed", "種子門檻（最大距離的比例 %）", "int", 50, 5, 95),
        Param("min_area", "最小面積 (px)", "int", 100, 0, 1000000, 50),
    )

    def process(self, inputs):
        mask, bg = inputs
        m = (gray(mask) > 0).astype(np.uint8) * 255
        canvas = bgr(bg).copy() if bg is not None else bgr(m).copy()
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        if dist.max() == 0:
            self.info = {"count": 0, "text": T("0 個")}
            return canvas, []
        _, seeds = cv2.threshold(dist, dist.max() * self.params["seed"] / 100, 255, cv2.THRESH_BINARY)
        seeds = seeds.astype(np.uint8)
        unknown = cv2.subtract(m, seeds)
        n, markers = cv2.connectedComponents(seeds)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(bgr(canvas).copy(), markers.astype(np.int32))
        boxes = []
        for i in range(2, n + 1):
            region = (markers == i).astype(np.uint8)
            if region.sum() < self.params["min_area"]:
                continue
            x, y, w, h = cv2.boundingRect(region)
            boxes.append((x, y, w, h, float(region.sum()), ""))
        canvas[markers == -1] = (0, 0, 255)
        self.info = {"count": len(boxes), "text": T("{0} 個", len(boxes))}
        return draw_boxes(canvas, boxes), boxes


@register
class BlobNode(Node):
    TYPE = "blob"
    TITLE = "斑點偵測 Blob"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("SimpleBlobDetector", "blob", "斑點", "圓度", "慣性")
    DESC = "依面積、圓度、凸度、慣性比篩選斑點，輸出圓心"
    OUTPUTS = (("標註影像", "image"), ("點", "points"))
    PARAMS = (
        Param("min_area", "最小面積", "int", 100, 1, 1000000, 10),
        Param("max_area", "最大面積", "int", 50000, 1, 10000000, 100),
        Param("circularity", "最小圓度（0 = 不篩）", "float", 0.0, 0.0, 1.0, 0.05),
        Param("dark", "找暗斑點（否則找亮的）", "bool", True),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        prm = cv2.SimpleBlobDetector_Params()
        prm.filterByArea, prm.minArea, prm.maxArea = True, p["min_area"], p["max_area"]
        prm.filterByColor, prm.blobColor = True, 0 if p["dark"] else 255
        prm.filterByCircularity = p["circularity"] > 0
        if p["circularity"] > 0:                       # 0 cannot be used for "no filtering": OpenCV still requires the lower bound to be greater than 0
            prm.minCircularity = p["circularity"]
        kps = cv2.SimpleBlobDetector_create(prm).detect(gray(img))
        pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
        out = cv2.drawKeypoints(bgr(img), kps, None, (0, 255, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        self.info = {"count": len(kps), "text": T("{0} 個斑點", len(kps))}
        return out, pts


@register
class MSERNode(Node):
    TYPE = "mser"
    TITLE = "MSER 穩定區域"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("MSER", "text region", "文字區域", "穩定極值")
    DESC = "找亮度穩定的區域，常用來框出文字或標誌候選區"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("delta", "穩定度 delta", "int", 5, 1, 50),
        Param("min_area", "最小面積", "int", 60, 1, 100000),
        Param("max_area", "最大面積", "int", 14400, 10, 1000000, 100),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        mser = cv2.MSER_create(p["delta"], p["min_area"], p["max_area"])
        _, rects = mser.detectRegions(gray(img))
        boxes = [(int(x), int(y), int(w), int(h), 1.0, "") for x, y, w, h in rects]
        self.info = {"count": len(boxes), "text": T("{0} 個區域", len(boxes))}
        return draw_boxes(img, boxes, 1, False), boxes
