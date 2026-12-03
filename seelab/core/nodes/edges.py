"""Threshold and edge nodes.

Threshold (gray -> binary mask):
    ThresholdNode   fixed threshold, Otsu, Triangle automatic thresholds
    AdaptiveNode    adaptive threshold (from local brightness; steadier than a fixed threshold under uneven light)
Edges and gradients:
    CannyNode       Canny edges
    SobelNode       Sobel / Scharr gradient
    LaplacianNode   Laplacian (second derivative, often used to measure sharpness)
    LSDNode         line segment detection (LSD), outputs line segments
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, gray, to_u8
from ..i18n import T


@register
class ThresholdNode(Node):
    TYPE = "threshold"
    TITLE = "二值化（門檻）"
    CATEGORY = "門檻"
    KEYWORDS = ("threshold", "otsu", "triangle", "binary", "二值", "黑白", "分割")
    DESC = "固定門檻或 Otsu／Triangle 自動門檻，輸出黑白遮罩"
    OUTPUTS = (("遮罩", "image"),)
    PARAMS = (
        Param("method", "方法", "choice", "binary", choices=("binary", "binary_inv", "otsu", "otsu_inv", "triangle", "tozero")),
        Param("thresh", "門檻值（Otsu／Triangle 會自動算）", "int", 127, 0, 255),
    )

    def process(self, inputs):
        m, t = self.params["method"], self.params["thresh"]
        flags = {"binary": cv2.THRESH_BINARY, "binary_inv": cv2.THRESH_BINARY_INV, "tozero": cv2.THRESH_TOZERO,
                 "otsu": cv2.THRESH_BINARY | cv2.THRESH_OTSU, "otsu_inv": cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
                 "triangle": cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE}[m]
        used, out = cv2.threshold(gray(inputs[0]), t, 255, flags)
        self.info = {"text": T("實際門檻 {0:.0f}", used)}
        return out


@register
class AdaptiveNode(Node):
    TYPE = "adaptive"
    TITLE = "自適應二值化"
    CATEGORY = "門檻"
    KEYWORDS = ("adaptiveThreshold", "local", "光線不均", "文件", "局部")
    DESC = "依每個像素周圍的亮度決定門檻，光線不均時比固定門檻穩"
    OUTPUTS = (("遮罩", "image"),)
    PARAMS = (
        Param("method", "方法", "choice", "gaussian", choices=("gaussian", "mean")),
        Param("block", "區塊大小（奇數）", "int", 31, 3, 201, 2, odd=True),
        Param("c", "常數 C", "int", 5, -50, 50),
        Param("invert", "反相", "bool", False),
    )

    def process(self, inputs):
        p = self.params
        m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if p["method"] == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
        t = cv2.THRESH_BINARY_INV if p["invert"] else cv2.THRESH_BINARY
        return cv2.adaptiveThreshold(gray(inputs[0]), 255, m, t, p["block"], p["c"])


@register
class CannyNode(Node):
    TYPE = "canny"
    TITLE = "Canny 邊緣"
    CATEGORY = "邊緣"
    KEYWORDS = ("Canny", "edge", "邊緣", "輪廓線")
    DESC = "經典邊緣偵測：低門檻連接弱邊緣，高門檻確認強邊緣"
    OUTPUTS = (("邊緣", "image"),)
    PARAMS = (
        Param("t1", "低門檻", "int", 80, 0, 500),
        Param("t2", "高門檻", "int", 160, 0, 500),
        Param("aperture", "Sobel 孔徑（奇數）", "int", 3, 3, 7, 2, odd=True),
        Param("l2", "L2 梯度（較準）", "bool", False),
    )

    def process(self, inputs):
        p = self.params
        return cv2.Canny(gray(inputs[0]), p["t1"], p["t2"], apertureSize=p["aperture"], L2gradient=p["l2"])


@register
class SobelNode(Node):
    TYPE = "sobel"
    TITLE = "Sobel／Scharr 梯度"
    CATEGORY = "邊緣"
    KEYWORDS = ("Sobel", "Scharr", "gradient", "梯度", "方向")
    DESC = "水平、垂直或合成的亮度梯度，Scharr 對細邊緣更敏感"
    PARAMS = (
        Param("kind", "運算子", "choice", "sobel", choices=("sobel", "scharr")),
        Param("direction", "方向", "choice", "both", choices=("x", "y", "both")),
        Param("ksize", "核大小（Sobel，奇數）", "int", 3, 1, 7, 2, odd=True),
    )

    def process(self, inputs):
        g, p = gray(inputs[0]), self.params

        def d(dx, dy):
            if p["kind"] == "scharr":
                return cv2.Scharr(g, cv2.CV_32F, dx, dy)
            return cv2.Sobel(g, cv2.CV_32F, dx, dy, ksize=p["ksize"])
        if p["direction"] == "x":
            return to_u8(np.abs(d(1, 0)))
        if p["direction"] == "y":
            return to_u8(np.abs(d(0, 1)))
        return to_u8(cv2.magnitude(d(1, 0), d(0, 1)))


@register
class LaplacianNode(Node):
    TYPE = "laplacian"
    TITLE = "拉普拉斯"
    CATEGORY = "邊緣"
    KEYWORDS = ("Laplacian", "sharpness", "清晰度", "對焦", "二階導數")
    DESC = "二階導數邊緣；變異數可當對焦清晰度指標"
    PARAMS = (Param("ksize", "核大小（奇數）", "int", 3, 1, 7, 2, odd=True),)

    def process(self, inputs):
        lap = cv2.Laplacian(gray(inputs[0]), cv2.CV_32F, ksize=self.params["ksize"])
        self.info = {"text": T("清晰度（變異數）{0:.1f}", lap.var())}
        return to_u8(np.abs(lap))


@register
class LSDNode(Node):
    TYPE = "lsd"
    TITLE = "線段偵測 LSD"
    CATEGORY = "邊緣"
    KEYWORDS = ("LineSegmentDetector", "line", "線段", "直線", "不用調參")
    DESC = "不需調參數的線段偵測，輸出線段與標註圖"
    OUTPUTS = (("標註影像", "image"), ("線", "lines"))
    PARAMS = (Param("min_len", "最短長度 (px)", "int", 20, 0, 1000),)

    def process(self, inputs):
        img = inputs[0]
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        found = lsd.detect(gray(img))[0]
        lines = []
        out = bgr(img).copy()
        for l in (found.reshape(-1, 4) if found is not None else []):
            if np.hypot(l[2] - l[0], l[3] - l[1]) >= self.params["min_len"]:
                lines.append(tuple(float(v) for v in l))
                cv2.line(out, (int(l[0]), int(l[1])), (int(l[2]), int(l[3])), (0, 200, 0), 1, cv2.LINE_AA)
        self.info = {"count": len(lines), "text": T("{0} 條線段", len(lines))}
        return out, lines
