"""Filter and morphology nodes.

Filters (denoise, sharpen, smooth):
    BlurNode        Gaussian / median / mean blur
    BilateralNode   bilateral filter (smooths but keeps edges)
    SharpenNode     unsharp mask
    NLMeansNode     non-local means denoising (good result, very slow)
    MeanShiftNode   mean-shift filter (flattens regions of similar color, a pre-step for color segmentation)
    Filter2DNode    custom convolution kernel (built-in presets: sharpen, emboss, edge, ridge, ...)
Morphology (on binary masks or gray images):
    MorphologyNode  open, close, erode, dilate, gradient, top-hat, black-hat
    DistanceNode    distance transform (distance of each mask point to the boundary; finds object centers, separates touching objects)
    SkeletonNode    thinning to a skeleton (ximgproc, needs opencv-contrib)
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, gray, grow, shrink, to_u8
from ..i18n import T


@register
class BlurNode(Node):
    TYPE = "blur"
    TITLE = "模糊去噪"
    CATEGORY = "濾波"
    KEYWORDS = ("GaussianBlur", "medianBlur", "blur", "smooth", "高斯", "中值", "均值", "平滑", "雜訊")
    DESC = "高斯、中值或均值模糊，放在辨識前可減少雜點"
    PARAMS = (
        Param("method", "方法", "choice", "gaussian", choices=("gaussian", "median", "box")),
        Param("ksize", "核大小（奇數）", "int", 5, 1, 61, 2, odd=True),
    )

    def process(self, inputs):
        img, k, m = inputs[0], self.params["ksize"], self.params["method"]
        if m == "median":
            return cv2.medianBlur(img, min(k, 255))
        if m == "box":
            return cv2.blur(img, (k, k))
        return cv2.GaussianBlur(img, (k, k), 0)


@register
class BilateralNode(Node):
    TYPE = "bilateral"
    TITLE = "雙邊濾波"
    CATEGORY = "濾波"
    KEYWORDS = ("bilateralFilter", "edge preserving", "保邊", "美膚")
    DESC = "平滑同色區域但保留邊緣"
    PARAMS = (
        Param("d", "直徑", "int", 9, 1, 25),
        Param("sigma_color", "色彩 sigma", "int", 75, 1, 255),
        Param("sigma_space", "空間 sigma", "int", 75, 1, 255),
    )

    def process(self, inputs):
        p = self.params
        return cv2.bilateralFilter(inputs[0], p["d"], p["sigma_color"], p["sigma_space"])


@register
class SharpenNode(Node):
    TYPE = "sharpen"
    TITLE = "銳化（反銳化遮罩）"
    CATEGORY = "濾波"
    KEYWORDS = ("unsharp", "sharpen", "addWeighted", "銳利", "模糊補償")
    DESC = "疊加高頻細節讓邊緣更清楚"
    PARAMS = (
        Param("amount", "強度", "float", 1.0, 0.0, 5.0, 0.1),
        Param("sigma", "模糊 sigma", "float", 2.0, 0.5, 20.0, 0.5),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        blur = cv2.GaussianBlur(img, (0, 0), p["sigma"])
        return cv2.addWeighted(img, 1 + p["amount"], blur, -p["amount"], 0)


@register
class NLMeansNode(Node):
    TYPE = "nlmeans"
    TITLE = "非局部均值去噪"
    CATEGORY = "濾波"
    KEYWORDS = ("fastNlMeansDenoising", "denoise", "去噪", "高品質")
    DESC = "高品質去噪，速度很慢（建議先縮小影像）"
    PARAMS = (
        Param("h", "強度 h", "int", 10, 1, 40),
        Param("max_side", "處理時最長邊（px，0＝不縮小）", "int", 960, 0, 8000, 80),
    )

    def process(self, inputs):
        img, size = shrink(inputs[0], self.params["max_side"])
        h = self.params["h"]
        if img.ndim == 2:
            return grow(cv2.fastNlMeansDenoising(img, None, h, 7, 21), size)
        return grow(cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21), size)


@register
class MeanShiftNode(Node):
    TYPE = "meanshift"
    TITLE = "均值漂移濾波"
    CATEGORY = "濾波"
    KEYWORDS = ("pyrMeanShiftFiltering", "mean shift", "色彩分割", "抹平")
    DESC = "把顏色相近的區塊抹成同一色，常用作分割前處理（較慢）"
    PARAMS = (
        Param("sp", "空間半徑", "int", 15, 1, 60),
        Param("sr", "色彩半徑", "int", 30, 1, 120),
        Param("max_side", "處理時最長邊（px，0＝不縮小）", "int", 960, 0, 8000, 80),
    )

    def process(self, inputs):
        img, size = shrink(bgr(inputs[0]), self.params["max_side"])
        return grow(cv2.pyrMeanShiftFiltering(img, self.params["sp"], self.params["sr"]), size)


_KERNELS = {
    "sharpen": "0 -1 0; -1 5 -1; 0 -1 0",
    "emboss": "-2 -1 0; -1 1 1; 0 1 2",
    "edge": "-1 -1 -1; -1 8 -1; -1 -1 -1",
    "ridge": "0 -1 0; -1 4 -1; 0 -1 0",
    "box3": "1 1 1; 1 1 1; 1 1 1",
}


@register
class Filter2DNode(Node):
    TYPE = "filter2d"
    TITLE = "自訂捲積核"
    CATEGORY = "濾波"
    KEYWORDS = ("filter2D", "convolution", "kernel", "捲積", "浮雕", "emboss")
    DESC = "用自己的矩陣做捲積；列用分號隔開，數字用空白隔開"
    PARAMS = (
        Param("preset", "範本", "choice", "sharpen", choices=(*_KERNELS, "custom")),
        Param("custom", "自訂矩陣（範本選 custom 時使用）", "text", "0 1 0; 1 -4 1; 0 1 0"),
        Param("divisor", "除數", "float", 1.0, 0.1, 100.0, 0.5),
    )

    def process(self, inputs):
        p = self.params
        text = p["custom"] if p["preset"] == "custom" else _KERNELS[p["preset"]]
        rows = [[float(v) for v in r.split()] for r in text.split(";") if r.strip()]
        if not rows or len({len(r) for r in rows}) != 1:
            raise ValueError(T("矩陣每列的數字個數必須相同"))
        k = np.array(rows, np.float32) / p["divisor"]
        return cv2.filter2D(inputs[0], -1, k)


@register
class MorphologyNode(Node):
    TYPE = "morph"
    TITLE = "形態學"
    CATEGORY = "形態學"
    KEYWORDS = ("morphologyEx", "erode", "dilate", "open", "close", "gradient", "tophat", "blackhat",
                "侵蝕", "膨脹", "開運算", "閉運算", "去雜點", "補洞")
    DESC = "開（去小雜點）、閉（補洞）、侵蝕、膨脹、梯度、頂帽、黑帽"
    PARAMS = (
        Param("op", "運算", "choice", "open",
              choices=("open", "close", "erode", "dilate", "gradient", "tophat", "blackhat")),
        Param("shape", "核形狀", "choice", "ellipse", choices=("rect", "ellipse", "cross")),
        Param("ksize", "核大小（奇數）", "int", 5, 1, 61, 2, odd=True),
        Param("iterations", "次數", "int", 1, 1, 10),
    )
    _OPS = {"open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE, "erode": cv2.MORPH_ERODE,
            "dilate": cv2.MORPH_DILATE, "gradient": cv2.MORPH_GRADIENT,
            "tophat": cv2.MORPH_TOPHAT, "blackhat": cv2.MORPH_BLACKHAT}
    _SHAPES = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}

    def process(self, inputs):
        p = self.params
        kernel = cv2.getStructuringElement(self._SHAPES[p["shape"]], (p["ksize"], p["ksize"]))
        return cv2.morphologyEx(inputs[0], self._OPS[p["op"]], kernel, iterations=p["iterations"])


@register
class DistanceNode(Node):
    TYPE = "distance"
    TITLE = "距離轉換"
    CATEGORY = "形態學"
    KEYWORDS = ("distanceTransform", "watershed", "中心", "分離相連")
    DESC = "遮罩內每個點到邊界的距離（亮處是物體中心），可用來分離相連物體"
    PARAMS = (Param("metric", "距離", "choice", "l2", choices=("l1", "l2", "chessboard")),)

    def process(self, inputs):
        m = {"l1": cv2.DIST_L1, "l2": cv2.DIST_L2, "chessboard": cv2.DIST_C}[self.params["metric"]]
        d = cv2.distanceTransform((gray(inputs[0]) > 0).astype(np.uint8), m, 3)
        self.info = {"text": T("最大距離 {0:.1f} px", d.max())}
        return to_u8(d)


@register
class SkeletonNode(Node):
    TYPE = "skeleton"
    TITLE = "細化（骨架）"
    CATEGORY = "形態學"
    KEYWORDS = ("thinning", "ximgproc", "skeleton", "骨架", "中心線")
    DESC = "把粗線條或區塊細化成一像素寬的中心線"

    def process(self, inputs):
        import cv2.ximgproc as xi
        return xi.thinning((gray(inputs[0]) > 0).astype(np.uint8) * 255)
