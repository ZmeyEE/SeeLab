"""Color and brightness nodes.

HSVFilterNode    HSV range filter (with hue wrap-around and box sampling), outputs a mask
ColorConvertNode color space conversion (gray, HSV, LAB, YCrCb, RGB, HLS, LUV)
ChannelSplitNode channel split (three outputs, each a gray image of one channel)
InRangeNode      range filter in any color space other than HSV (for example LAB)
EqualizeNode / CLAHENode histogram equalization (global / local), improves uneven lighting
BrightnessNode   brightness, contrast, gamma
NormalizeNode    linear stretch of values to 0-255
InvertNode       invert
WhiteBalanceNode gray-world white balance
KMeansNode       K-means color quantization (reduce the image to K colors)
"""
import cv2
import numpy as np

from .. import sampling
from ..node import Node, register
from ..params import Param
from ..stats import hsv_histograms, hsv_mask, suggest_hsv_range
from .util import bgr, gray, to_u8
from ..i18n import T

_SPACES = {"hsv": cv2.COLOR_BGR2HSV, "lab": cv2.COLOR_BGR2LAB, "ycrcb": cv2.COLOR_BGR2YCrCb,
           "rgb": cv2.COLOR_BGR2RGB, "hls": cv2.COLOR_BGR2HLS, "luv": cv2.COLOR_BGR2LUV}


@register
class HSVFilterNode(Node):
    TYPE = "hsv"
    TITLE = "HSV 色彩篩選"
    CATEGORY = "色彩"
    KEYWORDS = ("inrange", "color", "hue", "hsb", "顏色", "色相", "紅色", "遮罩", "色彩分割", "取樣")
    DESC = "依色相／飽和／亮度範圍選出顏色（色相下限大於上限＝環繞，用於紅色）；可在預覽框選目標自動取樣"
    OUTPUTS = (("遮罩", "image"),)
    SAMPLE = True
    SAMPLE_HINT = "在預覽圖框選目標，自動算出涵蓋該區域的 HSV 範圍"
    PARAMS = (
        Param("h", "色相 Hue", "range", [0, 179], 0, 179, wrap=True),
        Param("s", "飽和 Saturation", "range", [0, 255], 0, 255),
        Param("v", "亮度 Value", "range", [0, 255], 0, 255),
    )

    def process(self, inputs):
        img = inputs[0]
        if img.ndim != 3:
            raise ValueError(T("HSV 篩選需要彩色影像"))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        p = self.params
        mask = hsv_mask(hsv, p["h"], p["s"], p["v"])
        self.info = {"hist": hsv_histograms(hsv), "text": T("命中 {0:.1%}", np.count_nonzero(mask) / mask.size)}
        return mask

    def apply_sample(self, frame, rect, mask=None):
        roi = sampling.region(frame, rect, mask)
        if roi.size == 0:
            return
        for k, v in suggest_hsv_range(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)).items():
            self.set_param(k, v)


@register
class ColorConvertNode(Node):
    TYPE = "cvtcolor"
    TITLE = "色彩空間轉換"
    CATEGORY = "色彩"
    KEYWORDS = ("cvtColor", "gray", "grayscale", "hsv", "lab", "rgb", "灰階", "黑白", "色彩空間")
    DESC = "BGR 轉灰階、HSV、LAB、YCrCb、RGB、HLS、LUV"
    PARAMS = (Param("to", "目標空間", "choice", "gray", choices=("gray", *_SPACES)),)

    def process(self, inputs):
        img, to = inputs[0], self.params["to"]
        if to == "gray":
            return gray(img)
        return cv2.cvtColor(bgr(img), _SPACES[to])


@register
class ChannelSplitNode(Node):
    TYPE = "split"
    TITLE = "通道拆分"
    CATEGORY = "色彩"
    KEYWORDS = ("split", "channel", "通道", "分離", "B", "G", "R")
    DESC = "把影像拆成三個單通道灰階圖（可先轉到 HSV、LAB 再拆）"
    OUTPUTS = (("通道 1", "image"), ("通道 2", "image"), ("通道 3", "image"))
    PARAMS = (Param("space", "拆分前的色彩空間", "choice", "bgr", choices=("bgr", "hsv", "lab", "ycrcb", "hls")),)

    def process(self, inputs):
        img = bgr(inputs[0])
        if self.params["space"] != "bgr":
            img = cv2.cvtColor(img, _SPACES[self.params["space"]])
        a, b, c = cv2.split(img)
        return a, b, c


@register
class InRangeNode(Node):
    TYPE = "inrange"
    TITLE = "色彩範圍（任意空間）"
    CATEGORY = "色彩"
    KEYWORDS = ("inRange", "lab", "bgr", "ycrcb", "範圍", "遮罩")
    DESC = "在 BGR／LAB／YCrCb／HLS 等空間以三個通道的範圍產生遮罩（數值是 OpenCV 的 0–255 刻度；要用真實單位請用 CIELAB、HSL 等專用的色彩篩選）"
    OUTPUTS = (("遮罩", "image"),)
    PARAMS = (
        Param("space", "色彩空間", "choice", "lab", choices=("bgr", "lab", "ycrcb", "hls", "luv")),
        Param("c1", "通道 1", "range", [0, 255], 0, 255),
        Param("c2", "通道 2", "range", [0, 255], 0, 255),
        Param("c3", "通道 3", "range", [0, 255], 0, 255),
    )

    def process(self, inputs):
        img = bgr(inputs[0])
        if self.params["space"] != "bgr":
            img = cv2.cvtColor(img, _SPACES[self.params["space"]])
        p = self.params
        return cv2.inRange(img, (p["c1"][0], p["c2"][0], p["c3"][0]), (p["c1"][1], p["c2"][1], p["c3"][1]))


@register
class EqualizeNode(Node):
    TYPE = "equalize"
    TITLE = "直方圖均衡"
    CATEGORY = "色彩"
    KEYWORDS = ("equalizeHist", "histogram", "對比", "均衡")
    DESC = "全域直方圖均衡，拉開對比（彩色圖只處理亮度）"

    def process(self, inputs):
        img = inputs[0]
        if img.ndim == 2:
            return cv2.equalizeHist(img)
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


@register
class CLAHENode(Node):
    TYPE = "clahe"
    TITLE = "CLAHE 局部均衡"
    CATEGORY = "色彩"
    KEYWORDS = ("createCLAHE", "adaptive histogram", "光線不均", "局部對比", "逆光")
    DESC = "限制對比的局部直方圖均衡，處理光線不均與逆光"
    PARAMS = (
        Param("clip", "對比上限", "float", 2.0, 0.5, 40.0, 0.5),
        Param("tile", "區塊大小", "int", 8, 2, 32),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        c = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=(p["tile"], p["tile"]))
        if img.ndim == 2:
            return c.apply(img)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = c.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


@register
class BrightnessNode(Node):
    TYPE = "brightness"
    TITLE = "亮度／對比／Gamma"
    CATEGORY = "色彩"
    KEYWORDS = ("convertScaleAbs", "gamma", "contrast", "亮度", "對比", "曝光")
    DESC = "線性調整亮度與對比，再套用 gamma 曲線"
    PARAMS = (
        Param("alpha", "對比倍率", "float", 1.0, 0.1, 5.0, 0.1),
        Param("beta", "亮度位移", "int", 0, -255, 255),
        Param("gamma", "Gamma", "float", 1.0, 0.1, 5.0, 0.1),
    )

    def process(self, inputs):
        p = self.params
        out = cv2.convertScaleAbs(inputs[0], alpha=p["alpha"], beta=p["beta"])
        if p["gamma"] != 1.0:
            lut = (np.linspace(0, 1, 256) ** (1.0 / p["gamma"]) * 255).astype(np.uint8)
            out = cv2.LUT(out, lut)
        return out


@register
class NormalizeNode(Node):
    TYPE = "normalize"
    TITLE = "正規化（拉伸到 0~255）"
    CATEGORY = "色彩"
    KEYWORDS = ("normalize", "minmax", "拉伸", "標準化")
    DESC = "把最小值到最大值線性拉伸到 0~255"

    def process(self, inputs):
        return to_u8(inputs[0])


@register
class InvertNode(Node):
    TYPE = "invert"
    TITLE = "反相"
    CATEGORY = "色彩"
    KEYWORDS = ("bitwise_not", "negative", "負片", "反轉")
    DESC = "每個像素取補數（遮罩的黑白對調）"

    def process(self, inputs):
        return cv2.bitwise_not(inputs[0])


@register
class WhiteBalanceNode(Node):
    TYPE = "whitebalance"
    TITLE = "白平衡（灰色世界）"
    CATEGORY = "色彩"
    KEYWORDS = ("white balance", "gray world", "色偏", "色溫")
    DESC = "假設整體平均為灰色，修正整體色偏"

    def process(self, inputs):
        img = bgr(inputs[0]).astype(np.float32)
        means = img.reshape(-1, 3).mean(0)
        scale = means.mean() / np.maximum(means, 1e-6)
        return np.clip(img * scale, 0, 255).astype(np.uint8)


@register
class KMeansNode(Node):
    TYPE = "kmeans"
    TITLE = "K-means 色彩量化"
    CATEGORY = "色彩"
    KEYWORDS = ("kmeans", "clustering", "quantization", "分群", "主色", "色彩分割")
    DESC = "把畫面顏色歸成 K 種，用來看主色或做色彩分割"
    PARAMS = (Param("k", "K（顏色數）", "int", 4, 2, 16),)

    def process(self, inputs):
        img, k = bgr(inputs[0]), self.params["k"]
        h, w = img.shape[:2]
        scale = min(1.0, 160 / max(w, 1))             # Find the centers on a shrunken image only and assign them back to the full image; an order of magnitude faster
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, centers = cv2.kmeans(small, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        flat = img.reshape(-1, 1, 3).astype(np.float32)
        d = np.linalg.norm(flat - centers[None, :, :], axis=2)
        out = centers[d.argmin(1)].astype(np.uint8).reshape(h, w, 3)
        self.info = {"text": "主色 BGR: " + " ".join(str(tuple(int(v) for v in c)) for c in centers[:6])}
        return out
