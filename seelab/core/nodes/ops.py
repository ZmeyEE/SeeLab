"""Image operation and analysis nodes: operations on two images, side-by-side comparison, histogram, spectrum, quality metrics, similarity.

BlendNode       weighted blend of two images (overlay, translucency)
AbsDiffNode     pixel-wise absolute difference of two images (find differences, defects)
MaskOpNode      AND / OR / XOR / subtract of two masks
ApplyMaskNode   cut the image out with a mask (paint black outside the mask)
StackNode       show up to three images side by side to compare stages
HistogramNode   histogram chart (gray or B / G / R)
FFTNode         frequency spectrum (periodic texture and blur)
QualityNode     image quality metrics: brightness, contrast, sharpness, over- and under-exposure ratios; use it when adjusting a camera
SimilarityNode  similarity of two images (MSE, PSNR, histogram correlation)
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, gray, to_u8
from ..i18n import T


def _same_size(a, b):
    """Resize b to the size of a and match the channel count of a."""
    if b.shape[:2] != a.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    if a.ndim == 3 and b.ndim == 2:
        b = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    elif a.ndim == 2 and b.ndim == 3:
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return b


@register
class BlendNode(Node):
    TYPE = "blend"
    TITLE = "加權混合"
    CATEGORY = "運算"
    KEYWORDS = ("addWeighted", "overlay", "blend", "疊圖", "半透明", "疊加")
    DESC = "A×權重 + B×(1-權重)，常用來把遮罩或熱圖疊在原圖上"
    INPUTS = (("影像 A", "image"), ("影像 B", "image"))
    REQUIRED = 2
    PARAMS = (Param("alpha", "A 的權重", "float", 0.5, 0.0, 1.0, 0.05),)

    def process(self, inputs):
        a, b = inputs
        a = bgr(a)
        b = bgr(_same_size(a, b))
        return cv2.addWeighted(a, self.params["alpha"], b, 1 - self.params["alpha"], 0)


@register
class AbsDiffNode(Node):
    TYPE = "absdiff"
    TITLE = "差異（相減）"
    CATEGORY = "運算"
    KEYWORDS = ("absdiff", "difference", "瑕疵", "比對", "差異", "變化")
    DESC = "兩張圖逐像素相減取絕對值；和標準圖比對可找出瑕疵或變化"
    INPUTS = (("影像 A", "image"), ("影像 B", "image"))
    REQUIRED = 2

    def process(self, inputs):
        a, b = inputs
        d = cv2.absdiff(a, _same_size(a, b))
        self.info = {"text": T("平均差異 {0:.2f}", d.mean())}
        return d


@register
class MaskOpNode(Node):
    TYPE = "maskop"
    TITLE = "遮罩運算"
    CATEGORY = "運算"
    KEYWORDS = ("bitwise_and", "bitwise_or", "bitwise_xor", "交集", "聯集", "合併遮罩")
    DESC = "兩張遮罩的交集（AND）、聯集（OR）、互斥（XOR）、A 減 B"
    INPUTS = (("遮罩 A", "image"), ("遮罩 B", "image"))
    OUTPUTS = (("遮罩", "image"),)
    REQUIRED = 2
    PARAMS = (Param("op", "運算", "choice", "and", choices=("and", "or", "xor", "sub")),)

    def process(self, inputs):
        a, b = gray(inputs[0]), gray(_same_size(gray(inputs[0]), inputs[1]))
        op = self.params["op"]
        return {"and": cv2.bitwise_and, "or": cv2.bitwise_or, "xor": cv2.bitwise_xor,
                "sub": lambda x, y: cv2.bitwise_and(x, cv2.bitwise_not(y))}[op](a, b)


@register
class ApplyMaskNode(Node):
    TYPE = "applymask"
    TITLE = "套用遮罩"
    CATEGORY = "運算"
    KEYWORDS = ("bitwise_and", "mask", "摳圖", "只留", "去背")
    DESC = "只保留遮罩內的影像，遮罩外塗黑（可改成變暗）"
    INPUTS = (("影像", "image"), ("遮罩", "image"))
    REQUIRED = 2
    PARAMS = (Param("dim", "遮罩外保留亮度（0 = 全黑）", "float", 0.0, 0.0, 1.0, 0.05),)

    def process(self, inputs):
        img, mask = inputs
        m = (gray(_same_size(gray(img), mask)) > 0).astype(np.uint8)
        out = img.copy()
        outside = m == 0
        out[outside] = (img[outside] * self.params["dim"]).astype(img.dtype)
        return out


@register
class StackNode(Node):
    TYPE = "stack"
    TITLE = "並排顯示"
    CATEGORY = "運算"
    KEYWORDS = ("hconcat", "vconcat", "compare", "並排", "比較", "對照")
    DESC = "最多三張圖橫向或直向排在一起，一次看到各階段的結果"
    INPUTS = (("影像 1", "image"), ("影像 2（選接）", "image"), ("影像 3（選接）", "image"))
    REQUIRED = 1
    PARAMS = (Param("direction", "排列", "choice", "horizontal", choices=("horizontal", "vertical")),)

    def process(self, inputs):
        imgs = [bgr(i) for i in inputs if i is not None]
        ref = imgs[0]
        if self.params["direction"] == "horizontal":
            imgs = [cv2.resize(i, (int(i.shape[1] * ref.shape[0] / i.shape[0]), ref.shape[0])) for i in imgs]
            return cv2.hconcat(imgs)
        imgs = [cv2.resize(i, (ref.shape[1], int(i.shape[0] * ref.shape[1] / i.shape[1]))) for i in imgs]
        return cv2.vconcat(imgs)


@register
class HistogramNode(Node):
    TYPE = "histogram"
    TITLE = "直方圖圖表"
    CATEGORY = "運算"
    KEYWORDS = ("calcHist", "histogram", "曝光", "分布", "亮度分布")
    DESC = "畫出像素亮度（或 B／G／R 各通道）分布，判斷曝光是否合適"
    PARAMS = (Param("mode", "模式", "choice", "bgr", choices=("gray", "bgr")),)

    def process(self, inputs):
        img = inputs[0]
        plot = np.full((300, 512, 3), 245, np.uint8)
        chans = [(gray(img), (60, 60, 60))] if (self.params["mode"] == "gray" or img.ndim == 2) else \
            [(img[..., i], c) for i, c in enumerate([(255, 80, 0), (0, 180, 0), (0, 0, 255)])]
        for ch, color in chans:
            h = cv2.calcHist([ch], [0], None, [256], [0, 256]).ravel()
            h = h / max(h.max(), 1) * 280
            pts = np.array([[i * 2, 295 - int(v)] for i, v in enumerate(h)], np.int32)
            cv2.polylines(plot, [pts], False, color, 2, cv2.LINE_AA)
        g = gray(img)
        self.info = {"text": T("平均亮度 {0:.0f}，標準差 {1:.0f}", g.mean(), g.std())}
        return plot


@register
class FFTNode(Node):
    TYPE = "fft"
    TITLE = "頻譜（FFT）"
    CATEGORY = "運算"
    KEYWORDS = ("dft", "fft", "spectrum", "頻域", "週期", "紋理")
    DESC = "二維傅立葉頻譜（對數）；規律紋理會出現亮點，模糊的圖高頻能量低"
    OUTPUTS = (("頻譜", "image"),)

    def process(self, inputs):
        f = np.fft.fftshift(np.fft.fft2(gray(inputs[0]).astype(np.float32)))
        return to_u8(np.log1p(np.abs(f)))


@register
class QualityNode(Node):
    TYPE = "quality"
    TITLE = "畫質指標"
    CATEGORY = "運算"
    KEYWORDS = ("sharpness", "brightness", "contrast", "focus", "exposure", "清晰度", "亮度", "對比", "過曝", "對焦", "調相機")
    DESC = "計算亮度、對比、清晰度（拉普拉斯變異數）與過曝／過暗比例；調相機與光源時看數字，影像原樣通過"

    def process(self, inputs):
        img = inputs[0]
        g = gray(img)
        sharp = cv2.Laplacian(g, cv2.CV_64F).var()
        over, under = (g >= 250).mean(), (g <= 5).mean()
        self.info = {"text": T("亮度 {0:.0f}  對比 {1:.0f}  清晰度 {2:.0f}\n過曝 {3:.1%}  過暗 {4:.1%}", g.mean(), g.std(), sharp, over, under)}
        return img


@register
class SimilarityNode(Node):
    TYPE = "similarity"
    TITLE = "影像相似度"
    CATEGORY = "運算"
    KEYWORDS = ("MSE", "PSNR", "compareHist", "similarity", "相似", "比對", "異動")
    DESC = "兩張圖的 MSE、PSNR 與直方圖相關係數；輸出直方圖相關係數（1 = 完全相同）"
    INPUTS = (("影像 A", "image"), ("影像 B", "image"))
    OUTPUTS = (("相似度", "value"),)
    REQUIRED = 2

    def process(self, inputs):
        a, b = gray(inputs[0]), gray(_same_size(gray(inputs[0]), inputs[1]))
        mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
        psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
        ha, hb = (cv2.calcHist([x], [0], None, [64], [0, 256]) for x in (a, b))
        corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
        self.info = {"text": T("MSE {0:.1f}  PSNR {1:.1f} dB  直方圖相關 {2:.3f}", mse, psnr, corr)}
        return corr
