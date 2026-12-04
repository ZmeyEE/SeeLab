"""Color filter nodes beyond HSV: one range filter per color space, plus a "close to this color" filter.

RGBFilterNode      R, G, B ranges                                   (what screen colors and most photo editors show)
HSLFilterNode      hue in degrees, saturation and lightness in %      (CSS hsl())
LabFilterNode      CIELAB L*, a*, b* in real units                    (measurement, ΔE work)
OKLCHFilterNode    OKLab in polar form: lightness, chroma, hue        (modern perceptual space, CSS oklch())
CMYKFilterNode     C, M, Y, K in %                                    (print; naive conversion, see colorspaces.to_cmyk)
ColorDistanceNode  target color given as HEX or boxed in the preview, pixels within a color difference (ΔE) tolerance are kept

HSV (also known as HSB) is in color.py. All filters output a 0/255 mask, show real histograms behind the sliders, and support box sampling.
The math lives in core/colorspaces.py so it can be tested without any UI.
"""
import numpy as np

from ..colorspaces import (METHODS, SPACES, convert, delta_e, histograms, parse_hex, range_mask, suggest_ranges, target_lab,
                           to_hex)
from ..i18n import T
from .. import sampling
from ..node import Node, register
from ..params import Param
from .util import bgr, grow, shrink


def _range_params(space: str) -> tuple:
    """The Param declarations of a space: one "range" slider per channel, in the natural units of that channel."""
    return tuple(Param(c.key, c.label, "range", [c.lo, c.hi], c.lo, c.hi, wrap=c.wrap) for c in SPACES[space])


class _SpaceFilter(Node):
    """Shared behavior of the range filters; a subclass only names its SPACE and declares PARAMS = _range_params(SPACE)."""
    SPACE = ""
    CATEGORY = "色彩"
    OUTPUTS = (("遮罩", "image"),)
    SAMPLE = True
    SAMPLE_HINT = "在預覽圖框選目標，自動算出涵蓋該區域的範圍"

    def process(self, inputs):
        img = inputs[0]
        if img.ndim != 3:
            raise ValueError(T("色彩篩選需要彩色影像"))
        chans = SPACES[self.SPACE]
        data = convert(img, self.SPACE)
        mask = range_mask(data, [self.params[c.key] for c in chans], chans)
        self.info = {"hist": histograms(data, chans), "text": T("命中 {0:.1%}", np.count_nonzero(mask) / mask.size)}
        return mask

    def apply_sample(self, frame, rect, mask=None):
        roi = sampling.region(frame, rect, mask)
        if roi.size == 0:
            return
        for k, v in suggest_ranges(convert(bgr(roi), self.SPACE), SPACES[self.SPACE]).items():
            self.set_param(k, v)


@register
class RGBFilterNode(_SpaceFilter):
    TYPE = "rgbfilter"
    TITLE = "RGB 色彩篩選"
    SPACE = "rgb"
    KEYWORDS = ("rgb", "red green blue", "紅綠藍", "顏色", "遮罩", "inrange", "取樣")
    DESC = "依紅、綠、藍三個通道的範圍選出顏色（0–255）；可在預覽框選目標自動取樣"
    PARAMS = _range_params("rgb")


@register
class HSLFilterNode(_SpaceFilter):
    TYPE = "hslfilter"
    TITLE = "HSL 色彩篩選"
    SPACE = "hsl"
    KEYWORDS = ("hsl", "hls", "hue", "lightness", "色相", "亮度", "顏色", "遮罩", "取樣")
    DESC = "依色相（度）、飽和度（%）、亮度（%）選出顏色，單位同網頁 CSS 的 hsl()；色相下限大於上限＝環繞（紅色）"
    PARAMS = _range_params("hsl")


@register
class LabFilterNode(_SpaceFilter):
    TYPE = "labfilter"
    TITLE = "CIELAB 色彩篩選"
    SPACE = "lab"
    KEYWORDS = ("lab", "cielab", "l*a*b*", "色彩科學", "明度", "顏色", "遮罩", "取樣")
    DESC = "在 CIELAB 空間依 L*（0–100）、a*、b*（真實單位，不是 OpenCV 的 0–255）選出顏色；a*：負綠正紅，b*：負藍正黃"
    PARAMS = _range_params("lab")


@register
class OKLCHFilterNode(_SpaceFilter):
    TYPE = "oklchfilter"
    TITLE = "OKLCH 色彩篩選"
    SPACE = "oklch"
    KEYWORDS = ("oklch", "oklab", "perceptual", "感知", "色度", "顏色", "遮罩", "取樣")
    DESC = "在 OKLab 的極座標（明度、色度、色相）選出顏色；比 HSV 更貼近人眼感受，色度與明度的數值乘以 100；色相下限大於上限＝環繞"
    PARAMS = _range_params("oklch")


@register
class CMYKFilterNode(_SpaceFilter):
    TYPE = "cmykfilter"
    TITLE = "CMYK 色彩篩選"
    SPACE = "cmyk"
    KEYWORDS = ("cmyk", "cyan magenta yellow key", "印刷", "青", "洋紅", "黃", "黑", "顏色", "遮罩", "取樣")
    DESC = "依青、洋紅、黃、黑四個通道（%）選出顏色；用簡單公式換算，不含印表機色彩描述檔，只適合粗略區分"
    PARAMS = _range_params("cmyk")


@register
class ColorDistanceNode(Node):
    TYPE = "colordist"
    TITLE = "色差篩選（目標色）"
    CATEGORY = "色彩"
    KEYWORDS = ("hex", "deltaE", "ΔE", "ciede2000", "color difference", "eyedropper", "色差", "吸管", "目標色", "顏色", "遮罩", "取樣")
    DESC = "輸入 HEX 色碼（或在預覽框選一塊顏色當目標），保留色差在容許值以內的像素；色差愈小愈接近，約 2.3 是剛好看得出差異"
    OUTPUTS = (("遮罩", "image"), ("相似度圖", "image"))
    SAMPLE = True
    SAMPLE_HINT = "在預覽圖框選目標，取中位數顏色當目標色，並依該區域的色差自動設容許值"
    PARAMS = (
        Param("hex", "目標色 HEX（例如 #FF8800）", "text", "#FF0000"),
        Param("method", "色差公式", "choice", "CIEDE2000", choices=METHODS),
        Param("tol", "容許色差 ΔE", "float", 12.0, 0.5, 100.0, 0.5),
        Param("max_side", "處理時最長邊（px，0＝不縮小）", "int", 960, 0, 8000, 80),   # CIEDE2000 costs about 0.4 s at 1080p
    )

    def process(self, inputs):
        img = inputs[0]
        if img.ndim != 3:
            raise ValueError(T("色彩篩選需要彩色影像"))
        try:
            rgb = parse_hex(self.params["hex"])
        except ValueError:
            raise ValueError(T("HEX 色碼要像 #FF8800（六碼，或三碼 #F80）")) from None
        tol, method = float(self.params["tol"]), self.params["method"]
        small, orig = shrink(img, self.params["max_side"])
        d = delta_e(small, rgb, method)
        mask = (d <= tol).astype(np.uint8) * 255
        similarity = np.clip(255.0 * (1.0 - d / (2.0 * tol)), 0, 255).astype(np.uint8)     # bright = close; black from twice the tolerance on
        t = target_lab(rgb, method)
        space = "OKLab×100" if method == "OKLab" else "Lab"
        self.info = {"text": T("目標 {0} → {1} ({2:.0f}, {3:.0f}, {4:.0f})　命中 {5:.1%}", to_hex(rgb), space, t[0], t[1], t[2],
                               np.count_nonzero(mask) / mask.size)}
        if orig is not None:                                            # back to the original size; nearest keeps the mask strictly 0 / 255
            mask, similarity = grow(mask, orig, nearest=True), grow(similarity, orig)
        return mask, similarity

    def apply_sample(self, frame, rect, mask=None):
        roi = bgr(sampling.region(frame, rect, mask))
        if roi.size == 0:
            return
        med = np.median(roi.reshape(-1, 3), axis=0)                     # median, so a few stray pixels do not shift the target
        rgb = (med[2], med[1], med[0])
        d = delta_e(roi, tuple(int(round(v)) for v in rgb), self.params["method"])
        self.set_param("hex", to_hex(rgb))
        self.set_param("tol", float(np.clip(np.percentile(d, 90) + 2.0, 0.5, 100.0)))
