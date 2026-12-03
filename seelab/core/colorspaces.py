"""Color-space conversion, range masks and color-difference formulas for the color filter nodes.

Why this file exists: the HSV node only covers one of the ways people describe a color. Designers think in HEX / HSL / OKLCH, printers in CMYK,
measurement people in CIELAB. Each space gets a range filter that uses the units people know (degrees, percent, real Lab values),
and a "color difference" filter finds pixels close to a target color (picked with a HEX code or by boxing a sample).

Spaces (SPACES table; channel ranges are in natural units):
    rgb     R, G, B 0..255                       straight from the image (OpenCV stores BGR, converted here)
    hsl     H 0..359 degrees (wraps), S, L 0..100
    lab     CIELAB, D65: L 0..100, a and b -128..127   (OpenCV float conversion; OpenCV's 8-bit Lab offsets a and b by 128, which is confusing)
    oklch   OKLab in polar form: L 0..100 (x100), C 0..40 (x100, so 0.00..0.40), H 0..359 degrees (wraps)
    cmyk    C, M, Y, K 0..100                    naive device-independent formula, no ICC profile (see to_cmyk)
HSV (also called HSB) keeps its own node because it has the oldest users and its sliders show real histograms.

Color difference (delta_e): CIE76 (Euclidean distance in Lab), CIEDE2000 (the standard perceptual formula) and OKLab distance (x100).

References (see research/參考文獻.md): OKLab matrices from Bjorn Ottosson's reference code (bottosson.github.io/posts/oklab/);
CIEDE2000 from Sharma, Wu, Dalal 2005; checked against scikit-image in the tests when it is installed.
This file does not depend on Qt.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .stats import _shortest_arc


@dataclass(frozen=True)
class Channel:
    key: str            # Parameter key
    label: str          # Chinese label shown in the UI
    lo: int
    hi: int
    wrap: bool = False  # Circular channel (hue)


SPACES: dict[str, tuple[Channel, ...]] = {
    "rgb": (Channel("r", "紅 R", 0, 255), Channel("g", "綠 G", 0, 255), Channel("b", "藍 B", 0, 255)),
    "hsl": (Channel("h", "色相 H（度）", 0, 359, True), Channel("s", "飽和 S（%）", 0, 100), Channel("l", "亮度 L（%）", 0, 100)),
    "lab": (Channel("l", "明度 L*", 0, 100), Channel("a", "綠↔紅 a*", -128, 127), Channel("b", "藍↔黃 b*", -128, 127)),
    "oklch": (Channel("l", "明度 L（×100）", 0, 100), Channel("c", "色度 C（×100）", 0, 40), Channel("h", "色相 H（度）", 0, 359, True)),
    "cmyk": (Channel("c", "青 C（%）", 0, 100), Channel("m", "洋紅 M（%）", 0, 100),
             Channel("y", "黃 Y（%）", 0, 100), Channel("k", "黑 K（%）", 0, 100)),
}


def _f32(img: np.ndarray) -> np.ndarray:
    """uint8 BGR (or gray) -> float32 BGR in 0..1."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.astype(np.float32) / 255.0


_u = np.arange(256, dtype=np.float32) / 255.0
_SRGB_TO_LINEAR = np.where(_u <= 0.04045, _u / 12.92, ((_u + 0.055) / 1.055) ** 2.4).astype(np.float32)
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],       # linear sRGB (R, G, B) -> LMS cone responses
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
_M1_BGR = np.ascontiguousarray(_M1[:, ::-1])                       # same matrix for images stored as B, G, R
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],      # cube-rooted LMS -> OKLab (L, a, b)
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)


def to_oklab(img: np.ndarray) -> np.ndarray:
    """uint8 BGR -> float32 OKLab (L 0..1, a and b about -0.4..0.4). Matrices are Ottosson's; sRGB is linearized first."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    lin = _SRGB_TO_LINEAR[img]                                    # table lookup instead of a power function per pixel (about 4x faster at 1080p)
    lms = cv2.transform(lin, _M1_BGR)                             # the matrices are applied by OpenCV in C; columns are in BGR order
    lms = cv2.pow(lms, 1.0 / 3.0)                                 # the cone responses are never negative; 20x faster than np.cbrt, differs by about 2e-7
    return cv2.transform(lms, _M2)


def to_cmyk(img: np.ndarray) -> np.ndarray:
    """uint8 BGR -> float32 C, M, Y, K in 0..100.
    shortcut: the textbook formula K = 1 - max(R, G, B), C = (1 - R - K) / (1 - K) ...; real printing needs an ICC profile of the press and paper.
    Good enough to separate "mostly cyan" from "mostly black"; upgrade to a profile (for example with Pillow's ImageCms) only if absolute print values matter."""
    f = _f32(img)[..., ::-1]
    k = 1.0 - f.max(axis=-1)
    denom = np.maximum(1.0 - k, 1e-6)                             # pure black has k = 1: the numerator is 0 there, so C = M = Y = 0
    out = np.empty(f.shape[:2] + (4,), np.float32)
    out[..., :3] = (1.0 - f - k[..., None]) / denom[..., None] * 100.0
    out[..., 3] = k * 100.0
    return out


def convert(img: np.ndarray, space: str) -> np.ndarray:
    """uint8 BGR image -> float32 array HxWxN in the natural units of SPACES[space]."""
    if space == "rgb":
        return (_f32(img)[..., ::-1] * 255.0).astype(np.float32)
    if space == "hsl":
        h = cv2.cvtColor(_f32(img), cv2.COLOR_BGR2HLS)               # float input: H 0..360, L and S 0..1
        return np.stack([h[..., 0] % 360.0, h[..., 2] * 100.0, h[..., 1] * 100.0], axis=-1).astype(np.float32)
    if space == "lab":
        return cv2.cvtColor(_f32(img), cv2.COLOR_BGR2Lab)            # float input: L 0..100, a and b -127..127
    if space == "oklch":
        ok = to_oklab(img)
        c, h = cv2.cartToPolar(np.ascontiguousarray(ok[..., 1]), np.ascontiguousarray(ok[..., 2]), angleInDegrees=True)    # chroma, hue 0..360
        return np.stack([ok[..., 0] * 100.0, c * 100.0, h % 360.0], axis=-1).astype(np.float32)
    if space == "cmyk":
        return to_cmyk(img)
    raise ValueError(f"unknown color space: {space}")


def range_mask(ch: np.ndarray, ranges: list[list[int]], channels: tuple[Channel, ...]) -> np.ndarray:
    """0/255 mask of the pixels inside every channel range. A wrap channel with lo > hi accepts [lo, max] plus [0, hi] (red in hue).
    The channels are floats but the ranges are whole numbers, so each whole number covers one step: [k - 0.5, k + 0.5) for ordinary channels
    and [k, k + 1) for hue (359.4 degrees belongs to 359)."""
    ok = np.ones(ch.shape[:2], bool)
    for i, (c, (lo, hi)) in enumerate(zip(channels, ranges)):
        v = ch[..., i]
        if c.wrap:
            ok &= ((v >= lo) | (v < hi + 1)) if lo > hi else ((v >= lo) & (v < hi + 1))
        else:
            ok &= (v >= lo - 0.5) & (v < hi + 0.5)
    return ok.astype(np.uint8) * 255


def histograms(ch: np.ndarray, channels: tuple[Channel, ...]) -> dict[str, np.ndarray]:
    """Per-channel pixel counts with one bin per integer step, so the slider can draw them behind the handles."""
    out = {}
    for i, c in enumerate(channels):
        n = c.hi - c.lo + 1
        out[c.key] = np.histogram(ch[..., i], bins=n, range=(c.lo - 0.5, c.hi + 0.5) if not c.wrap else (c.lo, c.hi + 1))[0].astype(float)
    return out


def suggest_ranges(ch_roi: np.ndarray, channels: tuple[Channel, ...], coverage: float = 0.9, margin: float = 0.05) -> dict[str, list[int]]:
    """Ranges that cover `coverage` of the boxed pixels, widened by `margin` of each channel's span.
    Circular channels use the shortest arc (so red that straddles 0 degrees gives lo > hi), the others the central percentiles."""
    px = ch_roi.reshape(-1, ch_roi.shape[-1])
    out = {}
    for i, c in enumerate(channels):
        span = c.hi - c.lo
        pad = int(round(span * margin))
        if c.wrap:
            n = span + 1
            hist = np.bincount(np.clip(px[:, i].astype(int), 0, span), minlength=n)[:n].astype(float)
            lo, hi = _shortest_arc(hist, coverage)
            if (hi - lo) % n + 1 + 2 * pad >= n:
                out[c.key] = [c.lo, c.hi]
            else:
                out[c.key] = [(lo - pad) % n + c.lo, (hi + pad) % n + c.lo]
        else:
            tail = (1 - coverage) / 2 * 100
            lo, hi = np.percentile(px[:, i], [tail, 100 - tail])
            out[c.key] = [int(max(c.lo, np.floor(lo) - pad)), int(min(c.hi, np.ceil(hi) + pad))]
    return out


# ---------- Hex and color difference ----------
def parse_hex(text: str) -> tuple[int, int, int]:
    """'#RRGGBB' or 'RRGGBB' (also the short '#RGB') -> (R, G, B). Raises ValueError with a readable message."""
    s = text.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in s):
        raise ValueError(f"HEX {text!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def to_hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(round(float(v))) for v in rgb))


def _ciede2000(l1, a1, b1, l2, a2, b2):
    """CIEDE2000 on broadcastable float arrays (kL = kC = kH = 1). Follows the implementation notes of Sharma et al. 2005."""
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar7 = ((c1 + c2) / 2.0) ** 7
    g = 0.5 * (1 - np.sqrt(cbar7 / (cbar7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dl, dc = l2 - l1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0.0, dh)
    dH = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh) / 2)
    lbar, cbarp = (l1 + l2) / 2.0, (c1p + c2p) / 2.0
    hsum = h1p + h2p
    hbar = np.where(np.abs(h1p - h2p) <= 180, hsum / 2, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2))
    hbar = np.where(c1p * c2p == 0, hsum, hbar)
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    dtheta = 30 * np.exp(-(((hbar - 275) / 25) ** 2))
    rc = 2 * np.sqrt(cbarp ** 7 / (cbarp ** 7 + 25.0 ** 7))
    sl = 1 + 0.015 * (lbar - 50) ** 2 / np.sqrt(20 + (lbar - 50) ** 2)
    sc, sh = 1 + 0.045 * cbarp, 1 + 0.015 * cbarp * t
    rt = -np.sin(np.radians(2 * dtheta)) * rc
    return np.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dH / sh) ** 2 + rt * (dc / sc) * (dH / sh))


METHODS = ("CIEDE2000", "CIE76", "OKLab")


def target_lab(rgb: tuple[int, int, int], method: str) -> np.ndarray:
    """The target color expressed in the space the chosen method measures in (Lab, or OKLab x100)."""
    px = np.array([[[rgb[2], rgb[1], rgb[0]]]], np.uint8)            # one BGR pixel
    return (to_oklab(px) * 100.0 if method == "OKLab" else cv2.cvtColor(_f32(px), cv2.COLOR_BGR2Lab))[0, 0]


def delta_e(img: np.ndarray, rgb: tuple[int, int, int], method: str = "CIEDE2000") -> np.ndarray:
    """Per-pixel color difference between a uint8 BGR image and one target color (R, G, B). Returns float32 HxW.
    Rules of thumb: CIE76 / CIEDE2000 about 2.3 is a just-noticeable difference, 5 is clearly different; OKLab x100 is on a similar scale."""
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    t = target_lab(rgb, method)
    if method == "OKLab":
        d = to_oklab(img) * 100.0 - t
        return np.sqrt((d ** 2).sum(axis=-1)).astype(np.float32)
    lab = cv2.cvtColor(_f32(img), cv2.COLOR_BGR2Lab)
    if method == "CIE76":
        return np.sqrt(((lab - t) ** 2).sum(axis=-1)).astype(np.float32)
    return _ciede2000(lab[..., 0], lab[..., 1], lab[..., 2], t[0], t[1], t[2]).astype(np.float32)
