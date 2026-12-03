"""HSV statistics: histograms and the suggested range from "box to sample".

Functions:
    hsv_histograms    draws real histograms behind the HSV node sliders (the old version used fake data).
    hsv_mask          builds a mask from the [H, S, V] ranges; a hue lower bound > upper bound means wrap-around (red).
    suggest_hsv_range after the user boxes the target in the preview, computes an HSV range that covers it, instead of dragging sliders back and forth.

OpenCV HSV ranges: H 0..179, S 0..255, V 0..255.
"""
import cv2
import numpy as np


def hsv_histograms(hsv: np.ndarray) -> dict[str, np.ndarray]:
    """Return pixel counts as {"h": 180 bins, "s": 256 bins, "v": 256 bins}."""
    return {
        "h": cv2.calcHist([hsv], [0], None, [180], [0, 180]).ravel(),
        "s": cv2.calcHist([hsv], [1], None, [256], [0, 256]).ravel(),
        "v": cv2.calcHist([hsv], [2], None, [256], [0, 256]).ravel(),
    }


def hsv_mask(hsv: np.ndarray, h: list[int], s: list[int], v: list[int]) -> np.ndarray:
    """Build a 0/255 mask. When the hue lower bound > upper bound, take the union of [lower, 179] and [0, upper]."""
    lo, hi = h
    if lo <= hi:
        return cv2.inRange(hsv, (lo, s[0], v[0]), (hi, s[1], v[1]))
    a = cv2.inRange(hsv, (lo, s[0], v[0]), (179, s[1], v[1]))
    b = cv2.inRange(hsv, (0, s[0], v[0]), (hi, s[1], v[1]))
    return cv2.bitwise_or(a, b)


def _shortest_arc(hist: np.ndarray, coverage: float) -> tuple[int, int]:
    """Hue is circular (179 wraps to 0); find the shortest arc that covers the given fraction of pixels and return (start, end); end may be smaller than start.

    How: unroll the histogram into two turns and use the cumulative sum to find the shortest covering length for every start, O(180 log 360).
    """
    n = len(hist)
    total = hist.sum()
    if total == 0:
        return 0, n - 1
    target = total * coverage
    cum = np.concatenate([[0], np.cumsum(np.concatenate([hist, hist]))])
    best = (n + 1, 0)
    for i in range(n):
        j = int(np.searchsorted(cum, cum[i] + target - 1e-9))  # First j such that cum[j] - cum[i] >= target
        best = min(best, (j - i, i))
    length, start = best
    return start, (start + length - 1) % n


def suggest_hsv_range(hsv_roi: np.ndarray, coverage: float = 0.9,
                      margin: tuple[int, int, int] = (4, 25, 25)) -> dict[str, list[int]]:
    """Suggested ranges computed from the HSV pixels of the boxed region.

    Input: hsv_roi (the boxed region as an HSV image), coverage (fraction of pixels to cover), margin (how much to widen H / S / V).
    Output: {"h": [lower, upper], "s": [...], "v": [...]}; h lower > upper means wrap-around.
    shortcut: hue is meaningless for pixels with very low saturation and they are not excluded here; boxing a white or gray background widens the H range,
    so shrink the box when that happens. Weight by saturation if it becomes necessary.
    """
    px = hsv_roi.reshape(-1, 3)
    h_hist = np.bincount(px[:, 0], minlength=180)[:180].astype(float)
    lo_h, hi_h = _shortest_arc(h_hist, coverage)
    arc = (hi_h - lo_h) % 180 + 1
    if arc + 2 * margin[0] >= 180:
        h = [0, 179]
    else:
        h = [(lo_h - margin[0]) % 180, (hi_h + margin[0]) % 180]
    tail = (1 - coverage) / 2 * 100
    out = {"h": h}
    for idx, key, m in ((1, "s", margin[1]), (2, "v", margin[2])):
        lo, hi = np.percentile(px[:, idx], [tail, 100 - tail])
        out[key] = [int(max(0, lo - m)), int(min(255, hi + m))]
    return out
