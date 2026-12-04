"""Sampling by painting: build an irregular "target mask" on an image, with no Qt dependency.

The preview's sampling toolbar (ui/sample_bar.py, ui/preview.py) calls these functions; the nodes that support sampling then receive the mask
as well as its bounding box (Node.apply_sample(frame, rect, mask)), so a color range or a template comes from the pixels that really are the
target and not from a box that also holds background.

    brush / eraser   paint_line      a thick line between two points (a round brush)
    lasso / polygon  fill_polygon    the inside of a closed outline
    magic wand       magic_wand      the connected area of similar color around a clicked pixel
    auto segment     grab_cut        GrabCut (Rother, Kolmogorov, Blake, SIGGRAPH 2004; cv2.grabCut): a box (and optionally painted hints) -> the object in it
    helpers          bbox, masked_pixels, crop_masked

A mask is a uint8 array of the image's height and width: 255 = target, 0 = not. Functions that add to a mask return a new array and never change the one they
were given, which is what makes the undo stack of the editor trivial.
shortcut: GrabCut runs on the CPU and takes about 0.3 s per megapixel with 3 iterations; for very large images it is run on a reduced copy (MAX_SIDE).
"""
import cv2
import numpy as np

MAX_SIDE = 800            # GrabCut works on a copy whose longest side is at most this many pixels, then the result is scaled back


def blank(shape) -> np.ndarray:
    return np.zeros(shape[:2], np.uint8)


def paint_line(mask: np.ndarray, p0, p1, radius: int, value: int = 255) -> np.ndarray:
    """A round brush stroke from p0 to p1 (x, y); value 0 erases."""
    out = mask.copy()
    cv2.line(out, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), int(value), max(1, int(radius) * 2 - 1), cv2.LINE_8)
    if radius > 1:                                              # cv2.line has square ends for thick lines; round them
        for p in (p0, p1):
            cv2.circle(out, (int(p[0]), int(p[1])), int(radius), int(value), -1)
    return out


def fill_polygon(mask: np.ndarray, points, value: int = 255) -> np.ndarray:
    """Fill the inside of the outline `points` ((x, y) pairs); fewer than three points change nothing."""
    out = mask.copy()
    if len(points) >= 3:
        cv2.fillPoly(out, [np.array(points, np.int32).reshape(-1, 1, 2)], int(value))
    return out


def magic_wand(img: np.ndarray, seed, tolerance: int = 20) -> np.ndarray:
    """The connected area around `seed` (x, y) whose color stays within `tolerance` (per channel) of the clicked pixel's color. Returns a full mask."""
    h, w = img.shape[:2]
    x, y = int(np.clip(seed[0], 0, w - 1)), int(np.clip(seed[1], 0, h - 1))
    src = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    flood = np.zeros((h + 2, w + 2), np.uint8)
    t = int(tolerance)
    cv2.floodFill(src.copy(), flood, (x, y), (0, 0, 0), (t, t, t), (t, t, t), 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))
    return flood[1:-1, 1:-1].copy()


def grab_cut(img: np.ndarray, rect, hint: np.ndarray | None = None, iterations: int = 3) -> np.ndarray:
    """Segment the object inside rect=(x0, y0, x1, y1) (inclusive). `hint` is an optional mask of pixels already known to be object (the user's strokes);
    they are kept as sure foreground. Returns a full mask (255 = object); the box is the only place the object can be (pixels outside it are background)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in rect)
    x0, x1, y0, y1 = max(0, min(x0, x1)), min(w - 1, max(x0, x1)), max(0, min(y0, y1)), min(h - 1, max(y0, y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return blank(img.shape)
    src = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = min(1.0, MAX_SIDE / max(h, w))
    small = cv2.resize(src, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else src
    sh, sw = small.shape[:2]
    gc = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    sx0, sy0, sx1, sy1 = int(x0 * s), int(y0 * s), max(int(x0 * s) + 4, int(x1 * s)), max(int(y0 * s) + 4, int(y1 * s))
    gc[sy0:sy1 + 1, sx0:sx1 + 1] = cv2.GC_PR_FGD
    if hint is not None and hint.any():
        hs = cv2.resize(hint, (sw, sh), interpolation=cv2.INTER_NEAREST) if s < 1.0 else hint
        gc[(hs > 0) & (gc != cv2.GC_BGD)] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc, None, bgd, fgd, int(iterations), cv2.GC_INIT_WITH_MASK)
    except cv2.error:                                             # for example a box that is all one color: no model can be fitted
        return blank(img.shape)
    fg = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if s < 1.0:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
    return fg


def bbox(mask: np.ndarray):
    """(x0, y0, x1, y1) inclusive of the painted area, or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def masked_pixels(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The pixels of frame inside the mask as an (n, channels) array (n, 1 for a gray image)."""
    sel = mask > 0
    return frame[sel] if frame.ndim == 3 else frame[sel].reshape(-1, 1)


def crop_masked(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The bounding-box crop of the target; the pixels inside the box but outside the mask are set to the target's mean color, so they do not pull a
    template match towards the old background."""
    x0, y0, x1, y1 = bbox(mask) or (0, 0, frame.shape[1] - 1, frame.shape[0] - 1)
    roi = frame[y0:y1 + 1, x0:x1 + 1].copy()
    inside = mask[y0:y1 + 1, x0:x1 + 1] > 0
    if inside.any() and not inside.all():
        mean = roi[inside].mean(axis=0)
        roi[~inside] = np.round(mean).astype(roi.dtype)
    return roi


def clean(mask: np.ndarray, min_area: int = 12) -> np.ndarray:
    """Remove specks smaller than min_area pixels (stray brush dots, wand leftovers)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def region(frame: np.ndarray, rect, mask: np.ndarray | None = None) -> np.ndarray:
    """What a node should measure for a sample: the pixels inside the painted mask as an (n, 1, channels) array (ready for cv2.cvtColor), or the box
    rect=(x0, y0, x1, y1) of the frame when there is no mask. Shared by the color nodes."""
    if mask is not None and mask.any():
        px = masked_pixels(frame, mask)
        return px.reshape(-1, 1, px.shape[1]) if frame.ndim == 3 else px.reshape(-1, 1)
    x0, y0, x1, y1 = rect
    return frame[y0:y1 + 1, x0:x1 + 1]
