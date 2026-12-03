"""Small helpers shared by nodes: color conversion, drawing, data type conversion.

Only things used by two or more nodes belong here, so each node file does not carry its own copy.
"""
import base64

import cv2
import numpy as np

# Color per label (BGR); the same label always gets the same color so it is easy to compare by eye
_PALETTE = [(0, 200, 0), (0, 140, 255), (255, 120, 0), (200, 0, 200), (0, 200, 200),
            (60, 60, 255), (255, 200, 0), (140, 255, 0), (180, 105, 255), (0, 255, 160)]


def label_color(label) -> tuple[int, int, int]:
    return _PALETTE[hash(str(label)) % len(_PALETTE)] if label not in ("", None) else _PALETTE[0]


def gray(img: np.ndarray) -> np.ndarray:
    """Any image -> single channel."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def bgr(img: np.ndarray) -> np.ndarray:
    """Any image -> three-channel BGR (a single channel is replicated)."""
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def to_u8(a: np.ndarray) -> np.ndarray:
    """Any numeric array -> uint8 in 0..255 (linear stretch), used to display gradients, spectra, optical flow and so on."""
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def draw_boxes(img: np.ndarray, boxes, thickness: int = 2, show_label: bool = True) -> np.ndarray:
    """Draw boxes and labels on a copy of the image and return the new image. boxes is a sequence of (x, y, w, h, score, label)."""
    out = bgr(img).copy()
    for b in boxes or []:
        x, y, w, h = (int(v) for v in b[:4])
        score, label = (b[4] if len(b) > 4 else 0.0), (b[5] if len(b) > 5 else "")
        color = label_color(label)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        if show_label and (label or score):
            txt = f"{label} {score:.2f}" if score else str(label)
            cv2.putText(out, txt, (x, max(14, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def encode_blob(img: np.ndarray) -> str:
    """Image -> base64 PNG string, stored in the project file (for example a template cut out by drawing a box)."""
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_blob(s: str) -> np.ndarray | None:
    """base64 PNG string -> image; an empty string returns None."""
    if not s:
        return None
    return cv2.imdecode(np.frombuffer(base64.b64decode(s), np.uint8), cv2.IMREAD_UNCHANGED)


def nms_boxes(boxes, iou: float = 0.5):
    """Non-maximum suppression of boxes: higher scores win, and boxes overlapping a kept box by more than iou are dropped. Returns the kept boxes (same type as the input boxes)."""
    if not boxes:
        return []
    rects = [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes]
    scores = [float(b[4]) if len(b) > 4 else 1.0 for b in boxes]
    keep = cv2.dnn.NMSBoxes(rects, scores, 0.0, iou)
    return [boxes[i] for i in np.array(keep).reshape(-1)]


_FONT_CANDIDATES = [r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\kaiu.ttf", r"C:\Windows\Fonts\arial.ttf"]
_FONT_CACHE: dict[int, object] = {}


def put_text_unicode(img: np.ndarray, text: str, xy: tuple[int, int], color=(0, 255, 255), size: int = 20) -> np.ndarray:
    """Write text on an image, Chinese included (cv2.putText only knows ASCII and shows question marks for Chinese). Returns a new image.

    How: draw the text with PIL and convert back to BGR; the font is searched in the order Microsoft JhengHei, DFKai-SB, Arial, and when none exists the PIL default font is used (Latin letters and digits only).
    """
    from PIL import Image, ImageDraw, ImageFont
    font = _FONT_CACHE.get(size)
    if font is None:
        for f in _FONT_CANDIDATES:
            try:
                font = ImageFont.truetype(f, size)
                break
            except OSError:
                continue
        else:
            font = ImageFont.load_default()
        _FONT_CACHE[size] = font
    pil = Image.fromarray(cv2.cvtColor(bgr(img), cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(xy, text, font=font, fill=(color[2], color[1], color[0]), stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def shrink(img: np.ndarray, max_side: int):
    """Scale an image down so its longest side is at most max_side (0 = never). Returns (small image, original (height, width) or None when unchanged).
    Slow algorithms run on the small copy and the result is brought back with grow(); results are therefore slightly less precise than at full size."""
    h, w = img.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return img, None
    k = max_side / max(h, w)
    return cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA), (h, w)


def grow(img: np.ndarray, size, nearest: bool = False) -> np.ndarray:
    """Undo shrink(): scale back to the original (height, width); nearest=True for label maps so no new label values appear."""
    if size is None:
        return img
    return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
