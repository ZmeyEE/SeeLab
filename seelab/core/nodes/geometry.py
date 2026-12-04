"""Geometry nodes: resize, rotate / flip, crop, perspective correction.

ResizeNode       scale (by factor or to a given size). Shrinking before recognition can speed things up a lot
RotateFlipNode   rotate and flip (for a camera mounted upside down or on its side)
CropNode         crop a fixed region (ROI); can be set by boxing in the preview
CropBoxNode      crop by "boxes" (cut out the detected objects and feed them to the next recognizer)
PerspectiveNode  four-point perspective correction (straighten a flat object shot at an angle, such as a document, chessboard or sign)
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from ..i18n import T

_INTERP = {"linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST, "area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC}


@register
class ResizeNode(Node):
    TYPE = "resize"
    TITLE = "縮放"
    CATEGORY = "幾何"
    KEYWORDS = ("resize", "scale", "縮小", "放大", "加速", "解析度")
    DESC = "依倍率或指定寬高縮放；縮小再辨識能大幅加速"
    PARAMS = (
        Param("mode", "模式", "choice", "scale", choices=("scale", "size")),
        Param("scale", "倍率", "float", 0.5, 0.05, 4.0, 0.05),
        Param("width", "寬（size 模式）", "int", 640, 8, 8000),
        Param("height", "高（size 模式）", "int", 480, 8, 8000),
        Param("interp", "插值", "choice", "area", choices=tuple(_INTERP)),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        if p["mode"] == "scale":
            return cv2.resize(img, None, fx=p["scale"], fy=p["scale"], interpolation=_INTERP[p["interp"]])
        return cv2.resize(img, (p["width"], p["height"]), interpolation=_INTERP[p["interp"]])


@register
class RotateFlipNode(Node):
    TYPE = "rotate"
    TITLE = "旋轉／翻轉"
    CATEGORY = "幾何"
    KEYWORDS = ("rotate", "flip", "warpAffine", "鏡像", "轉向")
    DESC = "任意角度旋轉，並可水平或垂直翻轉"
    PARAMS = (
        Param("angle", "角度（逆時針）", "float", 0.0, -180.0, 180.0, 1.0),
        Param("flip", "翻轉", "choice", "none", choices=("none", "horizontal", "vertical", "both")),
        Param("expand", "旋轉後擴大畫布（不裁掉角落）", "bool", False),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        if p["flip"] != "none":
            img = cv2.flip(img, {"horizontal": 1, "vertical": 0, "both": -1}[p["flip"]])
        if p["angle"] % 360 == 0:
            return img
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), p["angle"], 1.0)
        if not p["expand"]:
            return cv2.warpAffine(img, m, (w, h))
        c, s = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(h * s + w * c), int(h * c + w * s)
        m[0, 2] += nw / 2 - w / 2
        m[1, 2] += nh / 2 - h / 2
        return cv2.warpAffine(img, m, (nw, nh))


@register
class CropNode(Node):
    TYPE = "crop"
    TITLE = "裁切區域 ROI"
    CATEGORY = "幾何"
    KEYWORDS = ("crop", "roi", "region", "裁切", "區域", "取樣")
    DESC = "只保留指定矩形區域；可在預覽圖框選來設定"
    SAMPLE = True
    SAMPLE_HINT = "在預覽圖框選要保留的區域"
    PARAMS = (
        Param("x", "左 x", "int", 0, 0, 20000),
        Param("y", "上 y", "int", 0, 0, 20000),
        Param("w", "寬（0 = 到右邊）", "int", 0, 0, 20000),
        Param("h", "高（0 = 到下邊）", "int", 0, 0, 20000),
    )

    def process(self, inputs):
        img, p = inputs[0], self.params
        H, W = img.shape[:2]
        x, y = min(p["x"], W - 1), min(p["y"], H - 1)
        w = p["w"] or W - x
        h = p["h"] or H - y
        return img[y:y + h, x:x + w]

    def apply_sample(self, frame, rect, mask=None):
        x0, y0, x1, y1 = rect
        for k, v in (("x", x0), ("y", y0), ("w", x1 - x0 + 1), ("h", y1 - y0 + 1)):
            self.set_param(k, v)


@register
class CropBoxNode(Node):
    TYPE = "cropbox"
    TITLE = "依框裁切"
    CATEGORY = "幾何"
    KEYWORDS = ("crop", "detection", "兩階段", "切出物體", "二次辨識")
    DESC = "把偵測到的框裁出來成為新影像，可接到下一個辨識（先找臉、再辨識臉）"
    INPUTS = (("影像", "image"), ("框", "boxes"))
    REQUIRED = 2
    PARAMS = (
        Param("pick", "選哪個框", "choice", "largest", choices=("largest", "best_score", "first")),
        Param("pad", "外擴像素", "int", 0, 0, 200),
    )

    def process(self, inputs):
        img, boxes = inputs
        if not boxes:
            raise ValueError(T("沒有框可以裁切"))
        key = {"largest": lambda b: b[2] * b[3], "best_score": lambda b: b[4] if len(b) > 4 else 0,
               "first": lambda b: 0}[self.params["pick"]]
        b = max(boxes, key=key) if self.params["pick"] != "first" else boxes[0]
        H, W = img.shape[:2]
        pad = self.params["pad"]
        x0, y0 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
        x1, y1 = min(W, int(b[0] + b[2]) + pad), min(H, int(b[1] + b[3]) + pad)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(T("框在畫面之外"))
        return img[y0:y1, x0:x1]


@register
class PerspectiveNode(Node):
    TYPE = "perspective"
    TITLE = "透視校正"
    CATEGORY = "幾何"
    KEYWORDS = ("warpPerspective", "getPerspectiveTransform", "鳥瞰", "文件掃描", "拉正", "校正")
    DESC = "指定畫面上的四個角（左上、右上、右下、左下），拉正成矩形"
    PARAMS = (
        Param("x1", "左上 x", "int", 100, 0, 20000), Param("y1", "左上 y", "int", 100, 0, 20000),
        Param("x2", "右上 x", "int", 500, 0, 20000), Param("y2", "右上 y", "int", 100, 0, 20000),
        Param("x3", "右下 x", "int", 500, 0, 20000), Param("y3", "右下 y", "int", 400, 0, 20000),
        Param("x4", "左下 x", "int", 100, 0, 20000), Param("y4", "左下 y", "int", 400, 0, 20000),
        Param("out_w", "輸出寬", "int", 400, 8, 8000),
        Param("out_h", "輸出高", "int", 300, 8, 8000),
    )

    def process(self, inputs):
        p = self.params
        src = np.float32([[p[f"x{i}"], p[f"y{i}"]] for i in range(1, 5)])
        dst = np.float32([[0, 0], [p["out_w"], 0], [p["out_w"], p["out_h"]], [0, p["out_h"]]])
        m = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(inputs[0], m, (p["out_w"], p["out_h"]))
