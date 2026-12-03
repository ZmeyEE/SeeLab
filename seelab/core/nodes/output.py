"""Drawing and output nodes: draw data back onto the image, filter, count, save.

The outputs of detection nodes (boxes, points, contours, lines) can be connected here to build the presentation you want:
    DrawBoxesNode / DrawPointsNode / DrawContoursNode / DrawLinesNode  draw the data on the image
    FilterBoxesNode  filter boxes by label, score and area, with optional NMS
    CountNode        count (number of boxes, points, contours or lines)
    TextOverlayNode  write text on the image, optionally with a value (for example "cups: {v}")
    RecorderNode     save images or record video (off by default; tick to write files)
"""
import os

import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, draw_boxes, nms_boxes
from ..i18n import T


@register
class DrawBoxesNode(Node):
    TYPE = "drawboxes"
    TITLE = "畫框"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("rectangle", "boxes", "overlay", "標註", "畫框")
    DESC = "把框與標籤畫在影像上（可在多個偵測結果合併後統一呈現）"
    INPUTS = (("影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("thickness", "線寬", "int", 2, 1, 10),
        Param("labels", "顯示標籤", "bool", True),
    )

    def process(self, inputs):
        return draw_boxes(inputs[0], inputs[1], self.params["thickness"], self.params["labels"])


@register
class DrawPointsNode(Node):
    TYPE = "drawpoints"
    TITLE = "畫點"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("circle", "keypoints", "點", "關鍵點", "骨架")
    DESC = "把點畫在影像上（特徵點、姿態關鍵點、追蹤點）"
    INPUTS = (("影像", "image"), ("點", "points"))
    PARAMS = (Param("radius", "半徑", "int", 4, 1, 30), Param("number", "標編號", "bool", False))

    def process(self, inputs):
        out = bgr(inputs[0]).copy()
        for i, (x, y) in enumerate(np.asarray(inputs[1]).reshape(-1, 2)):
            cv2.circle(out, (int(x), int(y)), self.params["radius"], (0, 0, 255), -1, cv2.LINE_AA)
            if self.params["number"]:
                cv2.putText(out, str(i), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        return out


@register
class DrawContoursNode(Node):
    TYPE = "drawcontours"
    TITLE = "畫輪廓"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("drawContours", "contour", "輪廓", "描邊", "填色")
    DESC = "把輪廓描邊或填色畫在影像上"
    INPUTS = (("影像", "image"), ("輪廓", "contours"))
    PARAMS = (Param("thickness", "線寬（0 = 填滿）", "int", 2, 0, 20),)

    def process(self, inputs):
        t = self.params["thickness"]
        return cv2.drawContours(bgr(inputs[0]).copy(), inputs[1], -1, (0, 255, 255), -1 if t == 0 else t)


@register
class DrawLinesNode(Node):
    TYPE = "drawlines"
    TITLE = "畫線"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("line", "線段", "直線")
    DESC = "把線段畫在影像上"
    INPUTS = (("影像", "image"), ("線", "lines"))
    PARAMS = (Param("thickness", "線寬", "int", 2, 1, 10),)

    def process(self, inputs):
        out = bgr(inputs[0]).copy()
        for x1, y1, x2, y2 in inputs[1]:
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), self.params["thickness"], cv2.LINE_AA)
        return out


@register
class FilterBoxesNode(Node):
    TYPE = "filterboxes"
    TITLE = "框過濾／NMS"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("NMS", "filter", "score", "label", "過濾", "分數", "標籤", "去重疊")
    DESC = "依標籤文字、最低分數、面積範圍過濾框，並可合併重疊的框"
    INPUTS = (("框", "boxes"),)
    OUTPUTS = (("框", "boxes"),)
    PARAMS = (
        Param("label", "標籤包含（空白 = 不限；逗號分隔多個）", "text", ""),
        Param("min_score", "最低分數", "float", 0.0, 0.0, 1e9, 0.05),
        Param("min_area", "最小面積", "int", 0, 0, 100000000, 100),
        Param("max_area", "最大面積（0 = 不限）", "int", 0, 0, 100000000, 100),
        Param("nms", "NMS IoU（1 = 不做）", "float", 1.0, 0.05, 1.0, 0.05),
    )

    def process(self, inputs):
        p = self.params
        keys = [k.strip().lower() for k in p["label"].split(",") if k.strip()]
        out = []
        for b in inputs[0]:
            area = b[2] * b[3]
            score = b[4] if len(b) > 4 else 0.0
            label = str(b[5]).lower() if len(b) > 5 else ""
            if keys and not any(k in label for k in keys):
                continue
            if score < p["min_score"] or area < p["min_area"] or (p["max_area"] and area > p["max_area"]):
                continue
            out.append(b)
        if p["nms"] < 1.0:
            out = nms_boxes(out, p["nms"])
        self.info = {"count": len(out), "text": f"{len(inputs[0])} → {len(out)}"}
        return out


@register
class CountNode(Node):
    TYPE = "count"
    TITLE = "計數"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("count", "len", "數量", "幾個", "統計")
    DESC = "數框、點、輪廓或線有幾個，輸出數值（可接到「文字疊加」顯示）"
    INPUTS = (("資料", "any"),)
    OUTPUTS = (("數量", "value"),)

    def process(self, inputs):
        d = inputs[0]
        n = 1 if isinstance(d, np.ndarray) and d.ndim >= 2 and d.shape[-1] != 2 else len(d)
        self.info = {"count": n, "text": T("數量 {0}", n)}
        return n


@register
class TextOverlayNode(Node):
    TYPE = "text"
    TITLE = "文字疊加"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("putText", "label", "文字", "顯示", "數字")
    DESC = "在影像上寫字；文字裡的 {v} 會換成接進來的數值"
    INPUTS = (("影像", "image"), ("數值（選接）", "value"))
    REQUIRED = 1
    PARAMS = (
        Param("text", "文字（{v} = 數值）", "text", "count: {v}"),
        Param("x", "位置 x", "int", 10, 0, 10000),
        Param("y", "位置 y", "int", 30, 0, 10000),
        Param("scale", "字大小", "float", 0.9, 0.3, 5.0, 0.1),
    )

    def process(self, inputs):
        img, v = inputs
        p = self.params
        txt = p["text"].replace("{v}", "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)))
        out = bgr(img).copy()
        cv2.putText(out, txt, (p["x"], p["y"]), cv2.FONT_HERSHEY_SIMPLEX, p["scale"], (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, txt, (p["x"], p["y"]), cv2.FONT_HERSHEY_SIMPLEX, p["scale"], (0, 255, 255), 2, cv2.LINE_AA)
        return out


@register
class RecorderNode(Node):
    TYPE = "recorder"
    TITLE = "存圖／錄影"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("imwrite", "VideoWriter", "record", "save", "存檔", "錄影", "截圖", "資料集")
    DESC = "把經過這裡的畫面存成圖片或影片（預設關閉，勾選「啟用」才寫檔）；影像原樣通過"
    PARAMS = (
        Param("enabled", "啟用", "bool", False),
        Param("mode", "模式", "choice", "snapshot", choices=("snapshot", "video")),
        Param("path", "輸出資料夾", "folder", ""),
        Param("every", "每幾張影格存一次（圖片模式）", "int", 30, 1, 10000),
        Param("fps", "影片 FPS", "int", 20, 1, 120),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._n, self._saved, self._writer = 0, 0, None

    def process(self, inputs):
        img, p = inputs[0], self.params
        if p["enabled"]:
            if not p["path"]:
                raise ValueError(T("請先填輸出資料夾"))
            os.makedirs(p["path"], exist_ok=True)
            if p["mode"] == "snapshot":
                if self._n % p["every"] == 0:
                    ok, buf = cv2.imencode(".png", img)         # imencode + tofile: imwrite fails when a Windows path contains Chinese characters
                    buf.tofile(os.path.join(p["path"], f"frame_{self._n:06d}.png"))
                    self._saved += 1
            else:
                if self._writer is None:
                    h, w = img.shape[:2]
                    name = os.path.join(p["path"], f"record_{self.id}.mp4")
                    self._writer = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*"mp4v"), p["fps"], (w, h))
                self._writer.write(bgr(img))
                self._saved += 1
        self._n += 1
        self.info = {"text": f"已存 {self._saved} 筆" if p["enabled"] else "未啟用（不會寫檔）"}
        return img

    def close(self):
        if self._writer is not None:
            self._writer.release()
        self._n, self._saved, self._writer = 0, 0, None
