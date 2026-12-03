"""Text and barcode recognition nodes (need extra packages; when a package is missing only that node reports an error).

    OCRNode      RapidOCR text recognition (PaddleOCR models converted to onnx, run on onnxruntime, no torch or paddle needed; Chinese and English)
    ZxingNode    zxing-cpp multi-format barcodes: QR, DataMatrix, Aztec, PDF417, EAN, UPC, Code128, Code39, etc.
            Supports more formats than OpenCV's QR and barcode nodes and can read several at once.
The box label is the recognized text and can feed the box filter, text overlay and other nodes.
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, draw_boxes, gray, put_text_unicode

_OCR = None


@register
class OCRNode(Node):
    TYPE = "ocr"
    REQUIRES = ('rapidocr_onnxruntime',)
    TITLE = "OCR 文字辨識（RapidOCR）"
    CATEGORY = "偵測"
    KEYWORDS = ("rapidocr", "paddleocr", "ocr", "text", "文字", "文字辨識", "車牌", "招牌", "中文")
    DESC = "找出畫面中的文字並辨識（中英文）；框的標籤是文字內容，另輸出全部文字"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"), ("文字", "value"))
    PARAMS = (Param("min_score", "最低信心", "float", 0.5, 0.0, 1.0, 0.05),)

    def process(self, inputs):
        global _OCR
        from rapidocr_onnxruntime import RapidOCR            # Imported lazily: creating the engine for the first time loads a model, about a second or two
        if _OCR is None:
            _OCR = RapidOCR()
        img = bgr(inputs[0])
        result, _ = _OCR(img)
        boxes, out = [], img.copy()
        for poly, text, score in (result or []):
            score = float(score)
            if score < self.params["min_score"]:
                continue
            pts = np.array(poly, np.float32)
            x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
            boxes.append((x, y, w, h, score, text))
            cv2.polylines(out, [pts.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 2, cv2.LINE_AA)
            out = put_text_unicode(out, text, (x, max(0, y - 24)), (0, 255, 255), 20)
        joined = " ".join(b[5] for b in boxes)
        self.info = {"count": len(boxes), "text": joined or "沒有文字"}
        return out, boxes, joined


_ZX = {"all": "All", "matrix（QR 等二維）": "AllMatrix", "linear（一維條碼）": "AllLinear"}


@register
class ZxingNode(Node):
    TYPE = "zxing"
    REQUIRES = ('zxingcpp',)
    TITLE = "條碼／二維碼（zxing-cpp）"
    CATEGORY = "偵測"
    KEYWORDS = ("zxing", "barcode", "qrcode", "datamatrix", "aztec", "pdf417", "ean", "code128", "條碼", "二維碼", "掃碼")
    DESC = "一次讀出多個、多種格式的條碼與二維碼（QR、DataMatrix、Aztec、PDF417、EAN、UPC、Code128…）"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("formats", "格式範圍", "choice", "all", choices=tuple(_ZX)),
        Param("rotate", "嘗試旋轉", "bool", True),
    )

    def process(self, inputs):
        import zxingcpp
        img = bgr(inputs[0])
        fmt = getattr(zxingcpp.BarcodeFormat, _ZX[self.params["formats"]])
        found = zxingcpp.read_barcodes(gray(img), formats=fmt, try_rotate=self.params["rotate"])
        boxes = []
        out = img.copy()
        for b in found:
            p = b.position
            pts = np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                            [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]], np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            boxes.append((x, y, w, h, 1.0, f"{b.text} ({b.format.name})"))
            cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, (0, 255, 0), 2, cv2.LINE_AA)
        out = draw_boxes(out, boxes, 1)
        self.info = {"count": len(boxes), "text": " | ".join(b[5] for b in boxes) or "沒有條碼"}
        return out, boxes
