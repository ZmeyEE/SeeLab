"""Built-in detection nodes (OpenCV; no model download needed except YuNet).

    HaarNode     Haar cascades: faces, eyes, whole body, license plates, etc. (classic method, less accurate than deep learning but nothing to download and fast)
    HOGNode      HOG + SVM pedestrian detection
    QRNode       QR codes (single, multiple, WeChat engine)
    BarcodeNode  1D barcodes (EAN, UPC, etc.)
    ArucoNode    ArUco / AprilTag markers (common for robot localization and AR)
    YuNetNode    YuNet face detection (deep learning; you provide the onnx model)
The output is always "annotated image + boxes"; the box label is the recognized content (QR text, marker id, ...), which can feed filter, crop and count nodes downstream.
"""
import os

import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from ..paths import default_model
from .util import bgr, draw_boxes, gray, nms_boxes
from ..i18n import T

_HAAR_DIR = cv2.data.haarcascades
_HAAR = sorted(f[len("haarcascade_"):-4] for f in os.listdir(_HAAR_DIR) if f.startswith("haarcascade_") and f.endswith(".xml"))


@register
class HaarNode(Node):
    TYPE = "haar"
    TITLE = "Haar 級聯偵測"
    CATEGORY = "偵測"
    KEYWORDS = ("CascadeClassifier", "haar", "face", "eye", "人臉", "眼睛", "全身", "車牌", "貓臉", "笑")
    DESC = "傳統快速偵測：人臉、眼、全身、車牌等內建模型，也可載入自己的 xml"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("model", "內建模型", "choice", "frontalface_default", choices=tuple(_HAAR)),
        Param("custom", "自訂 xml 路徑（有填就覆蓋內建）", "text", ""),
        Param("scale", "縮放步進", "float", 1.1, 1.02, 2.0, 0.01),
        Param("neighbors", "最少鄰居數（越大越嚴格）", "int", 5, 0, 30),
        Param("min_size", "最小尺寸 (px)", "int", 30, 10, 1000),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._cc, self._path = None, None

    def process(self, inputs):
        p = self.params
        path = p["custom"] or os.path.join(_HAAR_DIR, f"haarcascade_{p['model']}.xml")
        if path != self._path:
            cc = cv2.CascadeClassifier()
            if path.isascii():
                cc.load(path)
            else:                                      # OpenCV cannot open paths that contain Chinese characters: read the bytes and load from memory
                try:
                    with open(path, encoding="utf-8") as f:
                        fs = cv2.FileStorage(f.read(), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
                    cc.read(fs.getFirstTopLevelNode())
                except OSError:
                    pass
            if cc.empty():
                raise FileNotFoundError(T("無法載入級聯檔：{0}", path))
            self._cc, self._path = cc, path
        img = inputs[0]
        rects = self._cc.detectMultiScale(gray(img), p["scale"], p["neighbors"], minSize=(p["min_size"], p["min_size"]))
        label = p["model"] if not p["custom"] else os.path.basename(p["custom"])
        boxes = [(int(x), int(y), int(w), int(h), 1.0, label) for x, y, w, h in rects]
        self.info = {"count": len(boxes), "text": T("{0} 個", len(boxes))}
        return draw_boxes(img, boxes, show_label=False), boxes

    def close(self):
        self._cc, self._path = None, None


@register
class HOGNode(Node):
    TYPE = "hog"
    TITLE = "HOG 行人偵測"
    CATEGORY = "偵測"
    KEYWORDS = ("HOGDescriptor", "people", "pedestrian", "行人", "人", "全身")
    DESC = "OpenCV 內建的行人偵測（HOG＋SVM），不需下載模型，較慢且準確度有限"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("stride", "視窗步進", "int", 8, 4, 32, 4),
        Param("scale", "縮放步進", "float", 1.05, 1.01, 1.5, 0.01),
        Param("hit", "SVM 門檻", "float", 0.0, -2.0, 4.0, 0.1),
        Param("nms", "重疊合併 IoU", "float", 0.4, 0.05, 0.95, 0.05),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._hog = None

    def process(self, inputs):
        if self._hog is None:
            self._hog = cv2.HOGDescriptor()
            self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        p, img = self.params, inputs[0]
        rects, weights = self._hog.detectMultiScale(bgr(img), winStride=(p["stride"], p["stride"]), scale=p["scale"], hitThreshold=p["hit"])
        boxes = [(int(x), int(y), int(w), int(h), float(s), "person") for (x, y, w, h), s in zip(rects, np.ravel(weights))]
        boxes = nms_boxes(boxes, p["nms"])
        self.info = {"count": len(boxes), "text": T("{0} 人", len(boxes))}
        return draw_boxes(img, boxes), boxes

    def close(self):
        self._hog = None


def _poly_boxes(img, polys, labels, color=(0, 255, 0)):
    """Polygon (four corners) -> draw it on the image and return a list of boxes."""
    out, boxes = bgr(img).copy(), []
    for pts, lab in zip(polys, labels):
        pi = np.asarray(pts, np.float32).reshape(-1, 2).astype(np.int32)
        cv2.polylines(out, [pi.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(pi)
        boxes.append((x, y, w, h, 1.0, str(lab)))
        cv2.putText(out, str(lab), (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2, cv2.LINE_AA)
    return out, boxes


@register
class QRNode(Node):
    TYPE = "qr"
    TITLE = "QR code 辨識"
    CATEGORY = "偵測"
    KEYWORDS = ("QRCodeDetector", "QRCodeDetectorAruco", "wechat_qrcode", "qrcode", "二維碼", "掃碼")
    DESC = "找出並解碼畫面中的 QR code；aruco 引擎支援多個，wechat 引擎對模糊與小碼較強"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (Param("engine", "引擎", "choice", "aruco", choices=("aruco", "wechat", "basic")),)

    def process(self, inputs):
        img, eng = inputs[0], self.params["engine"]
        polys, texts = [], []
        if eng == "wechat":
            res, pts = cv2.wechat_qrcode_WeChatQRCode().detectAndDecode(bgr(img))
            polys, texts = list(pts), list(res)
        elif eng == "aruco":
            ok, info, pts, _ = cv2.QRCodeDetectorAruco().detectAndDecodeMulti(bgr(img))
            if ok:
                polys, texts = list(pts), list(info)
        else:
            txt, pts, _ = cv2.QRCodeDetector().detectAndDecode(bgr(img))
            if pts is not None:
                polys, texts = [pts], [txt]
        out, boxes = _poly_boxes(img, polys, texts)
        self.info = {"count": len(boxes), "text": " | ".join(t or "(無法解碼)" for t in texts[:5]) or "沒有 QR code"}
        return out, boxes


@register
class BarcodeNode(Node):
    TYPE = "barcode"
    TITLE = "條碼辨識"
    CATEGORY = "偵測"
    KEYWORDS = ("barcode", "EAN", "UPC", "一維條碼", "商品條碼")
    DESC = "辨識一維條碼（EAN、UPC 等）並解碼"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))

    def process(self, inputs):
        img = inputs[0]
        ok, info, typ, pts = cv2.barcode.BarcodeDetector().detectAndDecodeWithType(bgr(img))
        polys, labels = [], []
        if ok and pts is not None:
            for p, t, ty in zip(pts, info, typ):
                polys.append(p)
                labels.append(f"{t} ({ty})" if t else "(無法解碼)")
        out, boxes = _poly_boxes(img, polys, labels)
        self.info = {"count": len(boxes), "text": " | ".join(labels[:5]) or "沒有條碼"}
        return out, boxes


_ARUCO = sorted(n for n in dir(cv2.aruco) if n.startswith("DICT_"))


@register
class ArucoNode(Node):
    TYPE = "aruco"
    TITLE = "ArUco／AprilTag 標記"
    CATEGORY = "偵測"
    KEYWORDS = ("aruco", "apriltag", "marker", "fiducial", "標記", "定位", "機器人", "AR")
    DESC = "偵測方形標記並回傳 id 與四個角點；字典選 APRILTAG 即可辨識 AprilTag"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"), ("輪廓", "contours"))
    PARAMS = (Param("dict", "字典", "choice", "DICT_4X4_50", choices=tuple(_ARUCO)),)

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._det, self._dict = None, None

    def process(self, inputs):
        img, name = inputs[0], self.params["dict"]
        if self._dict != name:
            self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)), cv2.aruco.DetectorParameters())
            self._dict = name
        corners, ids, _ = self._det.detectMarkers(gray(img))
        ids = [] if ids is None else ids.ravel().tolist()
        out, boxes = _poly_boxes(img, corners, [f"id {i}" for i in ids])
        quads = [np.asarray(c, np.float32).reshape(-1, 1, 2).astype(np.int32) for c in corners]
        self.info = {"count": len(ids), "text": "ids: " + " ".join(map(str, ids[:10])) if ids else "沒有標記"}
        return out, boxes, quads

    def close(self):
        self._det, self._dict = None, None


@register
class YuNetNode(Node):
    TYPE = "yunet"
    TITLE = "YuNet 人臉偵測"
    CATEGORY = "偵測"
    KEYWORDS = ("FaceDetectorYN", "yunet", "face", "landmark", "人臉", "五官", "關鍵點")
    DESC = "輕量深度學習人臉偵測，回傳框與五個臉部關鍵點；需自備 face_detection_yunet 的 onnx（OpenCV Zoo）"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"), ("點", "points"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "onnx 模型路徑", "path", default_model("opencv_zoo", "face_detection_yunet_2023mar.onnx")),
        Param("score", "信心門檻", "float", 0.7, 0.1, 1.0, 0.05),
        Param("nms", "NMS IoU", "float", 0.3, 0.05, 0.95, 0.05),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._det, self._key = None, None

    def process(self, inputs):
        img, p = bgr(inputs[0]), self.params
        if not p["model"] or not os.path.isfile(p["model"]):
            raise FileNotFoundError(T("請在參數指定 YuNet 的 onnx 模型檔"))
        h, w = img.shape[:2]
        key = (p["model"], p["score"], p["nms"])
        if key != self._key:
            with open(p["model"], "rb") as f:        # Load from memory: OpenCV's C++ side cannot open paths with Chinese characters on Windows
                buf = np.frombuffer(f.read(), np.uint8)
            self._det = cv2.FaceDetectorYN.create("onnx", buf, np.empty(0, np.uint8), (w, h), p["score"], p["nms"])
            self._key = key
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(img)
        boxes, pts = [], []
        for f in (faces if faces is not None else []):
            boxes.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[14]), "face"))
            pts += [(float(f[4 + 2 * i]), float(f[5 + 2 * i])) for i in range(5)]
        out = draw_boxes(img, boxes)
        for x, y in pts:
            cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1)
        self.info = {"count": len(boxes), "text": T("{0} 張臉", len(boxes))}
        return out, boxes, np.array(pts, np.float32).reshape(-1, 2)

    def close(self):
        self._det, self._key = None, None
