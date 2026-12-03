"""Deep-learning inference nodes.

    YoloNode      Ultralytics YOLO: detection, instance segmentation, pose, classification, oriented boxes, with optional tracking (ByteTrack / BoT-SORT).
                  The model file decides the task (yolov8n.pt detection, yolov8n-seg.pt segmentation, yolov8n-pose.pt pose, yolov8n-cls.pt classification).
    YoloOnnxNode  Runs YOLOv8 / YOLOv5 onnx directly with OpenCV DNN; no torch needed, fast to start; detection only.
    YoloWorldNode YOLO-World: describe what to find in text (open vocabulary), real time.
    SamNode       SAM / SAM 2 / FastSAM: segmentation prompted by boxes or points, or segment everything.

Model files come from the user or the Extension Center (nothing is downloaded behind your back): put the path in the node parameter.
Loading a model is slow (seconds), so loaded models are cached at module level and each path is loaded once; running again does not reload.
shortcut: the cache is never released; with many different models memory (and GPU memory) accumulates, restart the program when that matters.
"""
import os

import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from ..paths import default_model, need_file
from .util import bgr, draw_boxes, label_color, nms_boxes
from ..i18n import T

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"]

_YOLO_CACHE: dict[str, object] = {}


def _ultralytics():
    """Import Ultralytics lazily and switch off its anonymous usage analytics for this process.
    By default Ultralytics posts a small event (CPU model, Python and torch versions, a random session id) to Google Analytics whenever a model runs;
    SeeLab promises that nothing leaves the computer except the downloads the user starts in the Extension Center.
    Only the in-memory switch is flipped, so the user's own Ultralytics settings file is left alone."""
    import ultralytics
    try:
        from ultralytics.utils.events import events
        events.enabled = False
    except Exception:  # noqa: BLE001  a future Ultralytics layout must not break detection; the test notices if this stops working
        pass
    return ultralytics


@register
class YoloNode(Node):
    TYPE = "yolo"
    REQUIRES = ('ultralytics',)
    TITLE = "YOLO（Ultralytics）"
    CATEGORY = "深度學習"
    KEYWORDS = ("ultralytics", "yolov8", "yolo11", "detect", "segment", "pose", "classify", "obb", "track",
                "偵測", "分割", "姿態", "分類", "追蹤", "物件", "骨架", "人", "車")
    DESC = "YOLO 系列：偵測／分割／姿態／分類／旋轉框，可開追蹤；任務由模型檔決定（預設 yolov8n；換 -seg／-pose／-cls／-obb 模型就換任務）"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"), ("點", "points"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "模型檔路徑（.pt／.onnx）", "path", default_model("ultralytics", "yolov8n.pt")),
        Param("conf", "信心門檻", "float", 0.25, 0.01, 1.0, 0.01),
        Param("iou", "NMS IoU", "float", 0.45, 0.05, 0.95, 0.05),
        Param("imgsz", "輸入大小（32 的倍數）", "int", 640, 64, 1920, 32),
        Param("device", "裝置", "choice", "auto", choices=("auto", "cpu", "cuda:0")),
        Param("classes", "只留這些類別（名稱或編號，逗號分隔，空白 = 全部）", "text", ""),
        Param("track", "開啟追蹤（框的 label 加上 ID）", "bool", False),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "YOLO 模型檔")
        YOLO = _ultralytics().YOLO                         # Imported lazily: loading torch takes several seconds, so do not pay for it when it is not used
        model = _YOLO_CACHE.get(p["model"])
        if model is None:
            model = _YOLO_CACHE[p["model"]] = YOLO(p["model"])
        names = model.names
        by_name = {v: k for k, v in names.items()}
        ids = None
        if p["classes"].strip():
            ids = [int(t) if t.strip().isdigit() else by_name[t.strip()] for t in p["classes"].split(",") if t.strip()]
        kw = dict(conf=p["conf"], iou=p["iou"], imgsz=p["imgsz"], classes=ids, verbose=False)
        if p["device"] != "auto":
            kw["device"] = p["device"]
        img = bgr(inputs[0])
        r = (model.track(img, persist=True, **kw) if p["track"] else model.predict(img, **kw))[0]
        boxes = []
        obb = getattr(r, "obb", None)                        # Old ultralytics (for example 8.0.x) has no obb attribute
        if obb is not None:
            r_obb = obb
            for xyxyxyxy, c, k in zip(r_obb.xyxyxyxy.cpu().numpy(), r_obb.conf.cpu().numpy(), r_obb.cls.cpu().numpy()):
                x, y, w, h = cv2.boundingRect(xyxyxyxy.astype(np.int32))
                boxes.append((x, y, w, h, float(c), names[int(k)]))
        elif r.boxes is not None and len(r.boxes):
            tid = r.boxes.id.cpu().numpy().astype(int) if (p["track"] and r.boxes.id is not None) else None
            for i, (xyxy, c, k) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())):
                x0, y0, x1, y1 = xyxy
                lab = names[int(k)] + (f" #{tid[i]}" if tid is not None else "")
                boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), float(c), lab))
        pts = np.zeros((0, 2), np.float32)
        if r.keypoints is not None and r.keypoints.xy is not None and len(r.keypoints.xy):
            pts = r.keypoints.xy.cpu().numpy().reshape(-1, 2).astype(np.float32)
        text = f"{len(boxes)} 個"
        if r.probs is not None:                              # Classification model: no boxes, only the most likely class
            k = int(r.probs.top1)
            text = f"{names[k]} {float(r.probs.top1conf):.2f}"
        self.info = {"count": len(boxes), "text": text}
        return r.plot(), boxes, pts

    def close(self):
        # The tracker state lives in the predictor; after stopping, a new run should start numbering from the beginning
        model = _YOLO_CACHE.get(self.params["model"])
        if model is not None and getattr(model, "predictor", None) is not None:
            model.predictor = None


@register
class YoloOnnxNode(Node):
    TYPE = "yoloonnx"
    TITLE = "YOLO ONNX（OpenCV DNN）"
    CATEGORY = "深度學習"
    KEYWORDS = ("cv2.dnn", "onnx", "yolov8", "yolov5", "readNetFromONNX", "偵測", "輕量", "不用torch", "物件")
    DESC = "用 OpenCV DNN 跑 YOLOv8／YOLOv5 的 onnx 偵測，不需要 torch，啟動快；類別名稱用 COCO 80 類"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "onnx 模型路徑", "path", ""),
        Param("conf", "信心門檻", "float", 0.25, 0.01, 1.0, 0.01),
        Param("iou", "NMS IoU", "float", 0.45, 0.05, 0.95, 0.05),
        Param("imgsz", "輸入大小（要與模型匯出時相同）", "int", 640, 64, 1920, 32),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._net, self._path, self._size = None, None, None

    def _forward(self, img, s):
        """Letterbox at input size s and run inference; returns (raw output, scale, left padding, top padding)."""
        h, w = img.shape[:2]
        r = min(s / w, s / h)                                # letterbox: scale keeping the aspect ratio and pad with gray to a square
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((s, s, 3), 114, np.uint8)
        px, py = (s - nw) // 2, (s - nh) // 2
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
        self._net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (s, s), swapRB=True))
        return self._net.forward()[0], r, px, py

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "onnx 模型檔")
        if self._path != p["model"]:
            with open(p["model"], "rb") as f:        # Load from memory: OpenCV's C++ side cannot open paths with Chinese characters on Windows
                self._net = cv2.dnn.readNetFromONNX(np.frombuffer(f.read(), np.uint8))
            self._path, self._size = p["model"], None
        img = bgr(inputs[0])
        if self._size is None:
            # The input size of an onnx model is fixed at export time and OpenCV fails outright on a mismatch; try the usual sizes in order and remember the first one that runs
            last = None
            old = cv2.getLogLevel()
            cv2.setLogLevel(0)   # Trial and error is expected here; do not let OpenCV print a pile of errors
            try:
                for s in dict.fromkeys([p["imgsz"], 640, 320, 416, 512, 480, 960, 1280]):
                    try:
                        res = self._forward(img, s)
                        self._size = s
                        break
                    except cv2.error as e:
                        last = e
                else:
                    raise RuntimeError(T("模型無法以常見輸入大小執行：{0}", last))
            finally:
                cv2.setLogLevel(old)
        else:
            res = self._forward(img, self._size)
        out, r, px, py = res
        if out.shape[0] < out.shape[1]:                      # YOLOv8: (4 + number of classes, number of anchors), transposed to (anchors, 4 + classes)
            out = out.T
            scores_all, cls_ids = out[:, 4:], None
            cls_ids = scores_all.argmax(1)
            conf = scores_all.max(1)
        else:                                                # YOLOv5: (anchors, 5 + number of classes); column 5 is the objectness confidence
            conf_obj = out[:, 4]
            cls_scores = out[:, 5:]
            cls_ids = cls_scores.argmax(1)
            conf = conf_obj * cls_scores.max(1)
        keep = conf >= p["conf"]
        out, conf, cls_ids = out[keep], conf[keep], cls_ids[keep]
        boxes = []
        for (cx, cy, bw, bh), c, k in zip(out[:, :4], conf, cls_ids):
            x = (cx - bw / 2 - px) / r
            y = (cy - bh / 2 - py) / r
            boxes.append((int(x), int(y), int(bw / r), int(bh / r), float(c), COCO[int(k)] if int(k) < len(COCO) else str(int(k))))
        boxes = nms_boxes(boxes, p["iou"])
        self.info = {"count": len(boxes), "text": T("{0} 個（輸入 {1}）", len(boxes), self._size)}
        return draw_boxes(img, boxes), boxes

    def close(self):
        self._net, self._path, self._size = None, None, None


@register
class YoloWorldNode(Node):
    TYPE = "yoloworld"
    REQUIRES = ('ultralytics',)
    TITLE = "YOLO-World 開放詞彙偵測"
    CATEGORY = "深度學習"
    KEYWORDS = ("yolo-world", "yoloworld", "open vocabulary", "zero-shot", "用文字找", "開放詞彙", "即時")
    DESC = "即時的開放詞彙偵測：用英文文字描述想找的東西，比 OWL-ViT 快很多；需要 yolov8s-worldv2.pt 之類的模型"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "YOLO-World 模型檔", "path", default_model("ultralytics", "yolov8s-worldv2.pt")),
        Param("classes", "要找的東西（英文，逗號分隔）", "text", "person, cup, laptop, bottle"),
        Param("conf", "信心門檻", "float", 0.25, 0.01, 1.0, 0.01),
        Param("device", "裝置", "choice", "auto", choices=("auto", "cpu", "cuda:0")),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "YOLO-World 模型檔")
        YOLOWorld = _ultralytics().YOLOWorld
        names =[c.strip() for c in p["classes"].replace("，", ",").split(",") if c.strip()]
        if not names:
            raise ValueError(T("請填要找的東西，用逗號分隔"))
        key = (p["model"], tuple(names))
        model = _YOLO_CACHE.get(key)
        if model is None:
            model = YOLOWorld(p["model"])
            model.set_classes(names)                       # The text description is encoded here; changing it rebuilds the model, so it is part of the cache key
            _YOLO_CACHE[key] = model
        kw = dict(conf=p["conf"], verbose=False)
        if p["device"] != "auto":
            kw["device"] = p["device"]
        r = model.predict(bgr(inputs[0]), **kw)[0]
        boxes = [(int(x0), int(y0), int(x1 - x0), int(y1 - y0), float(c), r.names[int(k)])
                 for (x0, y0, x1, y1), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
        self.info = {"count": len(boxes), "text": T("{0} 個", len(boxes))}
        return draw_boxes(inputs[0], boxes), boxes


@register
class SamNode(Node):
    TYPE = "sam"
    REQUIRES = ('ultralytics',)
    TITLE = "SAM／SAM 2／FastSAM 分割"
    CATEGORY = "深度學習"
    KEYWORDS = ("sam", "sam2", "segment anything", "fastsam", "mask", "分割任何東西", "摳圖", "提示", "框選分割")
    DESC = "用「框」或「點」當提示分割物體（接偵測節點的框，或接點）；都不接就分割整張圖所有東西（慢）。模型檔名含 fastsam 時改用 FastSAM"
    INPUTS = (("影像", "image"), ("提示框（選接）", "boxes"), ("提示點（選接）", "points"))
    OUTPUTS = (("疊圖", "image"), ("遮罩", "image"), ("框", "boxes"))
    REQUIRED = 1
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "SAM 模型檔（sam2_t.pt、sam_b.pt、FastSAM-s.pt…）", "path", default_model("ultralytics", "sam2_t.pt")),
        Param("device", "裝置", "choice", "auto", choices=("auto", "cpu", "cuda:0")),
    )

    def process(self, inputs):
        img, boxes, points = inputs[0], inputs[1], inputs[2]
        p = self.params
        need_file(p["model"], "SAM 模型檔")
        ultralytics = _ultralytics()
        key = ("sam", p["model"])
        model = _YOLO_CACHE.get(key)
        if model is None:
            cls = ultralytics.FastSAM if "fastsam" in os.path.basename(p["model"]).lower() else ultralytics.SAM
            model = _YOLO_CACHE[key] = cls(p["model"])
        kw = {"verbose": False}
        if p["device"] != "auto":
            kw["device"] = p["device"]
        if boxes:
            kw["bboxes"] = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes]
        elif points is not None and len(points):
            kw["points"] = [[float(x), float(y)] for x, y in points]
            kw["labels"] = [1] * len(points)
        img = bgr(img)
        r = model(img, **kw)[0]
        union = np.zeros(img.shape[:2], np.uint8)
        color = np.zeros_like(img)
        out_boxes = []
        for i, poly in enumerate(r.masks.xy if r.masks is not None else []):
            if len(poly) < 3:
                continue
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [poly.astype(np.int32)], 255)
            union |= m
            color[m > 0] = label_color(i)
            x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
            out_boxes.append((x, y, w, h, 1.0, "mask"))
        self.info = {"count": len(out_boxes), "text": T("{0} 個遮罩", len(out_boxes))}
        return cv2.addWeighted(img, 0.5, color, 0.5, 0), union, out_boxes
