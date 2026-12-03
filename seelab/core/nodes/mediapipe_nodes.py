"""MediaPipe Tasks nodes (Google's lightweight real-time models: hands, face, pose, gestures, objects, classification, segmentation).

    MpHandsNode       21 hand landmarks per hand, with left / right labels
    MpPoseNode        33 body pose landmarks
    MpFaceMeshNode    478 face landmarks
    MpFaceDetectNode  face detection (box plus 6 keypoints), very fast
    MpGestureNode     gesture recognition (fist, thumbs up, victory, ...)
    MpObjectNode      object detection (EfficientDet-Lite0, 80 COCO classes)
    MpClassifyNode    image classification (EfficientNet-Lite0, 1000 ImageNet classes)
    MpSegmentNode     image segmentation (DeepLab v3, 21 PASCAL VOC classes)
Needs the mediapipe package (pip install mediapipe) and the matching .task / .tflite model files; the default path is the mediapipe subfolder of the model folder.
All nodes run in IMAGE mode one image at a time (independent of frame order); models are cached by path and rebuilt only when parameters change.
shortcut: video mode (VIDEO / LIVE_STREAM) uses the previous result for steadier and faster tracking but needs timestamps and state;
every image is detected independently for now; change this when smoother tracking is needed.
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from ..paths import default_model, need_file
from .util import bgr, draw_boxes
from ..i18n import T

_CACHE: dict[tuple, object] = {}


def _mp():
    """Import mediapipe lazily (loading takes a second or two; do not pay for it when it is not used)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    return mp, BaseOptions, vision


def _base(B, path: str):
    """Load a model from bytes: on Windows MediaPipe's C++ side cannot open paths with Chinese characters (for example a model folder with Chinese in its name), so Python reads the file and hands it over."""
    with open(path, "rb") as f:
        return B(model_asset_buffer=f.read())


def _task(key: tuple, build):
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def _image(img):
    mp, _, _ = _mp()
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr(img), cv2.COLOR_BGR2RGB)))


def _px(lms, w, h):
    """MediaPipe normalized coordinates (0..1) -> pixel coordinates, returns (N, 2) float32."""
    return np.array([[l.x * w, l.y * h] for l in lms], np.float32).reshape(-1, 2)


def _bbox(pts, pad=10):
    if len(pts) == 0:
        return (0, 0, 0, 0)
    x0, y0 = pts.min(0) - pad
    x1, y1 = pts.max(0) + pad
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def _draw_pts(img, pts, color=(0, 255, 0), r=3):
    out = bgr(img).copy()
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), r, color, -1, cv2.LINE_AA)
    return out


def _draw_conn(out, pts, conns, color=(255, 200, 0)):
    for c in conns:
        a, b = pts[c.start], pts[c.end]
        cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 2, cv2.LINE_AA)


def _landmark_node_result(node, img, groups, labels, conns, w, h, pad=10):
    """Shared by hands, face and pose: groups is the list of landmark lists per target -> annotated image, all points, boxes."""
    out = bgr(img).copy()
    all_pts, boxes = [], []
    for g, lab in zip(groups, labels):
        pts = _px(g, w, h)
        if conns:
            _draw_conn(out, pts, conns)
        out = _draw_pts(out, pts)
        all_pts.append(pts)
        boxes.append((*_bbox(pts, pad), 1.0, lab))
    node.info = {"count": len(groups), "text": T("{0} 個", len(groups))}
    return out, (np.concatenate(all_pts) if all_pts else np.zeros((0, 2), np.float32)), boxes


@register
class MpHandsNode(Node):
    TYPE = "mp_hands"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 手部關鍵點"
    CATEGORY = "深度學習"
    KEYWORDS = ("mediapipe", "hand", "landmark", "finger", "手", "手指", "關鍵點", "手勢追蹤")
    DESC = "每隻手 21 個關鍵點，標示左右手；可接到「畫點」或自行計算手指彎曲"
    OUTPUTS = (("標註影像", "image"), ("點", "points"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "hand_landmarker.task", "path", default_model("mediapipe", "hand_landmarker.task")),
        Param("num", "最多幾隻手", "int", 2, 1, 6),
        Param("conf", "偵測信心門檻", "float", 0.5, 0.1, 1.0, 0.05),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "hand_landmarker.task")
        _, B, V = _mp()
        det = _task(("hands", p["model"], p["num"], p["conf"]), lambda: V.HandLandmarker.create_from_options(
            V.HandLandmarkerOptions(base_options=_base(B, p["model"]), num_hands=p["num"],
                                    min_hand_detection_confidence=p["conf"])))
        img = inputs[0]
        r = det.detect(_image(img))
        h, w = img.shape[:2]
        labels = [hd[0].category_name if hd else "hand" for hd in r.handedness]
        return _landmark_node_result(self, img, r.hand_landmarks, labels, V.HandLandmarksConnections.HAND_CONNECTIONS, w, h)


@register
class MpPoseNode(Node):
    TYPE = "mp_pose"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 人體姿態"
    CATEGORY = "深度學習"
    KEYWORDS = ("mediapipe", "pose", "skeleton", "body", "姿態", "骨架", "人體", "關節", "運動分析")
    DESC = "人體 33 個關鍵點（臉、肩、肘、腕、髖、膝、踝等）"
    OUTPUTS = (("標註影像", "image"), ("點", "points"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "pose_landmarker 模型", "path", default_model("mediapipe", "pose_landmarker_lite.task")),
        Param("num", "最多幾個人", "int", 2, 1, 6),
        Param("conf", "偵測信心門檻", "float", 0.5, 0.1, 1.0, 0.05),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "pose_landmarker 模型")
        _, B, V = _mp()
        det = _task(("pose", p["model"], p["num"], p["conf"]), lambda: V.PoseLandmarker.create_from_options(
            V.PoseLandmarkerOptions(base_options=_base(B, p["model"]), num_poses=p["num"],
                                    min_pose_detection_confidence=p["conf"])))
        img = inputs[0]
        r = det.detect(_image(img))
        h, w = img.shape[:2]
        return _landmark_node_result(self, img, r.pose_landmarks, ["person"] * len(r.pose_landmarks),
                                     V.PoseLandmarksConnections.POSE_LANDMARKS, w, h, pad=20)


@register
class MpFaceMeshNode(Node):
    TYPE = "mp_facemesh"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 臉部關鍵點"
    CATEGORY = "深度學習"
    KEYWORDS = ("mediapipe", "face", "landmark", "mesh", "臉", "五官", "表情", "臉部網格")
    DESC = "每張臉 478 個關鍵點（眼、眉、嘴、輪廓），可做表情與頭部姿態分析"
    OUTPUTS = (("標註影像", "image"), ("點", "points"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "face_landmarker.task", "path", default_model("mediapipe", "face_landmarker.task")),
        Param("num", "最多幾張臉", "int", 2, 1, 6),
        Param("conf", "偵測信心門檻", "float", 0.3, 0.05, 1.0, 0.05),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "face_landmarker.task")
        _, B, V = _mp()
        det = _task(("facemesh", p["model"], p["num"], p["conf"]), lambda: V.FaceLandmarker.create_from_options(
            V.FaceLandmarkerOptions(base_options=_base(B, p["model"]), num_faces=p["num"],
                                    min_face_detection_confidence=p["conf"], min_face_presence_confidence=p["conf"])))
        img = inputs[0]
        r = det.detect(_image(img))
        h, w = img.shape[:2]
        out = bgr(img).copy()
        all_pts, boxes = [], []
        for g in r.face_landmarks:
            pts = _px(g, w, h)
            out = _draw_pts(out, pts, (0, 255, 0), 1)
            all_pts.append(pts)
            boxes.append((*_bbox(pts), 1.0, "face"))
        self.info = {"count": len(boxes), "text": T("{0} 張臉", len(boxes))}
        return draw_boxes(out, boxes, 1, False), (np.concatenate(all_pts) if all_pts else np.zeros((0, 2), np.float32)), boxes


@register
class MpFaceDetectNode(Node):
    TYPE = "mp_facedetect"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 人臉偵測"
    CATEGORY = "偵測"
    KEYWORDS = ("mediapipe", "blazeface", "face", "detection", "人臉", "臉", "近距離")
    DESC = "BlazeFace 人臉偵測，回傳框與 6 個關鍵點（雙眼、鼻、嘴、雙耳），速度快；適合 2 公尺內"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"), ("點", "points"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "blaze_face 模型", "path", default_model("mediapipe", "blaze_face_short_range.tflite")),
        Param("conf", "信心門檻", "float", 0.5, 0.1, 1.0, 0.05),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "blaze_face 模型")
        _, B, V = _mp()
        det = _task(("facedet", p["model"], p["conf"]), lambda: V.FaceDetector.create_from_options(
            V.FaceDetectorOptions(base_options=_base(B, p["model"]), min_detection_confidence=p["conf"])))
        img = inputs[0]
        h, w = img.shape[:2]
        r = det.detect(_image(img))
        boxes, pts = [], []
        for d in r.detections:
            bb = d.bounding_box
            boxes.append((bb.origin_x, bb.origin_y, bb.width, bb.height, float(d.categories[0].score), "face"))
            pts += [(k.x * w, k.y * h) for k in d.keypoints]
        out = _draw_pts(draw_boxes(img, boxes), pts, (0, 0, 255))
        self.info = {"count": len(boxes), "text": T("{0} 張臉", len(boxes))}
        return out, boxes, np.array(pts, np.float32).reshape(-1, 2)


@register
class MpGestureNode(Node):
    TYPE = "mp_gesture"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 手勢辨識"
    CATEGORY = "深度學習"
    KEYWORDS = ("mediapipe", "gesture", "hand", "手勢", "比讚", "握拳", "勝利", "手語")
    DESC = "辨識手勢：握拳、張開、指上、比讚、比倒讚、勝利、愛你；框的標籤是手勢名稱"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"), ("點", "points"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "gesture_recognizer.task", "path", default_model("mediapipe", "gesture_recognizer.task")),
        Param("num", "最多幾隻手", "int", 2, 1, 6),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "gesture_recognizer.task")
        _, B, V = _mp()
        det = _task(("gesture", p["model"], p["num"]), lambda: V.GestureRecognizer.create_from_options(
            V.GestureRecognizerOptions(base_options=_base(B, p["model"]), num_hands=p["num"])))
        img = inputs[0]
        h, w = img.shape[:2]
        r = det.recognize(_image(img))
        boxes, allp = [], []
        for lm, g in zip(r.hand_landmarks, r.gestures):
            pts = _px(lm, w, h)
            allp.append(pts)
            top = g[0] if g else None
            boxes.append((*_bbox(pts), float(top.score) if top else 0.0, top.category_name if top else "?"))
        pts_all = np.concatenate(allp) if allp else np.zeros((0, 2), np.float32)
        self.info = {"count": len(boxes), "text": "  ".join(b[5] for b in boxes) or "沒有手"}
        return _draw_pts(draw_boxes(img, boxes), pts_all), boxes, pts_all


@register
class MpObjectNode(Node):
    TYPE = "mp_object"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 物件偵測"
    CATEGORY = "偵測"
    KEYWORDS = ("mediapipe", "efficientdet", "object", "detection", "coco", "物件", "輕量")
    DESC = "EfficientDet-Lite0 偵測 COCO 80 類物件，輕量、CPU 就很快"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "object_detector 模型", "path", default_model("mediapipe", "efficientdet_lite0.tflite")),
        Param("conf", "信心門檻", "float", 0.3, 0.05, 1.0, 0.05),
        Param("max", "最多幾個", "int", 20, 1, 100),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "object_detector 模型")
        _, B, V = _mp()
        det = _task(("object", p["model"], p["conf"], p["max"]), lambda: V.ObjectDetector.create_from_options(
            V.ObjectDetectorOptions(base_options=_base(B, p["model"]), score_threshold=p["conf"], max_results=p["max"])))
        img = inputs[0]
        r = det.detect(_image(img))
        boxes = [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width, d.bounding_box.height,
                  float(d.categories[0].score), d.categories[0].category_name) for d in r.detections]
        self.info = {"count": len(boxes), "text": T("{0} 個", len(boxes))}
        return draw_boxes(img, boxes), boxes


@register
class MpClassifyNode(Node):
    TYPE = "mp_classify"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 影像分類"
    CATEGORY = "深度學習"
    KEYWORDS = ("mediapipe", "efficientnet", "classification", "imagenet", "分類", "這是什麼")
    DESC = "整張圖分類（ImageNet 1000 類），輸出最可能的類別名稱與信心"
    OUTPUTS = (("標註影像", "image"), ("類別", "value"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "image_classifier 模型", "path", default_model("mediapipe", "efficientnet_lite0.tflite")),
        Param("top", "列出前幾名", "int", 3, 1, 10),
    )

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "image_classifier 模型")
        _, B, V = _mp()
        det = _task(("classify", p["model"], p["top"]), lambda: V.ImageClassifier.create_from_options(
            V.ImageClassifierOptions(base_options=_base(B, p["model"]), max_results=p["top"])))
        img = inputs[0]
        cats = det.classify(_image(img)).classifications[0].categories
        out = bgr(img).copy()
        for i, c in enumerate(cats):
            cv2.putText(out, f"{c.category_name} {c.score:.2f}", (8, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        self.info = {"text": "\n".join(f"{c.category_name} {c.score:.2f}" for c in cats)}
        return out, cats[0].category_name if cats else ""


@register
class MpSegmentNode(Node):
    TYPE = "mp_segment"
    REQUIRES = ('mediapipe',)
    TITLE = "MediaPipe 影像分割"
    CATEGORY = "深度學習"
    KEYWORDS = ("mediapipe", "deeplab", "segmentation", "semantic", "分割", "語意分割", "背景", "人像")
    DESC = "DeepLab v3 語意分割（PASCAL VOC 21 類：人、車、貓、狗、椅子…）；輸出彩色疊圖與「非背景」遮罩"
    OUTPUTS = (("疊圖", "image"), ("遮罩", "image"))
    NEEDS_MODEL = True
    PARAMS = (Param("model", "image_segmenter 模型", "path", default_model("mediapipe", "deeplab_v3.tflite")),)

    def process(self, inputs):
        p = self.params
        need_file(p["model"], "image_segmenter 模型")
        _, B, V = _mp()
        seg = _task(("segment", p["model"]), lambda: V.ImageSegmenter.create_from_options(
            V.ImageSegmenterOptions(base_options=_base(B, p["model"]), output_category_mask=True)))
        img = bgr(inputs[0])
        cat = np.squeeze(seg.segment(_image(img)).category_mask.numpy_view()).astype(np.uint8)   # Shape is (H, W, 1)
        fg = (cat > 0).astype(np.uint8) * 255
        color = cv2.applyColorMap((cat * 12).astype(np.uint8), cv2.COLORMAP_HSV)
        color[cat == 0] = img[cat == 0]
        self.info = {"text": T("前景 {0:.1%}，類別 id：{1}", np.count_nonzero(fg) / fg.size, sorted(set(np.unique(cat).tolist()) - {0}))}
        return cv2.addWeighted(img, 0.4, color, 0.6, 0), fg
