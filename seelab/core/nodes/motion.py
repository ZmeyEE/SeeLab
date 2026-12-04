"""Motion and time nodes: processing that needs the "previous frame".

    FrameDiffNode      frame difference (the simplest motion detection)
    BackgroundSubNode  background subtraction (MOG2, KNN, CNT, GSOC): learns a static background and finds moving foreground objects
    OpticalFlowNode    optical flow: sparse (LK tracks feature points) and dense (Farneback, DIS)
    RunningAvgNode     temporal average (reduces noise, extracts the static background)
    TrackerNode        single-object tracker (KCF, CSRT, MIL); the initial box comes from a box in the preview or from detection results

All of these nodes have state (previous frame, background model, tracker). close() clears it when running stops or the source changes, and learning starts over next time.
shortcut: the state is bound to the node, so one node can process only one video stream; use one node per stream when handling several.
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, draw_boxes, gray
from ..i18n import T


@register
class FrameDiffNode(Node):
    TYPE = "framediff"
    TITLE = "影格差分"
    CATEGORY = "運動"
    KEYWORDS = ("absdiff", "motion", "difference", "動態", "移動偵測", "差異")
    DESC = "與前一張影格相減，變化大的地方是移動的東西"
    OUTPUTS = (("遮罩", "image"),)
    PARAMS = (
        Param("threshold", "差異門檻", "int", 25, 1, 255),
        Param("blur", "先模糊（奇數，1 = 不模糊）", "int", 5, 1, 31, 2, odd=True),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._prev = None

    def process(self, inputs):
        p = self.params
        g = gray(inputs[0])
        if p["blur"] > 1:
            g = cv2.GaussianBlur(g, (p["blur"], p["blur"]), 0)
        if self._prev is None or self._prev.shape != g.shape:
            self._prev = g
            return np.zeros_like(g)
        mask = cv2.threshold(cv2.absdiff(g, self._prev), p["threshold"], 255, cv2.THRESH_BINARY)[1]
        self._prev = g
        self.info = {"text": T("變動 {0:.1%}", np.count_nonzero(mask) / mask.size)}
        return mask

    def close(self):
        self._prev = None


@register
class BackgroundSubNode(Node):
    TYPE = "bgsub"
    TITLE = "背景分割"
    CATEGORY = "運動"
    KEYWORDS = ("createBackgroundSubtractorMOG2", "KNN", "CNT", "GSOC", "bgsegm", "foreground", "前景", "背景相減", "監視器")
    DESC = "學習靜態背景，把移動的前景物找出來；固定機位的監視場景首選"
    OUTPUTS = (("前景遮罩", "image"),)
    PARAMS = (
        Param("method", "演算法", "choice", "mog2", choices=("mog2", "knn", "cnt", "gsoc")),
        Param("history", "歷史長度（影格）", "int", 300, 10, 5000, 10),
        Param("threshold", "前景門檻（MOG2／KNN）", "float", 16.0, 1.0, 400.0, 1.0),
        Param("shadows", "偵測並移除陰影", "bool", True),
        Param("lr", "學習率（-1 = 自動）", "float", -1.0, -1.0, 1.0, 0.005),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._bg, self._key = None, None

    def process(self, inputs):
        p = self.params
        key = (p["method"], p["history"], p["threshold"], p["shadows"])
        if self._bg is None or key != self._key:
            m = p["method"]
            if m == "mog2":
                self._bg = cv2.createBackgroundSubtractorMOG2(p["history"], p["threshold"], p["shadows"])
            elif m == "knn":
                self._bg = cv2.createBackgroundSubtractorKNN(p["history"], p["threshold"] * 25, p["shadows"])
            elif m == "cnt":
                self._bg = cv2.bgsegm.createBackgroundSubtractorCNT()
            else:
                self._bg = cv2.bgsegm.createBackgroundSubtractorGSOC()
            self._key = key
        mask = self._bg.apply(bgr(inputs[0]), learningRate=p["lr"])
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]      # 127 is shadow; keep only the foreground at 255
        self.info = {"text": T("前景 {0:.1%}", np.count_nonzero(mask) / mask.size)}
        return mask

    def close(self):
        self._bg, self._key = None, None


@register
class OpticalFlowNode(Node):
    TYPE = "opticalflow"
    TITLE = "光流"
    CATEGORY = "運動"
    KEYWORDS = ("calcOpticalFlowPyrLK", "Farneback", "DIS", "optical flow", "移動方向", "速度", "追蹤特徵點")
    DESC = "估計每個點的移動：lk 追蹤特徵點並畫軌跡，farneback／dis 對整張圖算並以顏色表示方向與速度"
    OUTPUTS = (("標註影像", "image"), ("點", "points"))
    PARAMS = (
        Param("method", "方法", "choice", "lk", choices=("lk", "farneback", "dis")),
        Param("max_points", "LK 特徵點數", "int", 150, 10, 1000, 10),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._prev, self._pts, self._dis = None, None, None

    def process(self, inputs):
        img, p = inputs[0], self.params
        g = gray(img)
        out = bgr(img).copy()
        if self._prev is None or self._prev.shape != g.shape:
            self._prev, self._pts = g, None
            return out, np.zeros((0, 2), np.float32)
        if p["method"] == "lk":
            if self._pts is None or len(self._pts) < 10:
                self._pts = cv2.goodFeaturesToTrack(self._prev, p["max_points"], 0.01, 8)
            if self._pts is None:
                self._prev = g
                return out, np.zeros((0, 2), np.float32)
            new, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, g, self._pts, None, winSize=(21, 21), maxLevel=3)
            good_new, good_old = new[st.ravel() == 1], self._pts[st.ravel() == 1]
            for a, b in zip(good_new.reshape(-1, 2), good_old.reshape(-1, 2)):
                cv2.line(out, (int(b[0]), int(b[1])), (int(a[0]), int(a[1])), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(out, (int(a[0]), int(a[1])), 3, (0, 0, 255), -1)
            mv = np.linalg.norm(good_new.reshape(-1, 2) - good_old.reshape(-1, 2), axis=1)
            self.info = {"text": T("追蹤 {0} 點，平均位移 {1:.1f} px", len(good_new), mv.mean() if len(mv) else 0)}
            self._pts = good_new.reshape(-1, 1, 2)
            self._prev = g
            return out, good_new.reshape(-1, 2).astype(np.float32)
        if p["method"] == "farneback":
            flow = cv2.calcOpticalFlowFarneback(self._prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        else:
            if self._dis is None:
                self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow = self._dis.calc(self._prev, g, None)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros((*g.shape, 3), np.uint8)
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        self.info = {"text": T("平均速度 {0:.2f} px／影格，最大 {1:.1f}", mag.mean(), mag.max())}
        self._prev = g
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), np.zeros((0, 2), np.float32)

    def close(self):
        self._prev, self._pts, self._dis = None, None, None


@register
class RunningAvgNode(Node):
    TYPE = "runningavg"
    TITLE = "時間平均"
    CATEGORY = "運動"
    KEYWORDS = ("accumulateWeighted", "temporal", "denoise", "降噪", "背景", "平均")
    DESC = "把多張影格滑動平均：降低雜訊，移動的東西會變淡，剩下靜態背景"
    PARAMS = (Param("alpha", "新影格權重（越小越平滑）", "float", 0.1, 0.01, 1.0, 0.01),)

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._acc = None

    def process(self, inputs):
        img = inputs[0]
        if self._acc is None or self._acc.shape != img.shape:
            self._acc = img.astype(np.float32)
        cv2.accumulateWeighted(img, self._acc, self.params["alpha"])
        return cv2.convertScaleAbs(self._acc)

    def close(self):
        self._acc = None


@register
class TrackerNode(Node):
    TYPE = "tracker"
    TITLE = "目標追蹤"
    CATEGORY = "運動"
    KEYWORDS = ("TrackerKCF", "TrackerCSRT", "TrackerMIL", "tracking", "追蹤", "跟隨", "取樣")
    DESC = "追蹤單一目標：在預覽框選目標，或接上偵測結果（取第一個框）當初始位置"
    INPUTS = (("影像", "image"), ("初始框（選接）", "boxes"))
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    REQUIRED = 1
    SAMPLE = True
    SAMPLE_HINT = "在預覽圖框選要追蹤的目標"
    PARAMS = (Param("algo", "演算法", "choice", "csrt", choices=("csrt", "kcf", "mil")),)

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._tr, self._algo, self._pending, self._tracking = None, None, None, False

    def _create(self):
        a = self.params["algo"]
        return {"csrt": cv2.TrackerCSRT_create, "kcf": cv2.TrackerKCF_create, "mil": cv2.TrackerMIL_create}[a]()

    def process(self, inputs):
        img, init_boxes = inputs
        frame = bgr(img)
        if self._algo != self.params["algo"]:
            self._tr, self._tracking, self._algo = None, False, self.params["algo"]
        if self._pending is None and not self._tracking and init_boxes:
            b = init_boxes[0]
            self._pending = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        if self._pending is not None:
            self._tr = self._create()
            self._tr.init(frame, self._pending)
            self._tracking, self._pending = True, None
        if not self._tracking:
            self.info = {"count": 0, "text": T("尚未指定目標：請框選或接上偵測結果")}
            return frame.copy(), []
        ok, box = self._tr.update(frame)
        if not ok:
            self._tracking = False
            self.info = {"count": 0, "text": T("目標遺失")}
            return frame.copy(), []
        x, y, w, h = (int(v) for v in box)
        boxes = [(x, y, w, h, 1.0, "track")]
        self.info = {"count": 1, "text": T("追蹤中 ({0},{1}) {2}x{3}", x, y, w, h)}
        return draw_boxes(frame, boxes), boxes

    def apply_sample(self, frame, rect, mask=None):
        x0, y0, x1, y1 = rect
        self._pending = (x0, y0, max(2, x1 - x0 + 1), max(2, y1 - y0 + 1))

    def close(self):
        self._tr, self._algo, self._pending, self._tracking = None, None, None, False
