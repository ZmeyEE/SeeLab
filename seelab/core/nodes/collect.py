"""Collect and detect your own target.

    SampleCollectorNode  while a video plays and a tracker (or a detector) gives the target's box, it saves the frame and the box into a dataset every N frames
    TrainedTargetNode    runs a detector trained from such a dataset (core/trainer.py: HOG features and a linear SVM)

Typical flow:  file (video)  ->  tracker (sample the target in the preview)  ->  collector (the clean frame from the source on its first input, the tracker's boxes on its second)
then "Tools -> Collect and train..." trains a model, and a "trained target" node with that model's name finds the target in new pictures.
The collector writes to disk only while its "Collecting" switch is on (off by default, so opening a flow never fills the disk by itself).
"""
import cv2

from .. import dataset, trainer
from ..i18n import T
from ..node import Node, register
from ..params import Param
from .util import bgr, draw_boxes


@register
class SampleCollectorNode(Node):
    TYPE = "collector"
    TITLE = "樣本蒐集器"
    CATEGORY = "運動"
    KEYWORDS = ("dataset", "collect", "samples", "training data", "蒐集", "資料集", "訓練", "標註", "追蹤")
    DESC = "影片播放時，把目標的框（接目標追蹤的結果）連同原始影格存成資料集，每隔幾張存一張；之後用「工具 → 蒐集與訓練」訓練自己的模型"
    INPUTS = (("影像（原始影格）", "image"), ("框", "boxes"))
    OUTPUTS = (("影像", "image"),)
    REQUIRED = 1
    PARAMS = (
        Param("recording", "蒐集中（打開才會寫入硬碟）", "bool", False),
        Param("dataset", "資料集名稱", "text", "my_target"),
        Param("label", "目標名稱", "text", "target"),
        Param("every", "每隔幾張存一張", "int", 5, 1, 300),
        Param("max_samples", "最多存幾張", "int", 300, 1, 5000),
        Param("min_size", "框的最小邊（像素，太小不存）", "int", 24, 4, 2000),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._n = 0
        self._ds = None

    def _dataset(self):
        """The Dataset object of the current name and label, kept between frames (re-reading its file on every frame would be wasted work)."""
        p = self.params
        if self._ds is None or self._ds.name != dataset.safe_name(p["dataset"]) or self._ds.label != (p["label"] or self._ds.name):
            self._ds = dataset.Dataset(p["dataset"], p["label"])
        return self._ds

    def process(self, inputs):
        img, boxes = inputs
        p = self.params
        self._n += 1
        ds = self._dataset()
        saved = len(ds)
        if p["recording"] and boxes and self._n % p["every"] == 0 and saved < p["max_samples"]:
            x, y, w, h = (int(v) for v in boxes[0][:4])
            if min(w, h) >= p["min_size"]:
                try:
                    saved = ds.add(img if img.ndim == 3 else bgr(img), (x, y, x + w - 1, y + h - 1), "video")
                except ValueError:
                    pass
        out = draw_boxes(img, boxes[:1] if boxes else [], show_label=False)
        state = T("蒐集中") if p["recording"] else T("未開始（打開「蒐集中」）")
        cv2.putText(out, f"{state}  {saved}/{p['max_samples']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if p["recording"] else (200, 200, 200), 2, cv2.LINE_AA)
        self.info = {"text": T("資料集「{0}」已有 {1} 張", ds.name, saved)}
        return out

    def close(self):
        self._n, self._ds = 0, None


@register
class TrainedTargetNode(Node):
    TYPE = "trained_target"
    TITLE = "自訂目標偵測（訓練的模型）"
    CATEGORY = "偵測"
    KEYWORDS = ("hog", "svm", "custom", "trained", "target", "自訂", "訓練", "模型", "目標偵測")
    DESC = "用「蒐集與訓練」做出的模型偵測你的目標（HOG 加 SVM），模型名稱填在參數裡"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    PARAMS = (
        Param("model", "模型名稱（工具 → 蒐集與訓練 訓練後可選）", "text", ""),
        Param("threshold", "分數門檻（愈大愈嚴格）", "float", 0.0, -2.0, 5.0, 0.1),
        Param("scale", "金字塔縮放", "float", 1.05, 1.01, 1.5, 0.01),
        Param("stride", "視窗步長（像素，愈小愈準愈慢）", "int", 8, 4, 32, 4),
    )

    def process(self, inputs):
        p = self.params
        if not p["model"].strip():                                          # nothing chosen yet: show the picture and say what to do (not an error)
            self.info = {"count": 0, "text": T("先填模型名稱：用「工具 → 蒐集與訓練」訓練一個")}
            return bgr(inputs[0]).copy(), []
        try:
            hog, label = trainer.load_hog(p["model"].strip())
        except FileNotFoundError:
            raise ValueError(T("找不到模型「{0}」，請先訓練", p["model"])) from None
        img = bgr(inputs[0])
        dets = trainer.detect(hog, img, p["threshold"], p["scale"], p["stride"])
        boxes = [(d[0], d[1], d[2] - d[0] + 1, d[3] - d[1] + 1, d[4], label) for d in dets]
        self.info = {"count": len(boxes), "text": T("找到 {0} 個「{1}」", len(boxes), label)}
        return draw_boxes(img, boxes), boxes
