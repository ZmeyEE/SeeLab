"""Multi-object tracking and counting nodes (Roboflow trackers and supervision).

    TrackBoxesNode  boxes from any detection node -> add a tracking id (ByteTrack, SORT, OC-SORT) so the same target keeps the same #id across frames
    ZoneCountNode   number of boxes inside a polygon zone (foot traffic, parking spots, intrusion into a danger zone)
    LineCrossNode   cumulative in / out count of objects crossing a line (needs tracking first; the box label must carry #id)
The box label has the form "class #id"; downstream nodes can filter by class with the box filter.
shortcut: tracking uses boxes only (IoU matching plus Kalman filter) and ignores appearance; ids switch when targets cross or are occluded for a long time.
When appearance features are needed, use BoT-SORT (provided by the trackers package, needs the image and a ReID model; not wired up yet).
"""
import re

import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, put_text_unicode
from ..i18n import T

_ID = re.compile(r"\s#(\d+)$")


def _to_detections(boxes):
    """Box list -> supervision.Detections; returns (detections, label list), class_id is the position of the label in the list."""
    import supervision as sv
    labels = sorted({str(b[5]) for b in boxes})
    xyxy = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes], np.float32).reshape(-1, 4)
    conf = np.array([float(b[4]) if float(b[4]) > 0 else 1.0 for b in boxes], np.float32)   # A score of 0 means "no score"; treat it as 1
    cls = np.array([labels.index(str(b[5])) for b in boxes], int)
    return sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls), labels


def _parse_polygon(text: str) -> np.ndarray:
    try:
        pts = [tuple(int(float(v)) for v in pair.split(",")) for pair in text.replace("；", ";").split(";") if pair.strip()]
        arr = np.array(pts, np.int64)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
            raise ValueError
        return arr
    except ValueError:
        raise ValueError(T("多邊形格式：x1,y1;x2,y2;x3,y3（至少 3 個點）")) from None


@register
class TrackBoxesNode(Node):
    TYPE = "trackboxes"
    REQUIRES = ('trackers', 'supervision')
    TITLE = "多目標追蹤（ByteTrack／SORT）"
    CATEGORY = "運動"
    KEYWORDS = ("bytetrack", "sort", "ocsort", "tracker", "mot", "trackers", "追蹤", "編號", "id", "人流")
    DESC = "接在偵測節點後面，替每個目標加上跨影格不變的編號；框的標籤變成「類別 #編號」"
    INPUTS = (("框", "boxes"), ("影像（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    REQUIRED = 1
    PARAMS = (
        Param("algo", "演算法", "choice", "bytetrack", choices=("bytetrack", "sort", "ocsort")),
        Param("lost", "遺失後保留幾張影格", "int", 30, 1, 300),
        Param("min_hits", "連續出現幾張才給編號", "int", 1, 1, 10),
        Param("fps", "影格率（影響保留時間換算）", "float", 30.0, 1.0, 120.0, 1.0),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._tr, self._key = None, None

    def process(self, inputs):
        import trackers
        boxes, img = inputs
        p = self.params
        key = (p["algo"], p["lost"], p["min_hits"], p["fps"])
        if self._tr is None or key != self._key:
            cls = {"bytetrack": trackers.ByteTrackTracker, "sort": trackers.SORTTracker, "ocsort": trackers.OCSORTTracker}[p["algo"]]
            kw = dict(lost_track_buffer=p["lost"], frame_rate=p["fps"], minimum_consecutive_frames=p["min_hits"])
            if p["algo"] in ("bytetrack", "sort"):
                kw["track_activation_threshold"] = 0.1          # Allow tracks to start from low-score detections; the score threshold is left to the detection node and the box filter
            self._tr, self._key = cls(**kw), key
        det, labels = _to_detections(boxes)
        tracked = self._tr.update(det)
        out_boxes = []
        for (x0, y0, x1, y1), cid, tid, conf in zip(tracked.xyxy, tracked.class_id, tracked.tracker_id, tracked.confidence):
            if int(tid) < 0:
                continue
            lab = labels[int(cid)] if 0 <= int(cid) < len(labels) else ""
            out_boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0), float(conf), f"{lab} #{int(tid)}"))
        canvas = None
        if img is not None:
            from .util import draw_boxes
            canvas = draw_boxes(img, out_boxes)
        self.info = {"count": len(out_boxes), "text": T("追蹤中 {0} 個", len(out_boxes))}
        return canvas, out_boxes

    def close(self):
        self._tr, self._key = None, None


@register
class ZoneCountNode(Node):
    TYPE = "zonecount"
    REQUIRES = ('supervision',)
    TITLE = "區域計數"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("polygonzone", "zone", "region", "roi", "count", "區域", "入侵", "人流", "停車", "進入")
    DESC = "數有幾個目標落在多邊形區域內（用框的下緣中點判斷）；輸出區域內的框與數量"
    INPUTS = (("框", "boxes"), ("影像（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("區域內的框", "boxes"), ("數量", "value"))
    REQUIRED = 1
    PARAMS = (
        Param("polygon", "區域頂點（x,y;x,y;…）", "text", "100,100;500,100;500,400;100,400"),
        Param("anchor", "判斷點", "choice", "bottom_center", choices=("bottom_center", "center")),
    )

    def process(self, inputs):
        import supervision as sv
        boxes, img = inputs
        poly = _parse_polygon(self.params["polygon"])
        pos = sv.Position.BOTTOM_CENTER if self.params["anchor"] == "bottom_center" else sv.Position.CENTER
        zone = sv.PolygonZone(polygon=poly, triggering_anchors=(pos,))
        det, _ = _to_detections(boxes)
        inside = zone.trigger(det) if len(boxes) else np.zeros(0, bool)
        picked = [b for b, m in zip(boxes, inside) if m]
        canvas = None
        if img is not None:
            from .util import draw_boxes
            canvas = draw_boxes(img, picked)
            cv2.polylines(canvas, [poly.astype(np.int32).reshape(-1, 1, 2)], True, (0, 140, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"in zone: {len(picked)}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        self.info = {"count": len(picked), "text": T("區域內 {0} / 全部 {1}", len(picked), len(boxes))}
        return canvas, picked, len(picked)


@register
class LineCrossNode(Node):
    TYPE = "linecross"
    REQUIRES = ('supervision',)
    TITLE = "過線計數"
    CATEGORY = "繪製與輸出"
    KEYWORDS = ("linezone", "line counter", "crossing", "過線", "進出", "出入口", "人流計數")
    DESC = "累計穿過一條線的進／出數量；輸入必須是帶 #編號 的框（先接「多目標追蹤」）"
    INPUTS = (("追蹤後的框", "boxes"), ("影像（選接）", "image"))
    OUTPUTS = (("標註影像", "image"), ("進出", "value"))
    REQUIRED = 1
    PARAMS = (
        Param("x1", "線起點 x", "int", 100, 0, 20000), Param("y1", "線起點 y", "int", 240, 0, 20000),
        Param("x2", "線終點 x", "int", 540, 0, 20000), Param("y2", "線終點 y", "int", 240, 0, 20000),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._zone, self._key = None, None

    def process(self, inputs):
        import supervision as sv
        boxes, img = inputs
        p = self.params
        key = (p["x1"], p["y1"], p["x2"], p["y2"])
        if self._zone is None or key != self._key:
            self._zone = sv.LineZone(start=sv.Point(p["x1"], p["y1"]), end=sv.Point(p["x2"], p["y2"]))
            self._key = key
        ided = [(b, int(m.group(1))) for b in boxes if (m := _ID.search(str(b[5])))]
        if ided:
            det, _ = _to_detections([b for b, _ in ided])
            det.tracker_id = np.array([i for _, i in ided], int)
            self._zone.trigger(det)
        text = f"進 {self._zone.in_count} / 出 {self._zone.out_count}"
        canvas = None
        if img is not None:
            canvas = bgr(img).copy()
            cv2.line(canvas, (p["x1"], p["y1"]), (p["x2"], p["y2"]), (0, 140, 255), 3, cv2.LINE_AA)
            canvas = put_text_unicode(canvas, text, (8, 6), (0, 255, 255), 24)
        self.info = {"text": text if ided or boxes == [] else text + "\n（框的標籤沒有 #編號？請先接多目標追蹤）"}
        return canvas, text

    def close(self):
        self._zone, self._key = None, None
