"""Image source nodes: camera, file (image or video), image folder, screen capture.

Purpose: the start of a flow; they have no input ports.
    CameraSource  live camera. Reading happens in the worker thread (runtime/runner.py) and does not block the UI.
    FileSource    image or video file. Recorded video allows repeated tests without setting up the scene every time; video can loop.
    FolderSource  images in a folder are shown in turn, for running a batch of test images.
    ScreenSource  capture the screen (mss) to recognize anything in any application or game.
Resource management: the camera and video are opened on the first process() call, reopened automatically when parameters change, and released by close().
"""
import os
import sys

import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from ..i18n import T

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
# shortcut: Windows DirectShow only: auto exposure is 0.75 and manual is 0.25; manual exposure values are usually negative powers of two (-13..-1).
# The numbers are passed to the driver as they are and support differs between cameras; switch to the V4L2 values when running on Linux.
_AUTO_EXPOSURE = (0.75, 0.25)   # (auto, manual)
_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY   # DirectShow is the reliable choice on Windows; elsewhere let OpenCV pick


def read_image(path: str) -> np.ndarray:
    """Read an image. Uses imdecode: cv2.imread cannot read paths with Chinese characters on Windows."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(T("無法解讀圖片：{0}", os.path.basename(path)))
    return img


@register
class CameraSource(Node):
    TYPE = "camera"
    TITLE = "相機來源"
    CATEGORY = "來源"
    KEYWORDS = ("webcam", "camera", "usb", "videocapture", "即時", "攝影機", "鏡頭")
    DESC = "即時相機（USB／內建），可設解析度與曝光"
    INPUTS = ()
    REQUIRED = 0
    NEEDS_HARDWARE = True
    PARAMS = (
        Param("device", "相機", "camera", 0, 0, 9),
        Param("width", "寬度", "int", 640, 160, 1920, 10),
        Param("height", "高度", "int", 480, 120, 1080, 10),
        Param("auto_exposure", "自動曝光", "bool", True),
        Param("exposure", "手動曝光", "int", -6, -13, 10000, enabled_if="!auto_exposure"),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._cap = None
        self._opened = None      # (device, width, height) used when it was opened
        self._applied_exp = None

    def _open(self):
        """Open the device and ask for the size; raises RuntimeError when it cannot be opened."""
        p = self.params
        cap = cv2.VideoCapture(p["device"], _BACKEND)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(T("無法開啟相機 {0}", p['device']))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, p["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, p["height"])
        self._cap, self._opened, self._applied_exp = cap, (p["device"], p["width"], p["height"]), None

    def process(self, inputs):
        p = self.params
        key = (p["device"], p["width"], p["height"])
        if self._cap is None or self._opened != key:
            self.close()
            self._open()
        exp = (p["auto_exposure"], p["exposure"])
        if exp != self._applied_exp:     # Exposure is sent to the driver only when it changed, instead of resetting it on every frame
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, _AUTO_EXPOSURE[0 if exp[0] else 1])
            if not exp[0]:
                self._cap.set(cv2.CAP_PROP_EXPOSURE, exp[1])
            self._applied_exp = exp
        ok, frame = self._cap.read()
        if not ok:                       # A USB camera that was unplugged and replugged, or a virtual camera that restarted: reopen once before giving up
            self.close()
            self._open()
            ok, frame = self._cap.read()
            if not ok:
                self.close()
                raise RuntimeError(T("相機讀取失敗"))
        self.info = {"text": f"{frame.shape[1]}x{frame.shape[0]}"}
        return frame

    def close(self):
        if self._cap is not None:
            self._cap.release()
        self._cap, self._opened = None, None


@register
class FileSource(Node):
    TYPE = "file"
    TITLE = "檔案來源"
    CATEGORY = "來源"
    KEYWORDS = ("image", "video", "imread", "videocapture", "圖片", "影片", "靜態", "mp4", "png", "jpg")
    DESC = "讀取圖片或影片檔；影片可循環播放，適合反覆測試同一段畫面"
    INPUTS = ()
    REQUIRED = 0
    PARAMS = (
        Param("path", "檔案（圖片或影片）", "path", ""),
        Param("loop", "影片循環播放", "bool", True),
        Param("start", "影片從第幾幀開始（改這個就是跳轉）", "int", 0, 0, 10_000_000),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._cap = None
        self._image = None
        self._loaded = None      # Path that is loaded
        self._applied_start = 0  # The frame seeked to last; seek again only when the start parameter changed, otherwise every frame would jump back

    def process(self, inputs):
        path = self.params["path"]
        if not path:
            raise ValueError(T("尚未選擇檔案"))
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        if self._loaded != path:
            self.close()
            if os.path.splitext(path)[1].lower() in IMAGE_EXTS:
                self._image = read_image(path)
            else:
                self._cap = cv2.VideoCapture(path)
                if not self._cap.isOpened():
                    raise ValueError(T("無法開啟影片"))
                self._applied_start = 0
            self._loaded = path
        frame = self._image
        text = ""
        if frame is None:
            start = self.params["start"]
            if start != self._applied_start:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                self._applied_start = start
            ok, frame = self._cap.read()
            if not ok and self.params["loop"]:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                ok, frame = self._cap.read()
            if not ok:
                raise RuntimeError(T("影片已播完"))
            total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            idx = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1      # The frame just read is frame idx (counted from 0)
            text = f"　第 {idx} / {total} 幀"
        self.info = {"text": f"{frame.shape[1]}x{frame.shape[0]}{text}"}
        return frame

    def close(self):
        if self._cap is not None:
            self._cap.release()
        self._cap, self._image, self._loaded = None, None, None


@register
class FolderSource(Node):
    TYPE = "folder"
    TITLE = "圖片資料夾"
    CATEGORY = "來源"
    KEYWORDS = ("dataset", "batch", "glob", "資料集", "批次", "輪播", "資料夾")
    DESC = "資料夾內的圖片依檔名順序逐張輪播，用來批次測試一組圖"
    INPUTS = ()
    REQUIRED = 0
    PARAMS = (
        Param("path", "圖片資料夾", "folder", ""),
        Param("every", "每幾張影格換下一張", "int", 15, 1, 600),
        Param("loop", "播完從頭開始", "bool", True),
        Param("auto", "自動換下一張", "bool", True),
        Param("index", "目前第幾張（1 起；關閉自動換時用，或按 [ ] 切換）", "int", 1, 1, 1_000_000),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._files, self._folder, self._idx, self._tick = [], None, 0, 0

    def count(self) -> int:
        """Number of images found in the folder at the last run (0 before the first run)."""
        return len(self._files)

    def process(self, inputs):
        folder = self.params["path"]
        if not os.path.isdir(folder):
            raise FileNotFoundError(folder or T("尚未輸入資料夾"))
        if folder != self._folder:
            self._files = sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
            self._folder, self._idx, self._tick = folder, 0, 0
        if not self._files:
            raise ValueError(T("資料夾內沒有圖片"))
        if not self.params["auto"]:                       # manual browsing: show exactly the image the index points at
            self._idx = min(self.params["index"], len(self._files)) - 1
        elif self._tick >= self.params["every"]:
            self._tick = 0
            self._idx += 1
            if self._idx >= len(self._files):
                self._idx = 0 if self.params["loop"] else len(self._files) - 1
        self._tick += 1
        name = self._files[self._idx]
        img = read_image(os.path.join(folder, name))
        self.info = {"text": f"{self._idx + 1}/{len(self._files)}  {name}"}
        return img

    def close(self):
        self._files, self._folder, self._idx, self._tick = [], None, 0, 0


@register
class ScreenSource(Node):
    TYPE = "screen"
    REQUIRES = ('mss',)
    TITLE = "螢幕擷取"
    CATEGORY = "來源"
    KEYWORDS = ("mss", "screenshot", "capture", "desktop", "game", "螢幕", "截圖", "遊戲", "桌面")
    DESC = "擷取螢幕畫面（可指定區域），用來辨識任何軟體或遊戲的畫面"
    INPUTS = ()
    REQUIRED = 0
    NEEDS_HARDWARE = True            # Reads the user's screen content; automatic tests only check the shape and keep nothing
    PARAMS = (
        Param("monitor", "螢幕編號（1 起）", "int", 1, 1, 8),
        Param("left", "區域左", "int", 0, 0, 10000),
        Param("top", "區域上", "int", 0, 0, 10000),
        Param("width", "區域寬（0 = 整個螢幕）", "int", 640, 0, 10000, 10),
        Param("height", "區域高（0 = 整個螢幕）", "int", 480, 0, 10000, 10),
    )

    def __init__(self, node_id, params=None):
        super().__init__(node_id, params)
        self._sct = None

    def process(self, inputs):
        import mss                                   # Imported lazily: without mss only this node is unusable
        if self._sct is None:
            self._sct = mss.mss()
        p = self.params
        mons = self._sct.monitors
        if p["monitor"] >= len(mons):
            raise ValueError(T("沒有螢幕 {0}（共 {1} 個）", p['monitor'], len(mons) - 1))
        m = mons[p["monitor"]]
        if p["width"] and p["height"]:
            region = {"left": m["left"] + p["left"], "top": m["top"] + p["top"], "width": p["width"], "height": p["height"]}
        else:
            region = m
        shot = np.asarray(self._sct.grab(region))   # BGRA
        frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
        self.info = {"text": f"{frame.shape[1]}x{frame.shape[0]}"}
        return frame

    def close(self):
        sct, self._sct = self._sct, None
        if sct is not None:
            try:
                sct.close()
            except Exception:  # noqa: BLE001  mss keeps its handles per thread: closed from another thread than the one that grabbed, it cannot release them (the OS does at exit)
                pass
