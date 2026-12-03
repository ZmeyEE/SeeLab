"""Example flows: load one from the "Examples" menu to see how each kind of technique is wired, then change it into your own.

Why: the toolbox has over 100 nodes and an empty canvas gives no hint where to start; examples are runnable documentation.
How: each example is a function that returns a built Graph; sources use sample images or videos (results show at once without a camera),
      to use a camera replace the source node with "Camera". When a sample asset is missing it falls back to a built-in synthetic image (recorded in missing_assets,
      the UI points to the Extension Center to download it) so the loaded flow does not fill with errors. The video examples use a program-generated balls.mp4 (no copyright issues).
      Examples that take "your own video" leave the source path empty and the UI opens a file dialog when they load.

    TEMPLATES   [(title, one-line description, build function)], the menu shows them in this order
    build(i)    build the Graph of example i

shortcut: sample images live in the samples folder of the model folder (downloaded as the sample-assets item in the Extension Center); without them the built-in synthetic images are used.
"""
import os

from . import appdata
from .graph import Graph
from .paths import MODEL_DIR

_HERE = os.path.dirname(os.path.abspath(__file__))
_SAMPLES = os.path.normpath(os.path.join(_HERE, "..", "..", "samples"))
_X = 310        # Horizontal spacing between nodes (node width is 250 at the default text size, plus a gap for the edges)


missing_assets: list[str] = []      # Asset file names that could not be found during this load; the UI clears the list after reading it and tells the user


def take_missing() -> list[str]:
    out = list(dict.fromkeys(missing_assets))
    missing_assets.clear()
    return out


def _sample(name: str) -> str:
    """Sample asset path. Search order: data/samples (including generated ones) -> model folder/samples (downloaded by the Extension Center) -> project samples.
    Synthetic assets (scene.png, cups.png, balls.mp4) are generated on the spot when not found; a photo that needs downloading falls back to cups.png and the missing file is recorded.
    """
    for d in (appdata.sub("samples"), os.path.join(MODEL_DIR, "samples"), _SAMPLES):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    gen = appdata.sub("samples", create=True)
    from samples import make_samples
    if name == "scene.png":
        return make_samples.make_scene(os.path.join(gen, name))
    if name == "balls.mp4":
        return make_samples.make_video(os.path.join(gen, name))
    if name != "cups.png":
        missing_assets.append(name)
    return make_samples.make_cups(os.path.join(gen, "cups.png"))


def _chain(g: Graph, specs, y: float = 40):
    """specs = [(id, type, params)]; nodes are laid out left to right, and output 0 of each node is connected to input 0 of the next."""
    prev = None
    for i, (nid, t, p) in enumerate(specs):
        g.add_node(t, nid, p, (20 + _X * i, y))
        if prev:
            g.connect(prev, nid)
        prev = nid
    return g


def edges() -> Graph:
    return _chain(Graph(), [("src", "file", {"path": _sample("scene.png")}), ("gray", "cvtcolor", {"to": "gray"}),
                            ("blur", "blur", {}), ("edge", "canny", {})])


def color_cups() -> Graph:
    g = Graph()
    g.add_node("file", "src", {"path": _sample("cups.png")}, (20, 80))
    g.add_node("blur", "blur", {}, (20 + _X, 20))
    g.add_node("hsv", "hsv", {"h": [170, 10], "s": [120, 255], "v": [60, 255]}, (20 + _X * 2, 20))
    g.add_node("morph", "morph", {}, (20 + _X * 3, 20))
    g.add_node("contours", "cnt", {"min_area": 1500}, (20 + _X * 4, 80))
    for a, b in (("src", "blur"), ("blur", "hsv"), ("hsv", "morph")):
        g.connect(a, b)
    g.connect("morph", "cnt", 0)
    g.connect("src", "cnt", 1)
    return g


def color_spaces() -> Graph:
    """The same image goes into seven color filters. Every range below is what box sampling gives on the red cup (box x 88-132, y 98-142 of cups.png),
    so the comparison is "same sample, different color space": click each filter and see which cups it keeps.
    Measured on cups.png: RGB, CIELAB, CMYK keep only the red cup; HSV, HSL and OKLCH are looser in hue and also keep part or all of the purplish cup."""
    g = Graph()
    g.add_node("file", "src", {"path": _sample("cups.png")}, (20, 75))     # two rows of filters, so the canvas (wide and short) shows names at a readable size
    filters = (
        ("hsv", "hsv", {"h": [174, 6], "s": [200, 255], "v": [175, 244]}),
        ("hsl", "hslfilter", {"h": [337, 21], "s": [74, 99], "l": [36, 52]}),
        ("lab", "labfilter", {"l": [37, 52], "a": [51, 83], "b": [34, 69]}),
        ("oklch", "oklchfilter", {"l": [47, 62], "c": [18, 25], "h": [8, 47]}),
        ("rgb", "rgbfilter", {"r": [187, 232], "g": [0, 42], "b": [0, 42]}),
        ("cmyk", "cmykfilter", {"c": [0, 5], "m": [80, 100], "y": [81, 100], "k": [9, 27]}),
        ("dist", "colordist", {"hex": "#D21413", "tol": 4.5}),
    )
    for i, (nid, t, p) in enumerate(filters):
        g.add_node(t, nid, p, (20 + _X + _X * (i % 4), 20 + 140 * (i // 4)))
        g.connect("src", nid)
    return g


def yolo_zone() -> Graph:
    """Detection plus tracking, then count the boxes that enter the zone (the zone is edited in the parameters of the "zone count" node)."""
    g = _chain(Graph(), [("src", "file", {"path": _sample("bus.jpg")}), ("det", "yolo", {"track": True})])
    g.add_node("zonecount", "zone", {}, (20 + _X * 2, 40))
    g.connect("det", "zone", 0, 1)
    g.connect("src", "zone", 1)
    return g


def yolo_seg() -> Graph:
    return _chain(Graph(), [("src", "file", {"path": _sample("bus.jpg")}),
                            ("seg", "yolo", {"model": os.path.join(MODEL_DIR, "ultralytics", "yolov8n-seg.pt")})])


def open_vocab() -> Graph:
    return _chain(Graph(), [("src", "file", {"path": _sample("bus.jpg")}),
                            ("world", "yoloworld", {"classes": "bus, person, backpack"})])


def face_mesh() -> Graph:
    return _chain(Graph(), [("src", "file", {"path": _sample("zidane.jpg")}), ("face", "mp_facemesh", {})])


def hands() -> Graph:
    return _chain(Graph(), [("src", "file", {"path": _sample("victory.jpg")}), ("hand", "mp_gesture", {})])


def text_codes() -> Graph:
    """One image goes into OCR, QR and ArUco at once: shows "one output feeding several nodes"."""
    g = Graph()
    g.add_node("file", "src", {"path": _sample("scene.png")}, (20, 100))
    for i, (nid, t) in enumerate((("ocr", "ocr"), ("qr", "qr"), ("aruco", "aruco"))):
        g.add_node(t, nid, {}, (20 + _X, 20 + 150 * i))
        g.connect("src", nid)
    return g


def depth() -> Graph:
    return _chain(Graph(), [("src", "file", {"path": _sample("bus.jpg")}), ("depth", "hf_depth", {})])


def video_bgsub() -> Graph:
    """Video: background subtraction finds what moves, then contours box it."""
    g = Graph()
    g.add_node("file", "src", {"path": _sample("balls.mp4")}, (20, 100))
    g.add_node("bgsub", "bg", {}, (270, 20))
    g.add_node("morph", "morph", {}, (520, 20))
    g.add_node("contours", "cnt", {"min_area": 400}, (770, 100))
    g.connect("src", "bg"); g.connect("bg", "morph"); g.connect("morph", "cnt", 0); g.connect("src", "cnt", 1)
    return g


def video_flow() -> Graph:
    return _chain(Graph(), [("src", "file", {"path": _sample("balls.mp4")}), ("flow", "opticalflow", {})])


def video_color_balls() -> Graph:
    """Video: HSV keeps only the red ball and contours box its position. Select the HSV node and press "Sample" to pick another ball."""
    g = Graph()
    g.add_node("file", "src", {"path": _sample("balls.mp4")}, (20, 100))
    g.add_node("hsv", "hsv", {"h": [170, 10], "s": [120, 255], "v": [100, 255]}, (270, 20))
    g.add_node("morph", "morph", {}, (520, 20))
    g.add_node("contours", "cnt", {"min_area": 300}, (770, 100))
    g.connect("src", "hsv"); g.connect("hsv", "morph"); g.connect("morph", "cnt", 0); g.connect("src", "cnt", 1)
    return g


def video_yolo() -> Graph:
    """Your own video: the source path is left empty and a file dialog opens on load; YOLO detects and tracks frame by frame."""
    g = _chain(Graph(), [("src", "file", {"path": ""}), ("det", "yolo", {"track": True})])
    g.add_node("zonecount", "zone", {}, (20 + _X * 2, 40))
    g.connect("det", "zone", 0, 1)
    g.connect("src", "zone", 1)
    return g


def camera_yolo() -> Graph:
    return _chain(Graph(), [("src", "camera", {}), ("det", "yolo", {"track": True})])


TEMPLATES = [
    ("邊緣偵測（灰階 → 模糊 → Canny）", "最基本的傳統影像處理鏈", edges),
    ("色彩篩選杯子（HSV → 形態學 → 輪廓）", "紅色環繞的 HSV 範圍；選 HSV 節點後可框選取樣", color_cups),
    ("色彩空間比較（同一個紅杯，七種篩選）", "HSV、HSL、CIELAB、OKLCH、RGB、CMYK 與色差篩選都用同一塊紅杯取樣；點各個節點比較選到哪些杯子", color_spaces),
    ("物件偵測、追蹤、區域計數（YOLO）","公車與人物；框的 label 帶追蹤編號", yolo_zone),
    ("實例分割（YOLO-seg）", "每個物件一個遮罩", yolo_seg),
    ("開放詞彙偵測（YOLO-World）", "用英文文字描述要找什麼，不用重新訓練", open_vocab),
    ("人臉網格（MediaPipe）", "478 個臉部特徵點", face_mesh),
    ("手部與手勢（MediaPipe）", "21 個手部關鍵點與手勢名稱", hands),
    ("文字、QR、ArUco（一對多）", "同一張圖同時送進三個讀取節點", text_codes),
    ("單張影像深度估計（Depth Anything）", "輸出深度圖", depth),
    ("影片：背景相減找移動物體", "內建合成影片；會動的球被框出來，不需要任何功能包", video_bgsub),
    ("影片：光流", "內建合成影片；看每個點往哪個方向動", video_flow),
    ("影片：HSV 色彩追蹤彈跳的球", "只留紅球並框出位置；選 HSV 節點可取樣換成別顆球", video_color_balls),
    ("影片：選自己的影片做 YOLO 追蹤", "載入時跳出選檔視窗；需要 Ultralytics 功能包與 YOLO 模型", video_yolo),
    ("相機即時偵測與追蹤（YOLO）", "需要相機；按「執行流程」開始", camera_yolo),
]


def build(i: int) -> Graph:
    return TEMPLATES[i][2]()
