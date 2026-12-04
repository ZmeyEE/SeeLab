"""List of downloadable items: feature packs (pip), model files, sample assets. Single source of truth: the Extension Center, tools/fetch_models.py
and the hint shown when a node is missing a package all read it.

Why split "built-in core" from "plugins": the exe holds only the UI, OpenCV, numpy and similar core pieces (about a hundred MB);
PyTorch, MediaPipe, OCR and the like, hundreds of MB to several GB, are downloaded only when needed, so packaging and distribution stay light.

Item kinds:
    pack   feature pack: installed with pip into data/plugins/site-packages. The pip field is a list of "stages", each (package list, index URL);
           always --no-deps --only-binary=:all:, so every dependency must be listed (the list comes from an environment that really works, versions pinned for reproducibility).
           numpy, OpenCV, Pillow and PyQt6 are built-in core and are not installed again.
    model  model file: files = [(URL list, path relative to the model folder)], URLs are tried in order (official release tags may change); hf = Hugging Face repo
    asset  sample asset: same as model, placed in model folder/samples

The source URL is the official release page; the download URLs (files / pip) are official locations too:
    MediaPipe models at storage.googleapis.com/mediapipe-models, YuNet in opencv/opencv_zoo,
    YOLO weights at github.com/ultralytics/assets/releases, HF models at huggingface.co, packages at pypi.org.
"""
import importlib.metadata
import importlib.util
import os
from dataclasses import dataclass, field

from ..core import appdata
from ..core.i18n import T


@dataclass(frozen=True)
class Item:
    id: str
    title: str
    kind: str                                  # "pack" | "model" | "asset"
    desc: str
    size: str                                  # Rough size for people, for example "about 80 MB"
    source: str                                # Official source page (opened by the "Website" button)
    license: str = ""
    provides: tuple = ()                       # pack: module name importable after install; used to decide whether it is installed and which node is missing it
    dist: str = ""                             # pack: main package used to compare versions (for example "torch")
    local_tag: str = ""                        # pack: local version tag the version string must contain (tells +cpu from +cu121); empty = no check
    pip: tuple = ()                            # pack: ((package list, index URL), ...)
    files: tuple = ()                          # model / asset: ((URL tuple, relative path), ...)
    hf: tuple = ()                             # model: Hugging Face repo id
    post: str = ""                             # Extra step after the download finishes ("assemble_clip")
    needs_any: tuple = ()                      # One of these packs must be installed first (for example torch-cpu or torch-cuda)
    exclusive: tuple = ()                      # Packs that cannot coexist with this one (CPU and GPU builds of PyTorch)
    nodes: tuple = field(default=())           # Description text: which nodes (TYPE) get enabled


# ---- Shared dependencies (versions pinned, taken from an environment that was actually tested) ----
_MPL = ["contourpy==1.3.3", "cycler==0.12.1", "fonttools==4.62.0", "kiwisolver==1.5.0", "matplotlib==3.10.8",
        "pyparsing==3.3.2", "python-dateutil==2.9.0.post0", "six==1.17.0", "packaging==26.0"]
_HTTP = ["certifi==2026.2.25", "charset-normalizer==3.4.5", "idna==3.20", "urllib3==2.6.3", "requests==2.32.5"]
_COMMON = ["colorama==0.4.6", "pyyaml==6.0.2", "tqdm==4.70.1"]
_SCIPY = ["scipy==1.17.1"]
_TORCH_DEPS = ["filelock==4.3.2", "fsspec==2026.9.0", "jinja2==3.1.6", "markupsafe==3.0.4", "mpmath==1.3.0",
               "networkx==3.7", "sympy==1.14.0", "typing-extensions==4.16.0"]

_MP = "https://storage.googleapis.com/mediapipe-models"
_UL = "https://github.com/ultralytics/assets/releases/download"
_ULTRA_TAGS = ("v8.3.0", "v8.2.0", "v8.1.0", "v0.0.0")


def _ultra(name: str) -> tuple:
    return tuple(f"{_UL}/{t}/{name}" for t in _ULTRA_TAGS)


def _mp(name: str, path: str) -> tuple:
    return ((f"{_MP}/{path}",), f"mediapipe/{name}")


ITEMS: tuple[Item, ...] = (
    # ======== Feature packs ========
    Item("mediapipe", "MediaPipe（手、臉、姿態、分割）", "pack", "Google MediaPipe Tasks：手部關鍵點、手勢、人臉網格、人體姿態、物件偵測、影像分類與分割",
         "約 90 MB", "https://ai.google.dev/edge/mediapipe/solutions/guide", "Apache-2.0", ("mediapipe",), "mediapipe",
         pip=((["absl-py==2.5.1", "flatbuffers==25.12.19", "cffi==2.0.0", "pycparser==3.0", "sounddevice==0.5.6", *_MPL,
                "mediapipe==1.2.3"], ""),),
         nodes=("mp_hands", "mp_gesture", "mp_facemesh", "mp_facedetect", "mp_pose", "mp_object", "mp_classify", "mp_segment")),
    Item("ocr", "RapidOCR 文字辨識", "pack", "中英文文字辨識（ONNX Runtime，不需要 PyTorch）",
         "約 50 MB", "https://github.com/RapidAI/RapidOCR", "Apache-2.0", ("rapidocr_onnxruntime", "onnxruntime"), "rapidocr-onnxruntime",
         pip=((["flatbuffers==25.12.19", "onnxruntime==1.31.1", "protobuf==7.36.2", "pyclipper==1.4.0", "shapely==2.1.2",
                "six==1.17.0", *_COMMON, "rapidocr-onnxruntime==1.4.4"], ""),),
         nodes=("ocr",)),
    Item("zxing", "ZXing 條碼讀取", "pack", "讀 QR、EAN、Code128、DataMatrix 等一維與二維條碼", "約 1 MB",
         "https://github.com/zxing-cpp/zxing-cpp", "Apache-2.0", ("zxingcpp",), "zxing-cpp",
         pip=((["zxing-cpp==3.2.0.post1"], ""),), nodes=("zxing",)),
    Item("skimage", "scikit-image 與感知雜湊", "pack", "SLIC 超像素、Felzenszwalb 分割、LBP 紋理、Frangi 脊線、HOG 視覺化、影像雜湊",
         "約 70 MB", "https://scikit-image.org/", "BSD-3-Clause", ("skimage", "imagehash", "scipy"), "scikit-image",
         pip=((["packaging==26.0", "networkx==3.7", "lazy-loader==0.6", "imageio==2.38.2", "tifffile==2026.11.26",
                "pywavelets==1.10.0", *_SCIPY, "scikit-image==0.26.0", "imagehash==4.3.2"], ""),),
         nodes=("slic", "felzenszwalb", "lbp", "frangi", "hogviz", "imagehash")),
    Item("tracking", "追蹤與計數（supervision、trackers）", "pack", "ByteTrack／SORT／OC-SORT 多目標追蹤、區域計數、過線計數",
         "約 90 MB", "https://github.com/roboflow/supervision", "MIT／Apache-2.0", ("supervision", "trackers"), "supervision",
         pip=((["av==19.0.2", "defusedxml==0.7.1", "docstring-parser==0.18.0", "jsonargparse==4.53.0", "markdown-it-py==4.0.0",
                "mdurl==0.1.2", "pydeprecate==0.15.0", "pygments==2.19.2", "rich==14.3.3", *_HTTP, *_COMMON, *_MPL, *_SCIPY,
                "supervision==0.32.3", "trackers==2.7.1"], ""),),
         nodes=("trackboxes", "zonecount", "linecross")),
    Item("torch-cpu", "PyTorch（CPU 版）", "pack", "深度學習框架，YOLO、Transformers 都要它；沒有 NVIDIA 顯卡選這個",
         "約 200 MB", "https://pytorch.org/get-started/locally/", "BSD-3-Clause", ("torch", "torchvision"), "torch", "+cpu",
         pip=((_TORCH_DEPS, ""), (["torch==2.5.1+cpu", "torchvision==0.20.1+cpu"], "https://download.pytorch.org/whl/cpu")),
         exclusive=("torch-cuda",)),
    Item("torch-cuda", "PyTorch（NVIDIA GPU，CUDA 12.1）", "pack", "同上，用 NVIDIA 顯卡加速，速度快很多；下載量大", "約 2.5 GB",
         "https://pytorch.org/get-started/locally/", "BSD-3-Clause", ("torch", "torchvision"), "torch", "+cu121",
         pip=((_TORCH_DEPS, ""), (["torch==2.5.1+cu121", "torchvision==0.20.1+cu121"], "https://download.pytorch.org/whl/cu121")),
         exclusive=("torch-cpu",)),
    Item("ultralytics", "Ultralytics（YOLO、RT-DETR、SAM、YOLO-World）", "pack",
         "YOLO 偵測／分割／姿態／分類／旋轉框／追蹤、RT-DETR、SAM 2、FastSAM、YOLO-World；需要 PyTorch",
         "約 120 MB", "https://github.com/ultralytics/ultralytics", "AGPL-3.0（散布含它的軟體要遵守）", ("ultralytics",), "ultralytics",
         pip=((["anyio==4.13.0", "h11==0.16.0", "httpcore==1.0.9", "httpx==0.28.1", "nvidia-ml-py==13.615.71", "polars==1.38.1",
                "polars-runtime-32==1.38.1", "psutil==7.2.2", *_HTTP, *_COMMON, *_MPL, *_SCIPY, "ultralytics-thop==2.2.5",
                "ultralytics-platform==0.1.127", "ultralytics==8.4.225",
                "ftfy==6.3.1", "wcwidth==0.9.5", "regex==2026.11.30"], ""),),
         post="ultralytics_clip",           # YOLO-World needs Ultralytics' fork of CLIP, which has no wheel: it is unpacked from the pinned GitHub source archive
         needs_any=("torch-cpu", "torch-cuda"), nodes=("yolo", "yoloworld", "sam")),
    Item("transformers", "Hugging Face Transformers", "pack", "DETR 偵測、OWL-ViT 開放詞彙、Depth Anything 深度、SegFormer 分割、CLIP 零樣本分類；需要 PyTorch",
         "約 80 MB", "https://github.com/huggingface/transformers", "Apache-2.0", ("transformers", "timm", "huggingface_hub"), "transformers",
         pip=((["huggingface-hub==0.36.2", "tokenizers==0.22.2", "safetensors==0.8.0", "regex==2026.11.30", "timm==1.0.31",
                "packaging==26.0", *_HTTP, *_COMMON, "transformers==4.57.6"], ""),),
         needs_any=("torch-cpu", "torch-cuda"), nodes=("hf_detect", "hf_owl", "hf_depth", "hf_segment", "hf_clip")),

    # ======== Model files ========
    Item("m-mediapipe", "MediaPipe 模型（9 個）", "model", "手、手勢、人臉網格、人臉偵測、姿態、物件、分類、分割與互動分割的模型",
         "約 55 MB", "https://ai.google.dev/edge/mediapipe/solutions/vision", "Apache-2.0",
         files=(_mp("hand_landmarker.task", "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"),
                _mp("pose_landmarker_lite.task", "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
                _mp("face_landmarker.task", "face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
                _mp("blaze_face_short_range.tflite", "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"),
                _mp("gesture_recognizer.task", "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"),
                _mp("efficientdet_lite0.tflite", "object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"),
                _mp("efficientnet_lite0.tflite", "image_classifier/efficientnet_lite0/float32/1/efficientnet_lite0.tflite"),
                _mp("deeplab_v3.tflite", "image_segmenter/deeplab_v3/float32/1/deeplab_v3.tflite"),
                _mp("magic_touch.tflite", "interactive_segmenter/magic_touch/float32/1/magic_touch.tflite")),
         nodes=("mp_hands", "mp_gesture", "mp_facemesh", "mp_facedetect", "mp_pose", "mp_object", "mp_classify", "mp_segment")),
    Item("m-yunet", "YuNet 人臉偵測", "model", "輕量人臉偵測與五個臉部關鍵點（OpenCV 內建 DNN 直接跑）", "約 0.2 MB",
         "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet", "MIT",
         files=((("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",),
                 "opencv_zoo/face_detection_yunet_2023mar.onnx"),), nodes=("yunet",)),
    Item("m-yolov8n", "YOLOv8n 偵測", "model", "最小的 YOLOv8 偵測模型，COCO 80 類", "約 6 MB",
         "https://github.com/ultralytics/assets/releases", "AGPL-3.0", files=((_ultra("yolov8n.pt"), "ultralytics/yolov8n.pt"),), nodes=("yolo",)),
    Item("m-yolov8n-seg", "YOLOv8n 實例分割", "model", "每個物件一個遮罩", "約 7 MB", "https://github.com/ultralytics/assets/releases",
         "AGPL-3.0", files=((_ultra("yolov8n-seg.pt"), "ultralytics/yolov8n-seg.pt"),), nodes=("yolo",)),
    Item("m-yolov8n-pose", "YOLOv8n 人體姿態", "model", "17 個人體關鍵點", "約 7 MB", "https://github.com/ultralytics/assets/releases",
         "AGPL-3.0", files=((_ultra("yolov8n-pose.pt"), "ultralytics/yolov8n-pose.pt"),), nodes=("yolo",)),
    Item("m-yolov8n-cls", "YOLOv8n 影像分類", "model", "ImageNet 1000 類分類", "約 6 MB", "https://github.com/ultralytics/assets/releases",
         "AGPL-3.0", files=((_ultra("yolov8n-cls.pt"), "ultralytics/yolov8n-cls.pt"),), nodes=("yolo",)),
    Item("m-yolov8n-obb", "YOLOv8n 旋轉框", "model", "航拍影像的旋轉框偵測（DOTA 類別）", "約 7 MB", "https://github.com/ultralytics/assets/releases",
         "AGPL-3.0", files=((_ultra("yolov8n-obb.pt"), "ultralytics/yolov8n-obb.pt"),), nodes=("yolo",)),
    Item("m-rtdetr", "RT-DETR-L 偵測", "model", "Transformer 架構的即時偵測", "約 67 MB", "https://github.com/ultralytics/assets/releases",
         "AGPL-3.0", files=((_ultra("rtdetr-l.pt"), "ultralytics/rtdetr-l.pt"),), nodes=("yolo",)),
    Item("m-sam2", "SAM 2 tiny", "model", "Segment Anything 2 最小版，框選或點選就切出物件", "約 78 MB", "https://github.com/ultralytics/assets/releases",
         "Apache-2.0", files=((_ultra("sam2_t.pt"), "ultralytics/sam2_t.pt"),), nodes=("sam",)),
    Item("m-fastsam", "FastSAM-s", "model", "快速版 Segment Anything", "約 24 MB", "https://github.com/ultralytics/assets/releases",
         "AGPL-3.0", files=((_ultra("FastSAM-s.pt"), "ultralytics/FastSAM-s.pt"),), nodes=("sam",)),
    Item("m-yoloworld", "YOLOv8s-World 開放詞彙", "model", "用英文文字描述要找什麼，不用重新訓練", "約 26 MB", "https://github.com/ultralytics/assets/releases",
         "AGPL-3.0", files=((_ultra("yolov8s-worldv2.pt"), "ultralytics/yolov8s-worldv2.pt"),), nodes=("yoloworld",)),
    Item("m-detr", "DETR ResNet-50", "model", "Facebook 的 Transformer 物件偵測", "約 160 MB", "https://huggingface.co/facebook/detr-resnet-50",
         "Apache-2.0", hf=("facebook/detr-resnet-50",), needs_any=("transformers",), nodes=("hf_detect",)),
    Item("m-owlvit", "OWL-ViT", "model", "開放詞彙物件偵測", "約 600 MB", "https://huggingface.co/google/owlvit-base-patch32",
         "Apache-2.0", hf=("google/owlvit-base-patch32",), needs_any=("transformers",), nodes=("hf_owl",)),
    Item("m-depth", "Depth Anything V2 Small", "model", "單張影像深度估計", "約 100 MB",
         "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf", "Apache-2.0",
         hf=("depth-anything/Depth-Anything-V2-Small-hf",), needs_any=("transformers",), nodes=("hf_depth",)),
    Item("m-segformer", "SegFormer-B0（ADE20K）", "model", "語意分割 150 類", "約 15 MB",
         "https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512", "NVIDIA 授權（非商用為主）",
         hf=("nvidia/segformer-b0-finetuned-ade-512-512",), needs_any=("transformers",), nodes=("hf_segment",)),
    Item("m-clip", "CLIP ViT-B/32", "model", "零樣本影像分類（用文字描述分類）", "約 600 MB", "https://huggingface.co/openai/clip-vit-base-patch32",
         "MIT", hf=("openai/clip-vit-base-patch32",), post="assemble_clip", needs_any=("transformers",), nodes=("hf_clip",)),

    # ======== Sample assets ========
    Item("a-photos", "範例照片（公車、足球員）", "asset", "「範例」選單的偵測、追蹤範例用的兩張照片（Ultralytics 官方範例圖）", "約 0.2 MB",
         "https://github.com/ultralytics/ultralytics", "AGPL-3.0（Ultralytics 範例圖）",
         files=((("https://ultralytics.com/images/bus.jpg",), "samples/bus.jpg"),
                (("https://ultralytics.com/images/zidane.jpg",), "samples/zidane.jpg"))),
    Item("a-hands", "範例手勢圖（3 張）", "asset", "手勢辨識範例用的 MediaPipe 官方範例圖", "約 0.1 MB",
         "https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer", "Apache-2.0",
         files=tuple(((f"https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/{n}.jpg",), f"samples/{n}.jpg")
                     for n in ("thumbs_up", "victory", "pointing_up"))),
)
BY_ID = {i.id: i for i in ITEMS}


# ---------- State detection ----------
def model_root() -> str:
    return appdata.model_dir()


def file_paths(item: Item) -> list[str]:
    return [os.path.join(model_root(), rel) for _, rel in item.files]


def hf_cached(repo: str) -> bool:
    return os.path.isdir(os.path.join(model_root(), "hf", "hub", "models--" + repo.replace("/", "--"), "snapshots"))


def pack_installed(item: Item) -> bool:
    """Whether a feature pack is usable: every provides module can be found; an item with local_tag (+cpu / +cu121 of PyTorch) must also match the version tag."""
    if any(importlib.util.find_spec(m) is None for m in item.provides):
        return False
    if item.local_tag and item.dist:
        try:
            return item.local_tag in importlib.metadata.version(item.dist)
        except importlib.metadata.PackageNotFoundError:
            return False
    return True


def installed(item: Item) -> bool:
    if item.kind == "pack":
        return pack_installed(item)
    if item.hf:
        ok = all(hf_cached(r) for r in item.hf)
        return ok and (not item.post or os.path.isdir(os.path.join(model_root(), "local", "clip-vit-base-patch32")))
    return all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in file_paths(item))


def missing_needs(item: Item) -> list[str]:
    """Which prerequisite packs are still missing (needs_any means "any one of them will do"); returns the pack ids to suggest."""
    if item.needs_any and not any(installed(BY_ID[i]) for i in item.needs_any):
        return list(item.needs_any)
    return []


def pack_for_module(name: str) -> Item | None:
    """Which pack provides this module (used to tell the user what to install when a node lacks a package). When torch has two builds, the CPU build is returned."""
    root = name.split(".")[0]
    for i in ITEMS:
        if i.kind == "pack" and root in i.provides:
            return i
    return None


def hint_for_module(name: str) -> str:
    p = pack_for_module(name)
    return T("缺少功能包「{0}」，請到上方「擴充中心」分頁安裝", T(p.title)) if p else ""


def plan_install_all() -> tuple[list[Item], list[tuple[Item, str]]]:
    """What "install / download everything" would do: (items to install in a safe order, [(item skipped, reason)]).
    Items that are already installed are left out. Packs that cannot live together (the CPU and the GPU build of PyTorch) are not both chosen: the first
    in the list (the CPU build) wins, unless the other one is already installed. The catalog order puts packs before models and a pack before the packs and models
    that need it, so that order is kept: nothing is ever installed before what it needs."""
    chosen: list[Item] = []
    skipped: list[tuple[Item, str]] = []
    ids: set[str] = set()
    for it in ITEMS:
        if installed(it):
            continue
        rival = next((o for o in it.exclusive if installed(BY_ID[o]) or o in ids), None)
        if rival is not None:
            skipped.append((it, T("和「{0}」不能並存，不重複安裝", T(BY_ID[rival].title))))
            continue
        chosen.append(it)
        ids.add(it.id)
    return chosen, skipped

