"""Hugging Face Transformers nodes: connect the many vision models on the Hub through the pipeline interface.

    HfDetectNode      object detection (DETR by default)
    HfOwlNode         open-vocabulary detection (OWL-ViT): describe what to find in text, no training
    HfDepthNode       single-image depth estimation (Depth Anything V2 Small by default)
    HfSegmentNode     semantic segmentation (SegFormer by default, 150 ADE20K scene classes)
    HfClipNode        zero-shot classification (CLIP): give a list of candidate descriptions and pick the best match
The model field takes a Hub repo id (for example facebook/detr-resnet-50) or a local folder. The cache location is set by core/paths.py;
the Extension Center can download the default models in advance, and a model that was never downloaded is fetched over the network the first time it is used.
shortcut: the pipeline processes one image at a time, no batching or streaming; torch and transformers versions must be compatible (transformers 5 needs torch 2.6,
the tested environment has torch 2.5.1, so transformers 4.57.6 is pinned).
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from ..paths import default_model  # noqa: F401  importing paths also sets HF_HOME
from .util import bgr, draw_boxes, label_color, put_text_unicode
from ..i18n import T

_PIPES: dict[tuple, object] = {}


def _pipe(task: str, model: str, device: str, **kw):
    """Cache pipelines by (task, model, device); loading a model takes seconds and must not be repeated for every frame."""
    key = (task, model, device)
    if key not in _PIPES:
        import torch
        from transformers import pipeline
        dev = 0 if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else -1
        _PIPES[key] = pipeline(task, model=model, device=dev, **kw)
    return _PIPES[key]


def _pil(img):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(bgr(img), cv2.COLOR_BGR2RGB))


def _labels(text: str) -> list[str]:
    ls = [t.strip() for t in text.replace("，", ",").split(",") if t.strip()]
    if not ls:
        raise ValueError(T("請填候選描述，用逗號分隔，例如：a cat, a dog"))
    return ls


_DEVICE = Param("device", "裝置", "choice", "auto", choices=("auto", "cpu", "cuda"))


@register
class HfDetectNode(Node):
    TYPE = "hf_detect"
    REQUIRES = ('transformers', 'torch')
    TITLE = "Transformers 物件偵測（DETR）"
    CATEGORY = "深度學習"
    KEYWORDS = ("huggingface", "transformers", "detr", "object-detection", "偵測", "物件", "COCO")
    DESC = "Hugging Face 物件偵測 pipeline，預設 DETR ResNet-50（COCO 91 類）；可換成 Hub 上其他偵測模型"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "模型（Hub repo id 或本機資料夾）", "text", "facebook/detr-resnet-50"),
        Param("conf", "信心門檻", "float", 0.7, 0.05, 1.0, 0.05),
        _DEVICE,
    )

    def process(self, inputs):
        p = self.params
        kw = {"model_kwargs": {"use_pretrained_backbone": False}} if "detr" in p["model"].lower() else {}
        pipe = _pipe("object-detection", p["model"], p["device"], **kw)
        res = pipe(_pil(inputs[0]), threshold=p["conf"])
        boxes = [(int(r["box"]["xmin"]), int(r["box"]["ymin"]), int(r["box"]["xmax"] - r["box"]["xmin"]),
                  int(r["box"]["ymax"] - r["box"]["ymin"]), float(r["score"]), r["label"]) for r in res]
        self.info = {"count": len(boxes), "text": T("{0} 個", len(boxes))}
        return draw_boxes(inputs[0], boxes), boxes


@register
class HfOwlNode(Node):
    TYPE = "hf_owl"
    REQUIRES = ('transformers', 'torch')
    TITLE = "開放詞彙偵測（OWL-ViT）"
    CATEGORY = "深度學習"
    KEYWORDS = ("owl", "owlvit", "owlv2", "zero-shot", "open vocabulary", "grounding", "用文字找", "開放詞彙", "零樣本")
    DESC = "用英文文字描述想找的東西（例如 a cup, a red ball），不需要訓練；速度較慢"
    OUTPUTS = (("標註影像", "image"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "模型", "text", "google/owlvit-base-patch32"),
        Param("labels", "要找的東西（英文，逗號分隔）", "text", "a person, a cup, a laptop"),
        Param("conf", "信心門檻", "float", 0.1, 0.01, 1.0, 0.01),
        _DEVICE,
    )

    def process(self, inputs):
        p = self.params
        pipe = _pipe("zero-shot-object-detection", p["model"], p["device"])
        res = pipe(_pil(inputs[0]), candidate_labels=_labels(p["labels"]), threshold=p["conf"])
        boxes = [(int(r["box"]["xmin"]), int(r["box"]["ymin"]), int(r["box"]["xmax"] - r["box"]["xmin"]),
                  int(r["box"]["ymax"] - r["box"]["ymin"]), float(r["score"]), r["label"]) for r in res]
        self.info = {"count": len(boxes), "text": T("{0} 個", len(boxes))}
        return draw_boxes(inputs[0], boxes), boxes


@register
class HfDepthNode(Node):
    TYPE = "hf_depth"
    REQUIRES = ('transformers', 'torch')
    TITLE = "深度估計（Depth Anything V2）"
    CATEGORY = "深度學習"
    KEYWORDS = ("depth", "depth anything", "midas", "monocular", "深度", "遠近", "距離", "單眼深度")
    DESC = "單張影像估計每個像素的相對遠近（越亮越近）；輸出彩色深度圖與灰階深度圖"
    OUTPUTS = (("彩色深度", "image"), ("灰階深度", "image"))
    NEEDS_MODEL = True
    PARAMS = (Param("model", "模型", "text", "depth-anything/Depth-Anything-V2-Small-hf"), _DEVICE)

    def process(self, inputs):
        p = self.params
        img = bgr(inputs[0])
        d = np.array(_pipe("depth-estimation", p["model"], p["device"])(_pil(img))["depth"], dtype=np.float32)
        d = cv2.resize(d, (img.shape[1], img.shape[0]))
        g = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO), g


@register
class HfSegmentNode(Node):
    TYPE = "hf_segment"
    REQUIRES = ('transformers', 'torch')
    TITLE = "語意分割（SegFormer）"
    CATEGORY = "深度學習"
    KEYWORDS = ("segformer", "segmentation", "ade20k", "semantic", "分割", "場景", "語意", "天空", "道路")
    DESC = "把畫面每個像素分類（ADE20K 150 類：牆、地板、天空、人、車…）；輸出疊圖與每類區域的框"
    OUTPUTS = (("疊圖", "image"), ("框", "boxes"))
    NEEDS_MODEL = True
    PARAMS = (Param("model", "模型", "text", "nvidia/segformer-b0-finetuned-ade-512-512"), _DEVICE)

    def process(self, inputs):
        p = self.params
        img = bgr(inputs[0])
        out, boxes = img.copy(), []
        color = np.zeros_like(img)
        for seg in _pipe("image-segmentation", p["model"], p["device"])(_pil(img)):
            m = np.array(seg["mask"].resize((img.shape[1], img.shape[0]))) > 127
            if not m.any():
                continue
            color[m] = label_color(seg["label"])
            ys, xs = np.where(m)
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()), float(m.mean()), seg["label"]))
        out = cv2.addWeighted(out, 0.5, color, 0.5, 0)
        self.info = {"count": len(boxes), "text": "、".join(b[5] for b in boxes[:10])}
        return out, boxes


@register
class HfClipNode(Node):
    TYPE = "hf_clip"
    REQUIRES = ('transformers', 'torch')
    TITLE = "零樣本分類（CLIP）"
    CATEGORY = "深度學習"
    KEYWORDS = ("clip", "zero-shot", "classification", "openai", "分類", "這張圖是", "零樣本", "文字比對")
    DESC = "給一串英文描述，選出和整張圖最像的一句；不需訓練，隨時改描述就能分類"
    OUTPUTS = (("標註影像", "image"), ("最像的描述", "value"))
    NEEDS_MODEL = True
    PARAMS = (
        Param("model", "模型（預設為 tools/fetch_models.py 組好的本機資料夾）", "text", default_model("local", "clip-vit-base-patch32")),
        Param("labels", "候選描述（英文，逗號分隔）", "text", "a photo of a bus, a photo of a cat, a photo of a person"),
        _DEVICE,
    )

    def process(self, inputs):
        p = self.params
        res = _pipe("zero-shot-image-classification", p["model"], p["device"])(_pil(inputs[0]), candidate_labels=_labels(p["labels"]))
        out = bgr(inputs[0]).copy()
        for i, r in enumerate(res[:5]):
            out = put_text_unicode(out, f"{r['label']}  {r['score']:.2f}", (8, 6 + 26 * i), (0, 255, 255), 20)
        self.info = {"text": "\n".join(f"{r['label']}  {r['score']:.2f}" for r in res[:5])}
        return out, res[0]["label"]
