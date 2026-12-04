"""Node base class, data types and the registry.

Purpose: define what every node has in common. A node only computes "inputs -> outputs" and contains no Qt code, so it can be tested on its own without a window;
the UI generates itself from PARAMS, INPUTS and OUTPUTS in ui/.

Data types (port types, checked when connecting):
    image     numpy array. Color is 3-channel BGR, gray images and masks are single-channel uint8
    boxes     list of (x, y, w, h, score, label); score is a float, label a string (use 0.0 and "" when absent)
    points    numpy array of shape (N, 2), float32, one (x, y) per row
    contours  list of numpy arrays in OpenCV contour format (N, 1, 2) int32
    lines     list of (x1, y1, x2, y2)
    value     a number or a string
    any       input ports only: accepts any type

Data conventions (every node must follow them):
    1. A node must not modify its input in place (the same data may feed several nodes); copy first if you need to change it.
    2. Analysis results (counts, text, histograms...) go into self.info, which the UI reads and shows; info["text"] appears in the parameter panel.
    3. Stateful nodes (background models, trackers, the previous frame) clear their state in close(); Graph.close_all calls it when running stops.

To add a node: subclass Node, fill in TYPE / TITLE / CATEGORY / KEYWORDS / DESC / PARAMS / INPUTS / OUTPUTS,
implement process and add @register. Search and the toolbox pick it up automatically.
"""
from typing import Any

from .params import Param, normalize, default_value

IMG, BOXES, POINTS, CONTOURS, LINES, VALUE, ANY = "image", "boxes", "points", "contours", "lines", "value", "any"
TYPE_LABEL = {IMG: "影像", BOXES: "框", POINTS: "點", CONTOURS: "輪廓", LINES: "線", VALUE: "數值", ANY: "任意"}

NODE_TYPES: dict[str, type["Node"]] = {}

NAME_MODE = "zh"          # How node names are shown: "zh" Chinese, "en" English, "both" bilingual (switch in the View menu, stored in the settings)


def title_of(cls) -> str:
    """Display name of a node according to NAME_MODE; falls back to the Chinese name when there is no English one."""
    en = cls.TITLE_EN or cls.TITLE
    if NAME_MODE == "en":
        return en
    if NAME_MODE == "both" and cls.TITLE_EN and cls.TITLE_EN != cls.TITLE:
        return f"{cls.TITLE}  {cls.TITLE_EN}"
    return cls.TITLE


def compatible(out_type: str, in_type: str) -> bool:
    """Whether an output port type can be connected to an input port."""
    return in_type == ANY or out_type == in_type


def register(cls):
    """Class decorator: register a node class in NODE_TYPES; the toolbox, search and file loading all find classes through this table."""
    if cls.TYPE in NODE_TYPES:
        raise ValueError(f"節點類型重複登錄：{cls.TYPE}")
    NODE_TYPES[cls.TYPE] = cls
    return cls


class Node:
    TYPE = ""                         # Unique id used in saved files
    TITLE = ""                        # Chinese name shown in the UI
    TITLE_EN = ""                     # English name (filled from names_en.NAMES_EN; a custom module may set it directly on the class)
    CATEGORY = "其他"                 # Toolbox category
    KEYWORDS: tuple[str, ...] = ()    # Synonyms for search (Chinese and English, for example function names)
    DESC = ""                         # One-line description shown in tooltips and used by search
    PARAMS: tuple[Param, ...] = ()
    INPUTS: tuple[tuple[str, str], ...] = (("影像", IMG),)    # (port name, type); empty for source nodes
    OUTPUTS: tuple[tuple[str, str], ...] = (("影像", IMG),)
    REQUIRED = 1                      # The first N input ports must be connected, otherwise the node does not run
    SAMPLE = False                    # When True the node supports sampling by boxing in the preview; implement apply_sample
    SAMPLE_HINT = ""
    NEEDS_HARDWARE = False            # For tests: nodes that need a real camera are not run by the automatic tests
    NEEDS_MODEL = False               # For tests: nodes that need a model file the user has to provide
    REQUIRES: tuple[str, ...] = ()    # Extra Python packages needed (import names); the toolbox warns when missing and automatic tests skip the node

    def __init__(self, node_id: str, params: dict | None = None):
        self.id = node_id
        self.pos = (0.0, 0.0)          # Position on the canvas, saved with the project
        self.params: dict[str, Any] = {p.key: default_value(p) for p in self.PARAMS}
        self.info: dict[str, Any] = {}  # Analysis result after each process() call
        self.error = ""                 # Error message of the latest run; an empty string means OK
        self.bypass = False             # True = disabled: not run, the image passes through to downstream nodes (handled by Graph.run); used to compare with and without this step
        for k, v in (params or {}).items():
            self.set_param(k, v)

    def set_param(self, key: str, value: Any):
        """Set a parameter; it is checked and normalized per its declaration before being stored. An unknown key raises KeyError."""
        spec = next((p for p in self.PARAMS if p.key == key), None)
        if spec is None:
            raise KeyError(f"{self.TITLE} 沒有參數 {key!r}")
        self.params[key] = normalize(spec, value)

    def process(self, inputs: list):
        """Implemented by subclasses. inputs follow the order of INPUTS; ports that are not connected are None.
        With a single output return that value directly; with several outputs return a tuple as long as OUTPUTS.
        """
        raise NotImplementedError

    def apply_sample(self, frame, rect: tuple[int, int, int, int], mask=None):
        """Implemented by nodes with SAMPLE=True: the user boxed rect=(x0, y0, x1, y1) (inclusive) in the preview; frame is the first image this node received.
        mask is None for a plain box; when the target was painted it is a uint8 array of the frame's size (255 = target) and rect is its bounding box
        (see core/sampling.py: region() and crop_masked() give nodes what they need)."""
        raise NotImplementedError

    def close(self):
        """Release resources and state (camera, video, background model, tracker). Called when running stops or the node is deleted."""

    def to_dict(self) -> dict:
        d = {"id": self.id, "type": self.TYPE, "params": self.params, "pos": list(self.pos)}
        if self.bypass:                 # Written only when disabled, so old project files and old versions of the program are not affected
            d["bypass"] = True
        return d
