"""Parameter declarations (Param).

Why: each node declares its adjustable parameters as a list of Param; the UI (property_panel) builds its controls from the declaration,
and saving / loading also goes through the same declaration, so nodes do not each write their own UI and serialization.

kind and the value type:
    int / float : number, limited by min / max / step
    bool        : checkbox
    choice      : pick one of choices (string)
    range       : [lower, upper] two integers; with wrap=True lower > upper is allowed and means wrap-around (red in hue)
    path        : file path string (picked with a "Choose file..." dialog in the UI, not typed)
    folder      : folder path string (picked with a "Choose folder..." dialog in the UI)
    camera      : camera index (integer); the UI shows a drop-down with camera names
    text        : single-line text (for example a custom convolution kernel or text to display)
    blob        : embedded data (base64 string, for example a template image cut out by drawing a box); the UI shows only a summary and offers no editing

This file does not depend on Qt, so tests need not start the UI.
"""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Param:
    key: str                 # Name used in code and in saved files
    label: str               # Name shown in the UI (Chinese source text, translated at display time)
    kind: str
    default: Any
    min: float = 0
    max: float = 100
    step: float = 1
    choices: tuple = ()
    odd: bool = False        # int only: force an odd value (OpenCV kernel sizes require it)
    wrap: bool = False       # range only: allow lower > upper (wrap-around)
    enabled_if: str = ""     # key of a bool parameter that switches this one on; a leading "!" means "on while that one is off". Only greys the control out, the value is kept


def is_enabled(p: Param, params: dict) -> bool:
    """Whether p's control should be usable given the node's current values (always True without enabled_if)."""
    if not p.enabled_if:
        return True
    neg = p.enabled_if.startswith("!")
    return bool(params.get(p.enabled_if.lstrip("!"))) != neg


def normalize(p: Param, value: Any) -> Any:
    """Turn a value entered by the user into a valid value.

    Input: the parameter declaration p and the raw value; output: a valid value.
    Why it lives here: the UI, file loading and program calls all go through the same check, so an invalid value (for example an even kernel size) is never stored.
    An invalid choice raises ValueError; numbers are clamped into range.
    """
    k = p.kind
    if k in ("int", "camera"):
        v = int(round(float(value)))
        v = max(int(p.min), min(int(p.max), v))
        if p.odd and v % 2 == 0:
            v = v + 1 if v + 1 <= p.max else v - 1
        return v
    if k == "float":
        return max(p.min, min(p.max, float(value)))
    if k == "bool":
        return bool(value)
    if k == "choice":
        if value not in p.choices:
            raise ValueError(f"{p.label} 的值 {value!r} 不在 {p.choices} 內")
        return value
    if k == "range":
        lo, hi = (max(int(p.min), min(int(p.max), int(round(float(x))))) for x in value)
        if not p.wrap and lo > hi:
            lo, hi = hi, lo
        return [lo, hi]
    if k in ("path", "folder", "text", "blob"):
        return str(value)
    raise ValueError(f"未知的參數種類：{k}")


def default_value(p: Param) -> Any:
    """Return a copy of the default value (a range is a list and must be copied so that nodes do not share one list)."""
    return list(p.default) if p.kind == "range" else p.default
