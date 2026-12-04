"""Pixel icons of custom modules, painted by the user in the icon editor (ui/icon_editor.py), the way LabVIEW lets you draw the icon of a VI.

Limits (on purpose, so that every icon reads at the size it is shown, 16 to 24 px, and files stay tiny):
    size     32 x 32 pixels, nothing else
    colors   16 fixed colors (PALETTE) plus transparent; a pixel is one character of the row string: "." transparent, "0".."9" and "a".."f" the colors
An icon is a list of 32 strings of 32 characters. It is stored as plugins/icons/<key>.icon.json, where key is the node type (custom module written in
code) or "fragment:<file name>" (flow fragment saved as a custom module), with ":" and other unsafe characters replaced. This file has no Qt dependency.
"""
import json
import os
import re

from ..core import appdata

SIZE = 32
PALETTE = ["#1f2430", "#6b7280", "#b8bdc7", "#ffffff", "#d64545", "#e8833a", "#e6b422", "#8bc34a",
           "#2e9e5b", "#2bb3b3", "#3b82d6", "#5b5bd6", "#9b59d0", "#e06fa8", "#8d5a3b", "#f2d4b0"]
_CHARS = "0123456789abcdef"
TRANSPARENT = "."


def color_of(ch: str) -> str | None:
    """The color (#rrggbb) a pixel character stands for; None for transparent or anything unknown."""
    i = _CHARS.find(ch) if len(ch) == 1 else -1
    return PALETTE[i] if i >= 0 else None


def blank() -> list[str]:
    return [TRANSPARENT * SIZE for _ in range(SIZE)]


def is_valid(rows) -> bool:
    ok = set(_CHARS) | {TRANSPARENT}
    return isinstance(rows, list) and len(rows) == SIZE and all(isinstance(r, str) and len(r) == SIZE and set(r) <= ok for r in rows)


def _path(key: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z_.\-\u4e00-\u9fff]+", "_", key).strip("_") or "icon"
    return os.path.join(appdata.sub("plugins", "icons", create=True), safe + ".icon.json")


def save(key: str, rows: list[str]) -> None:
    """Store the icon; an icon with no painted pixel at all is the same as no icon, so the file is removed."""
    if not is_valid(rows):
        raise ValueError("icon must be 32 rows of 32 characters from '.0123456789abcdef'")
    if all(set(r) == {TRANSPARENT} for r in rows):
        delete(key)
        return
    with open(_path(key), "w", encoding="utf-8") as f:
        json.dump({"size": SIZE, "rows": rows}, f, indent=0)


def load(key: str) -> list[str] | None:
    """The icon rows, or None when there is none (or the file is damaged)."""
    try:
        with open(_path(key), encoding="utf-8") as f:
            rows = json.load(f).get("rows")
    except (OSError, ValueError, AttributeError):
        return None
    return rows if is_valid(rows) else None


def delete(key: str) -> None:
    try:
        os.remove(_path(key))
    except OSError:
        pass
