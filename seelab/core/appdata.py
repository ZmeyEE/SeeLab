"""Application data folder and user settings.

Why: the software is open source, so no one's disk path may be hard-coded in the program. Everything that grows
(models, plugins, autosaves, sample assets, settings) lives in one folder whose location can be changed:

    app_home()     Default: data/ next to the exe for the exe build, data/ in the project folder when run from source.
                   The environment variable SEELAB_HOME can point elsewhere (for example another drive).
    Subfolders     models/ (models; can also be moved in the settings), plugins/site-packages (packs), plugins/modules (custom module .py files),
                   plugins/fragments (flow fragments saved as modules), autosave/, samples/, settings.json

settings.json is a plain JSON dictionary; see DEFAULTS for the keys. A read or write failure never crashes the program (defaults are used).
This file has no Qt dependency.
"""
import json
import os
import sys

DEFAULTS = {
    "model_dir": "",            # Empty string = app_home()/models; can also be overridden by the SEELAB_MODEL_DIR environment variable
    "lang": "",                 # UI language: zh / en; empty = first start, decided from the system language
    "name_mode": "",            # Node name display: zh / en / both; empty = follow the UI language
    "recent_files": [],         # Recently opened projects (at most 10)
    "last_dir": "",             # The folder of the last file chosen; the next file dialog starts there
    "selbar_place": {},         # Where the quick-action bar sits: {"edge": left/right/top/bottom, "pos": 0..1 along that edge}; empty = left edge, centered
    "favorites": [],            # Starred nodes, shown first in the library and the quick-add search: node TYPE strings or "fragment:<file name>"
    "window_geometry": "",      # Size, position and maximized state of the main window (base64 of QMainWindow.saveGeometry)
    "panel_windows": {},        # {"floats": {panel: {geo, max, shown}}, "groups": [{members, max}]}: panels floating alone and panels bound in one window
    "dock_layout": "",          # Arrangement of the dockable panels (base64 of QMainWindow.saveState). A new key on purpose: 0.2.2 and older could save floating group windows, which crash Qt when restored           # Arrangement of the dockable panels (base64 of QMainWindow.saveState); empty = default layout
}


def app_home() -> str:
    env = os.environ.get("SEELAB_HOME")
    if env:
        return os.path.abspath(env)
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else \
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "data")


def sub(*parts: str, create: bool = False) -> str:
    p = os.path.join(app_home(), *parts)
    if create:
        os.makedirs(p, exist_ok=True)
    return p


def settings_path() -> str:
    return os.path.join(app_home(), "settings.json")


_cache: dict | None = None


def load() -> dict:
    global _cache
    if _cache is None:
        data = {}
        try:
            with open(settings_path(), encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            pass
        _cache = {**DEFAULTS, **data}
    return _cache


def get(key: str):
    return load().get(key, DEFAULTS.get(key))


def set(key: str, value) -> None:       # noqa: A001  Sharing the name with the builtin set is deliberate: settings.set(...) reads better than put
    load()[key] = value
    save()


def save() -> bool:
    try:
        os.makedirs(app_home(), exist_ok=True)
        with open(settings_path(), "w", encoding="utf-8") as f:
            json.dump(load(), f, ensure_ascii=False, indent=2)
        return True
    except OSError:
        return False


def reload() -> None:
    """Drop the cache and read the settings again (for tests, or after SEELAB_HOME changed)."""
    global _cache
    _cache = None


def model_dir() -> str:
    return os.environ.get("SEELAB_MODEL_DIR") or get("model_dir") or sub("models")


def add_recent(path: str) -> None:
    rec = [p for p in get("recent_files") if p != path]
    set("recent_files", ([path] + rec)[:10])
