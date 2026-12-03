"""Shared start-up work: the GUI, batch runs and the self-check all call init() first.

    1. Add the pack install location (data/plugins/site-packages) to the import path so packages the user installed can be found
    2. Apply the node-name display mode chosen last time
    3. Load the custom nodes the user put in data/plugins/modules (failures are only recorded and never stop start-up)
Returns the number of custom module files that failed to load so the UI can tell the user.
"""
import locale
import os

from .core import appdata, i18n
from .core import node as node_mod
from .plugins import modules


def system_language() -> str:
    """Pick the default from the operating-system UI language: Chinese systems get Chinese, everything else English."""
    try:
        if os.name == "nt":
            import ctypes
            lid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            return "zh" if (lid & 0x3FF) == 0x04 else "en"          # 0x04 = LANG_CHINESE (both Simplified and Traditional)
        loc = (locale.getlocale()[0] or os.environ.get("LANG", "")).lower()
        return "zh" if loc.startswith("zh") else "en"
    except Exception:  # noqa: BLE001  if detection fails, use English (the international default)
        return "en"


def resolve_language() -> str:
    """Priority: environment variable SEELAB_LANG > the lang setting > the system language."""
    for v in (os.environ.get("SEELAB_LANG"), appdata.get("lang")):
        if v in i18n.SUPPORTED:
            return v
    return system_language()


def init() -> int:
    # Ultralytics would otherwise run "pip install" by itself when a dependency is missing; that has replaced the user's PyTorch before and cannot work inside the exe.
    # Missing packages are reported by the node instead and installed from the Extension Center.
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    # Privacy: nothing should leave the computer except the downloads the user starts in the Extension Center, and no library should write into the user's profile.
    # Hugging Face stops reporting library versions (DO_NOT_TRACK is the cross-tool convention); Ultralytics' analytics are switched off in nodes/dnn.py.
    # The settings and caches of those libraries live in the SeeLab data folder, so deleting that folder removes every trace. A value the user set already wins.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("YOLO_CONFIG_DIR", appdata.sub("ultralytics"))
    os.environ.setdefault("TORCH_HOME", appdata.sub("torch"))
    os.environ.setdefault("PIP_CACHE_DIR", appdata.sub("pip-cache"))        # the pip run started by the Extension Center would otherwise cache wheels in the user's profile
    modules.activate_site_packages()
    i18n.load_translations()
    lang = resolve_language()
    i18n.set_lang(lang)
    mode = appdata.get("name_mode")
    node_mod.NAME_MODE = mode if mode in ("zh", "en", "both") else lang       # If nothing was set explicitly, node names follow the UI language
    modules.load_user_modules()
    return len(modules.last_errors)
