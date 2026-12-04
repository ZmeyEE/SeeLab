"""Custom modules: let users add new techniques themselves.

Two ways:
    1. Write code (advanced): put a .py file in plugins/modules/ and write it like a built-in node (subclass Node, add @register).
       It is loaded automatically at startup, and "Extension Center -> Custom modules -> Reload" makes it take effect at once. A template is in NEW_MODULE_TEMPLATE.
    2. No code: select some nodes on the canvas and right-click "Save as custom module..."; the group (with parameters and connections) is saved as a fragment,
       which you can later pick from the "custom modules" category of the toolbox or from quick add to insert the whole group into a flow.

Load errors (syntax errors, missing packages, duplicate types) do not crash the program; they are recorded in last_errors for the UI to show.
shortcut: a custom .py runs in the same process with the same privileges as the main program, which means you trust the file; only use files you trust. Move it to a subprocess when isolation is needed.
"""
import importlib.util
import json
import os
import re
import sys
import time

from ..core import appdata
from ..core.node import NODE_TYPES
from ..core.i18n import T

_loaded: dict[str, list[str]] = {}          # File name -> node types that file registered; they must be unregistered before a reload
last_errors: dict[str, str] = {}            # File name -> load error message (files that loaded fine are not in it)

NEW_MODULE_TEMPLATE = '''"""Custom module: {title}

Put it under plugins/modules/; it is loaded automatically at startup (or press Reload in "Extension Center -> Custom modules").
For the full way of writing a node, see the built-in nodes in seelab/core/nodes/ of the project.
"""
import cv2

from seelab.core.node import Node, register
from seelab.core.params import Param


@register
class {cls}(Node):
    TYPE = "{type_id}"                  # Unique id used in saved files; must not collide with another node
    TITLE = "{title}"                   # Name shown in the UI
    TITLE_EN = "{title_en}"             # English name (used by people who search in English)
    CATEGORY = "自訂模組"                # Keep this value: it is the key of the "Custom modules" category in the toolbox
    KEYWORDS = ("custom",)              # Search synonyms; Chinese or English
    DESC = "One-line description of what this node does"
    PARAMS = (
        Param("strength", "Strength", "int", 5, 1, 31, 2, odd=True),     # The UI builds its controls from this declaration
    )
    # INPUTS / OUTPUTS default to "one image in, one image out"; for other types see the explanation at the top of seelab/core/node.py

    def process(self, inputs):
        img = inputs[0]                 # Never modify the input in place (the same data may be shared by several nodes); copy first if you must
        k = self.params["strength"]
        out = cv2.GaussianBlur(img, (k, k), 0)       # Replace this line with your own technique
        self.info = {{"text": f"Strength {{k}}"}}        # Shown in the parameter panel on the right
        return out
'''


def modules_dir() -> str:
    return appdata.sub("plugins", "modules", create=True)


def fragments_dir() -> str:
    return appdata.sub("plugins", "fragments", create=True)


def _unregister(fname: str):
    for t in _loaded.pop(fname, []):
        NODE_TYPES.pop(t, None)


def load_module_file(path: str) -> list[str]:
    """Load one .py file and return the node types it newly registered; raises an exception on failure (the caller records it)."""
    fname = os.path.basename(path)
    _unregister(fname)
    before = set(NODE_TYPES)
    spec = importlib.util.spec_from_file_location(f"seelab_user_{re.sub(r'\W', '_', fname)}", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        for t in set(NODE_TYPES) - before:         # Failed halfway: take back what was already registered so no incomplete node is left behind
            NODE_TYPES.pop(t, None)
        raise
    new = sorted(set(NODE_TYPES) - before)
    _loaded[fname] = new
    return new


def load_user_modules() -> dict[str, list[str]]:
    """Load every .py in a folder (names starting with _ are skipped). Returns {file name: new node types}; failures are recorded in last_errors."""
    from ..core.catalog import ensure_category
    last_errors.clear()
    result = {}
    d = modules_dir()
    present = {f for f in os.listdir(d) if f.endswith(".py")}
    for gone in [f for f in _loaded if f not in present]:      # The file was deleted: unregister the nodes it registered as well
        _unregister(gone)
    for fname in sorted(os.listdir(d)):
        if not fname.endswith(".py") or fname.startswith("_"):
            continue
        try:
            result[fname] = load_module_file(os.path.join(d, fname))
            for t in result[fname]:
                ensure_category(NODE_TYPES[t].CATEGORY)
        except BaseException as e:      # noqa: BLE001  user code can raise anything (SystemExit included)
            last_errors[fname] = f"{type(e).__name__}: {e}"
    return result


def new_module_file(title: str, title_en: str = "") -> str:
    """Create a new custom module file from the template and return its path; the file name and type id are derived from the Latin letters and digits of the title (the time is used when there are none)."""
    base = re.sub(r"[^0-9a-zA-Z]+", "_", title_en or title).strip("_").lower() or time.strftime("custom_%Y%m%d_%H%M%S")
    type_id = f"custom_{base}"
    d = modules_dir()
    path, n = os.path.join(d, f"{base}.py"), 2
    while os.path.exists(path) or type_id in NODE_TYPES:
        path, type_id, n = os.path.join(d, f"{base}_{n}.py"), f"custom_{base}_{n}", n + 1
    cls = "".join(w.capitalize() for w in base.split("_")) + "Node"
    cls = cls if cls[0].isalpha() else "Custom" + cls
    with open(path, "w", encoding="utf-8") as f:
        f.write(NEW_MODULE_TEMPLATE.format(title=title, title_en=title_en or title, cls=cls, type_id=type_id))
    return path


# ---------- Flow fragments (saved as custom modules) ----------
def save_fragment(name: str, frag: dict) -> str:
    """Save a fragment as plugins/fragments/<name>.seelabfrag.json and return the file name (a number is added when the name exists)."""
    safe = re.sub(r'[\\/:*?"<>|]+', "_", name).strip() or time.strftime(T("片段_%H%M%S"))
    d = fragments_dir()
    fname, n = f"{safe}.seelabfrag.json", 2
    while os.path.exists(os.path.join(d, fname)):
        fname, n = f"{safe}_{n}.seelabfrag.json", n + 1
    with open(os.path.join(d, fname), "w", encoding="utf-8") as f:
        json.dump({"name": name, **frag}, f, ensure_ascii=False, indent=2)
    return fname


def list_fragments() -> dict[str, str]:
    """{file name: display name}; broken files are skipped."""
    out = {}
    d = fragments_dir()
    for fname in sorted(os.listdir(d)):
        if fname.endswith(".seelabfrag.json"):
            try:
                with open(os.path.join(d, fname), encoding="utf-8") as f:
                    out[fname] = json.load(f).get("name") or fname[:-len(".seelabfrag.json")]
            except (OSError, ValueError):
                continue
    return out


def load_fragment(fname: str) -> dict:
    with open(os.path.join(fragments_dir(), os.path.basename(fname)), encoding="utf-8") as f:
        return json.load(f)


def delete_fragment(fname: str) -> None:
    from . import icons
    try:
        os.remove(os.path.join(fragments_dir(), os.path.basename(fname)))
    except OSError:
        pass
    icons.delete("fragment:" + fname)               # its icon goes with it


def activate_site_packages() -> str:
    """Add the pack install location to sys.path (at the end: built-in versions win and plugins only fill in what the built-in set lacks). Returns that path."""
    sp = appdata.sub("plugins", "site-packages", create=True)
    if sp not in sys.path:
        sys.path.append(sp)
    importlib.invalidate_caches()
    return sp
