"""Test isolation helpers shared by the test modules.

Problem this solves: several test modules point SEELAB_HOME at a temporary folder so tests never touch the real
data folder. When unittest discovers all modules in one process, an override made at import time leaks into the
other modules, and the real-model tests (which look for models in the real model folder) silently skipped.

isolate_home(path) therefore moves only the app data folder (settings, plugins, autosave, samples) and pins
SEELAB_MODEL_DIR to the REAL model folder, which is read before anything is changed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
_REAL_MODELS = None


def real_model_dir() -> str:
    global _REAL_MODELS
    if _REAL_MODELS is None:
        from seelab.core import appdata               # importing the package also fixes node default model paths (real folder)
        _REAL_MODELS = os.environ.get("SEELAB_REAL_MODEL_DIR") or appdata.model_dir()
        os.environ["SEELAB_REAL_MODEL_DIR"] = _REAL_MODELS
    return _REAL_MODELS


def isolate_home(home: str) -> None:
    """Use `home` as the app data folder from now on; keep models in the real model folder."""
    real = real_model_dir()
    os.environ["SEELAB_HOME"] = home
    os.environ["SEELAB_NO_LAYOUT_MEMORY"] = "1"       # windows the tests close must not leave their size and panels to the next test; memory tests turn it on themselves
    os.environ["SEELAB_MODEL_DIR"] = real
    from seelab.core import appdata
    appdata.reload()                                    # drop the settings cached from the real data folder
