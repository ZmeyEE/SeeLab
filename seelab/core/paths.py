"""Model storage location.

Model files are large, so they go in app_home()/models by default (see appdata.py); the location can be changed with model_dir in settings.json or in the Extension Center, and the environment variable SEELAB_MODEL_DIR takes precedence.
    default_model(subfolder, filename)  returns the default full path of a model; node path parameters use it as their default (a node shows a clear error when the file does not exist)
    HF_HOME                             the Hugging Face download cache is redirected to the same place (only set when not already set; the user's setting is not overwritten)
tools/fetch_models.py fetches the models at the default paths.
"""
import os

from . import appdata

MODEL_DIR = appdata.model_dir()
os.environ.setdefault("HF_HOME", os.path.join(MODEL_DIR, "hf"))


def default_model(sub: str, name: str) -> str:
    return os.path.join(MODEL_DIR, sub, name)


def need_file(path: str, what: str):
    """Raise a clear error when the file does not exist (the node shows it in the parameter panel and the flow keeps running)."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"請在參數指定{what}（目前：{path or '空白'}）；可用 tools/fetch_models.py 下載")
