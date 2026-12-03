"""Self check: run every node once on a sample image and write a report. After packaging into an exe it is used to confirm which nodes work inside the exe.

Usage:   SeeLab.exe --selfcheck        (source version: python main.py --selfcheck)
Output:  a self-check text file (next to the exe; in the project folder for the source version), one line per node: OK / missing package / missing model / skipped / failed
Flow:    take each registered node in turn -> missing extra package: "missing package" -> needs hardware or a file parameter: "skipped" -> model file absent: "missing model"
         -> the rest call process twice with synthetic input (sample image, fake boxes / points / contours) and the number of outputs is checked
Exit code: 1 when anything failed, 0 otherwise (missing packages and missing models do not count as failures, because the exe by design does not contain the PyTorch family).
"""
import os
import sys
import time
import traceback

import cv2
import numpy as np

from .core import NODE_TYPES
from .core.catalog import missing_requirements


def _fake(tp: str, img: np.ndarray):
    """Build a synthetic input for a port type."""
    if tp == "image":
        return img
    if tp in ("boxes", "any"):
        return [(10, 10, 60, 50, 0.9, "a"), (100, 80, 70, 70, 0.8, "b")]
    if tp == "points":
        return np.array([[10, 10], [50, 60], [100, 120]], np.float32)
    if tp == "contours":
        m = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 120, 255, cv2.THRESH_BINARY_INV)[1]
        return cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if tp == "lines":
        return [(0, 0, 100, 100), (10, 200, 300, 220)]
    return 3


def _sample_image() -> np.ndarray:
    from samples.make_samples import make_scene
    import tempfile
    p = make_scene(os.path.join(tempfile.gettempdir(), "seelab_selfcheck_scene.png"))
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    try:
        os.remove(p)                                     # nothing is left behind in the system temp folder
    except OSError:
        pass
    return cv2.resize(img, (400, 300))


def probe_hardware(cls) -> tuple[str, str]:
    """Try the real device once (camera or screen): read one frame and report its size.
    A machine without a camera is not a failure, it is reported as a missing device."""
    node = cls("selfcheck")
    try:
        frame = node.process([])
        return "OK", f"{frame.shape[1]}x{frame.shape[0]}"
    except Exception as e:  # noqa: BLE001  no device, permission denied, driver problems...
        return "缺裝置", f"{type(e).__name__}: {e}"
    finally:
        node.close()


def _in_hf_cache(model: str) -> bool:
    """A Hugging Face repo id ("owner/name") that has already been downloaded into the model folder counts as present."""
    if model.count("/") != 1 or os.path.isabs(model) or "\\" in model:
        return False
    from .core import appdata
    return os.path.isdir(os.path.join(appdata.model_dir(), "hf", "hub", "models--" + model.replace("/", "--")))


def check_node(cls, img, hardware: bool = False) -> tuple[str, str]:
    """Return (status, note). With hardware=True camera and screen nodes are really probed, otherwise skipped."""
    if hardware and cls.NEEDS_HARDWARE:
        return probe_hardware(cls)
    if cls.NEEDS_HARDWARE or cls.TYPE in {"file", "folder", "recorder"}:
        return "略過", "需要硬體或檔案參數"
    miss = missing_requirements(cls)
    if miss:
        return "缺套件", "、".join(miss)
    node = cls("selfcheck")
    model = node.params.get("model")
    if cls.NEEDS_MODEL and isinstance(model, str) and not os.path.isfile(model) and not os.path.isdir(model) and not _in_hf_cache(model):
        return "缺模型", model or "（參數是空的，要自己指定）"
    t0 = time.perf_counter()
    try:
        ins = [_fake(tp, img) for _, tp in cls.INPUTS]
        for frame in range(2):
            if frame:
                ins = [np.roll(i, 7, axis=1) if isinstance(i, np.ndarray) and i.ndim >= 2 and i.shape[-1] != 2 else i for i in ins]
            out = node.process(ins)
            outs = [out] if len(cls.OUTPUTS) == 1 else list(out)
            if len(outs) != len(cls.OUTPUTS):
                return "失敗", f"輸出數量應為 {len(cls.OUTPUTS)}，實際 {len(outs)}"
        return "OK", f"{(time.perf_counter() - t0) * 500:.0f} ms/張"
    except Exception as e:  # noqa: BLE001  the report must list every node, so one failing node cannot stop it
        last = traceback.extract_tb(e.__traceback__)[-3:]          # Last three stack levels, the only way to find the cause when the exe fails
        where = " ← ".join(f"{os.path.basename(fr.filename)}:{fr.lineno} {fr.name}" for fr in reversed(last))
        return "失敗", f"{type(e).__name__}: {e}　[{where}]"
    finally:
        try:
            node.close()
        except Exception:  # noqa: BLE001
            pass


def run(out_path: str | None = None, hardware: bool = False) -> int:
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = out_path or os.path.join(base, "自我檢查.txt")
    img = _sample_image()
    rows, counts = [], {}
    for t, cls in sorted(NODE_TYPES.items()):
        st, note = check_node(cls, img, hardware)
        counts[st] = counts.get(st, 0) + 1
        rows.append(f"{st:<4} {t:<14} {cls.TITLE}　{note}")
    head = [f"SeeLab 自我檢查　{time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"{'exe 版' if getattr(sys, 'frozen', False) else '原始碼版'}　OpenCV {cv2.__version__}　節點 {len(NODE_TYPES)} 個",
            "　".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(head + rows) + "\n")
    return 1 if counts.get("失敗") else 0
