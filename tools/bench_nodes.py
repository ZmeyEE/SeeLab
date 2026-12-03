"""Time every runnable node on large images to find the ones that stall the flow.

Usage:  python tools/bench_nodes.py [--sizes 1280x720,1920x1080,3840x2160] [--slow-ms 300] [--only TYPE,TYPE]
Output: a table sorted by the slowest size, and the list of nodes above the threshold. Nodes that need hardware, files or a missing
package/model are skipped (same rules as the self check). A node that already took more than 8 s at a size is not run at the larger ones.

Why: an experiment bench is only pleasant when the preview updates quickly; a node that takes seconds at 4K should offer a
down-scaling parameter (like max_side of the Hough circle node) or a warning in its description.
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from seelab import bootstrap  # noqa: E402

bootstrap.init()
from seelab import selfcheck  # noqa: E402
from seelab.core.node import NODE_TYPES  # noqa: E402


def scene(w: int, h: int) -> np.ndarray:
    """The sample scene scaled to w x h (so shapes, text and a QR code are present at every size)."""
    return cv2.resize(selfcheck._sample_image(), (w, h), interpolation=cv2.INTER_CUBIC)


def time_node(cls, img, runs: int = 2) -> float | str:
    """Milliseconds of the last of `runs` calls (the first call may load models), or an error/skip marker."""
    node = cls("bench")
    try:
        ins = [selfcheck._fake(tp, img) for _, tp in cls.INPUTS]
        best = None
        for _ in range(runs):
            t0 = time.perf_counter()
            node.process(ins)
            best = (time.perf_counter() - t0) * 1000
        return best
    except Exception as e:  # noqa: BLE001
        return f"ERR {type(e).__name__}"
    finally:
        try:
            node.close()
        except Exception:  # noqa: BLE001
            pass


def main(argv: list[str]) -> int:
    opt = dict(zip(argv[::2], argv[1::2]))
    sizes = [tuple(int(v) for v in s.split("x")) for s in opt.get("--sizes", "1280x720,1920x1080,3840x2160").split(",")]
    slow = float(opt.get("--slow-ms", 300))
    only = set(opt.get("--only", "").split(",")) - {""}
    imgs = {s: scene(*s) for s in sizes}
    rows = []
    for t, cls in sorted(NODE_TYPES.items()):
        if only and t not in only:
            continue
        status, _ = selfcheck.check_node(cls, imgs[sizes[0]])
        if status != "OK":
            continue
        res, stop = [], False
        for s in sizes:
            if stop:
                res.append("-")
                continue
            ms = time_node(cls, imgs[s])
            res.append(ms)
            stop = isinstance(ms, str) or ms > 8000
        rows.append((t, res))
    key = lambda r: max([x for x in r[1] if isinstance(x, float)] or [0])   # noqa: E731
    print(f"{'node':16s}" + "".join(f"{w}x{h:>6}".rjust(14) for w, h in sizes))
    for t, res in sorted(rows, key=key, reverse=True):
        print(f"{t:16s}" + "".join((f"{x:12.0f}ms" if isinstance(x, float) else f"{x:>14}") for x in res))
    slow_nodes = [t for t, res in rows if any(isinstance(x, float) and x > slow for x in res)]
    print(f"\nslower than {slow:.0f} ms at some size: {', '.join(slow_nodes) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
