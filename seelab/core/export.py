"""Turn node outputs into data that can be saved (JSON / CSV); shared by the GUI's "export results" and batch.py.

    jsonable(v)              convert numpy arrays / scalars and tuples to Python objects that JSON can write
    node_results(node, outs) the result of one node for one frame: {"info", "outputs": {port name: data}}
    boxes_csv(boxes)         boxes (x, y, w, h, score, label) as CSV text

Trade-offs:
    Image outputs record only their size (use "Save preview image" or batch.py --save-images to save images);
    contours record only area, bounding box and point count, not every coordinate (one contour easily has hundreds of points and the file would be unreadable).
    shortcut: when full contour coordinates are needed, replace _contour_summary with jsonable(c).
"""
import csv
import io

import cv2
import numpy as np


def jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v


def _contour_summary(c) -> dict:
    x, y, w, h = cv2.boundingRect(c)
    return {"area": float(cv2.contourArea(c)), "bbox": [int(x), int(y), int(w), int(h)], "points": int(len(c))}


def node_results(node, outs: list) -> dict:
    """node: a Node; outs: the values of the node's output ports for this frame (taken from the return value of Graph.run)."""
    data = {}
    for (name, tp), v in zip(node.OUTPUTS, outs):
        if v is None:
            data[name] = None
        elif tp == "image":
            data[name] = {"image": list(np.asarray(v).shape)}
        elif tp == "boxes":
            data[name] = [{"x": int(b[0]), "y": int(b[1]), "w": int(b[2]), "h": int(b[3]),
                           "score": float(b[4]), "label": str(b[5])} for b in v]
        elif tp == "contours":
            data[name] = [_contour_summary(c) for c in v]
        else:
            data[name] = jsonable(v)
    info = {k: jsonable(v) for k, v in node.info.items() if k != "hist"}
    return {"node": node.id, "type": node.TYPE, "info": info, "outputs": data}


def boxes_csv(boxes) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["x", "y", "w", "h", "score", "label"])
    for b in boxes:
        w.writerow([int(b[0]), int(b[1]), int(b[2]), int(b[3]), f"{float(b[4]):.4f}", b[5]])
    return buf.getvalue()
