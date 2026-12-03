"""Detection accuracy against ground truth: precision, recall, F1, mean IoU and average precision.

Why: SeeLab is an experiment bench. Seeing boxes on an image tells you a flow "looks right"; to compare two
parameter sets or two techniques you need numbers. This module scores the boxes a flow produced against
hand-labeled boxes.

Boxes are (x, y, w, h, score, label) tuples in pixels, the same as the "boxes" port type. Ground-truth boxes
may omit score. A tracking suffix in a label ("person #3") is ignored when comparing classes.

    load_labels(path, classes, sizes)  read ground truth from a YOLO txt folder, a COCO json file or a CSV file
    evaluate(preds, gts, iou_thr, class_agnostic)  -> metrics dict (see below)
    evaluate_range(...)                mAP averaged over IoU 0.50..0.95 (COCO style)

Matching rule (same idea as the PASCAL VOC / COCO evaluators): predictions are visited by descending score;
each takes the not-yet-matched ground-truth box of the same class with the highest IoU, if that IoU >= iou_thr.
A matched prediction is a true positive (TP), an unmatched one a false positive (FP), an unmatched ground-truth
box a false negative (FN).
AP is the area under the precision-recall curve with all-point interpolation (VOC 2010+ style), per class;
mAP is the mean over classes that have at least one ground-truth box.
No Qt dependency.
"""
import csv
import json
import os
import re

_TRACK_SUFFIX = re.compile(r"\s*#\d+\s*$")


def clean_label(label) -> str:
    """Drop a tracking id suffix: 'person #3' -> 'person'."""
    return _TRACK_SUFFIX.sub("", str(label)).strip()


def iou(a, b) -> float:
    """Intersection over union of two (x, y, w, h, ...) boxes."""
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match_image(preds, gts, iou_thr: float, class_agnostic: bool):
    """Match one image. Returns (flags, matched_iou, fn) where flags[i] is True if preds[i] is a TP (same order as preds),
    matched_iou[i] its IoU (0 for FP) and fn the number of unmatched ground-truth boxes."""
    order = sorted(range(len(preds)), key=lambda i: -(preds[i][4] if len(preds[i]) > 4 else 0.0))
    used = [False] * len(gts)
    flags, ious = [False] * len(preds), [0.0] * len(preds)
    for i in order:
        p = preds[i]
        best, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if used[j]:
                continue
            if not class_agnostic and clean_label(p[5] if len(p) > 5 else "") != clean_label(g[5] if len(g) > 5 else ""):
                continue
            v = iou(p, g)
            if v > best:
                best, best_j = v, j
        if best_j >= 0 and best >= iou_thr:
            used[best_j] = True
            flags[i], ious[i] = True, best
    return flags, ious, used.count(False)


def _ap(scores_flags, n_gt: int) -> float:
    """All-point interpolated average precision from (score, is_tp) pairs over the whole dataset."""
    if n_gt == 0:
        return 0.0
    pairs = sorted(scores_flags, key=lambda t: -t[0])
    tp = fp = 0
    prec, rec = [], []
    for _s, f in pairs:
        tp, fp = tp + f, fp + (not f)
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    # make precision monotonically decreasing from the right, then integrate over recall
    for k in range(len(prec) - 2, -1, -1):
        prec[k] = max(prec[k], prec[k + 1])
    area, prev = 0.0, 0.0
    for p, r in zip(prec, rec):
        area += (r - prev) * p
        prev = r
    return area


def evaluate(preds: dict, gts: dict, iou_thr: float = 0.5, class_agnostic: bool = False) -> dict:
    """preds, gts: {image_key: [box, ...]}. Images present in only one of them count with an empty list in the other.

    Returns {"images", "tp", "fp", "fn", "precision", "recall", "f1", "mean_iou", "map", "per_class": {name: {...}},
             "per_image": {key: {"tp", "fp", "fn"}}, "iou_thr", "class_agnostic"}."""
    keys = sorted(set(preds) | set(gts))
    tp = fp = fn = 0
    iou_sum = 0.0
    per_image, per_class = {}, {}
    ap_pairs: dict[str, list] = {}
    n_gt: dict[str, int] = {}
    for k in keys:
        p, g = list(preds.get(k, [])), list(gts.get(k, []))
        flags, ious, miss = match_image(p, g, iou_thr, class_agnostic)
        t = sum(flags)
        tp, fp, fn = tp + t, fp + (len(p) - t), fn + miss
        iou_sum += sum(ious)
        per_image[k] = {"tp": t, "fp": len(p) - t, "fn": miss}
        for box, f, v in zip(p, flags, ious):
            c = "*" if class_agnostic else clean_label(box[5] if len(box) > 5 else "")
            d = per_class.setdefault(c, {"tp": 0, "fp": 0, "fn": 0})
            d["tp" if f else "fp"] += 1
            ap_pairs.setdefault(c, []).append((box[4] if len(box) > 4 else 0.0, f))
        # false negatives per class: ground-truth boxes of this image that nobody matched
        used_by_class = {}
        for box, f in zip(p, flags):
            if f:
                c = "*" if class_agnostic else clean_label(box[5] if len(box) > 5 else "")
                used_by_class[c] = used_by_class.get(c, 0) + 1
        gt_by_class = {}
        for box in g:
            c = "*" if class_agnostic else clean_label(box[5] if len(box) > 5 else "")
            gt_by_class[c] = gt_by_class.get(c, 0) + 1
            n_gt[c] = n_gt.get(c, 0) + 1
        for c, n in gt_by_class.items():
            per_class.setdefault(c, {"tp": 0, "fp": 0, "fn": 0})["fn"] += n - used_by_class.get(c, 0)
    for c, d in per_class.items():
        d["precision"] = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else 0.0
        d["recall"] = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else 0.0
        d["f1"] = 2 * d["precision"] * d["recall"] / (d["precision"] + d["recall"]) if d["precision"] + d["recall"] else 0.0
        d["ap"] = _ap(ap_pairs.get(c, []), n_gt.get(c, 0))
        d["gt"] = n_gt.get(c, 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    classes_with_gt = [d["ap"] for c, d in per_class.items() if d["gt"] > 0]
    return {"images": len(keys), "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "mean_iou": iou_sum / tp if tp else 0.0,
            "map": sum(classes_with_gt) / len(classes_with_gt) if classes_with_gt else 0.0,
            "per_class": per_class, "per_image": per_image, "iou_thr": iou_thr, "class_agnostic": class_agnostic}


def evaluate_range(preds: dict, gts: dict, class_agnostic: bool = False) -> float:
    """mAP averaged over IoU thresholds 0.50, 0.55, ..., 0.95 (the COCO headline metric)."""
    thrs = [0.5 + 0.05 * i for i in range(10)]
    return sum(evaluate(preds, gts, t, class_agnostic)["map"] for t in thrs) / len(thrs)


# ---------- ground-truth loaders ----------
def read_classes(path_or_list) -> list[str]:
    """Class names from a classes.txt file (one per line) or a comma-separated string."""
    if isinstance(path_or_list, (list, tuple)):
        return list(path_or_list)
    if os.path.isfile(path_or_list):
        with open(path_or_list, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip()]
    return [c.strip() for c in str(path_or_list).split(",") if c.strip()]


def read_yolo_file(path: str, classes: list[str], width: int, height: int) -> list[tuple]:
    """One YOLO label file: 'class_id cx cy w h' per line, coordinates normalized to 0..1."""
    boxes = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            parts = ln.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
            name = classes[cid] if 0 <= cid < len(classes) else str(cid)
            boxes.append(((cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height, 1.0, name))
    return boxes


def load_labels(path: str, classes: list[str] | None = None, sizes: dict | None = None) -> dict:
    """Ground truth as {image_stem: [box, ...]}.
        folder of .txt  YOLO format (needs `sizes` = {stem: (width, height)} to turn normalized coordinates into pixels;
                        class names come from `classes` or a classes.txt inside the folder)
        .json           COCO format (images, annotations, categories; boxes already in pixels)
        .csv            columns: image, x, y, w, h, label (pixels; header row required)"""
    ext = os.path.splitext(path)[1].lower()
    if os.path.isdir(path):
        if classes is None and os.path.isfile(os.path.join(path, "classes.txt")):
            classes = read_classes(os.path.join(path, "classes.txt"))
        out = {}
        for f in sorted(os.listdir(path)):
            stem, e = os.path.splitext(f)
            if e.lower() != ".txt" or stem == "classes":
                continue
            if sizes is None or stem not in sizes:
                raise ValueError(f"YOLO label {f}: the image size is unknown (no image named {stem} in the input)")
            out[stem] = read_yolo_file(os.path.join(path, f), classes or [], *sizes[stem])
        return out
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            coco = json.load(f)
        names = {c["id"]: c["name"] for c in coco.get("categories", [])}
        stems = {im["id"]: os.path.splitext(os.path.basename(im["file_name"]))[0] for im in coco.get("images", [])}
        out = {s: [] for s in stems.values()}
        for a in coco.get("annotations", []):
            x, y, w, h = a["bbox"]
            out.setdefault(stems[a["image_id"]], []).append((x, y, w, h, 1.0, names.get(a["category_id"], str(a["category_id"]))))
        return out
    if ext == ".csv":
        out = {}
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                stem = os.path.splitext(os.path.basename(row["image"]))[0]
                out.setdefault(stem, []).append((float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"]), 1.0, row.get("label", "")))
        return out
    raise ValueError(f"Unsupported label source: {path} (use a folder of YOLO .txt files, a COCO .json or a .csv)")
