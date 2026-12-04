"""Train a target detector from a collected dataset: HOG features and a linear SVM (Dalal and Triggs, CVPR 2005), all with OpenCV, no extra package.

Steps (train_hog_svm):
    1. window     the detection window takes the target's usual shape: the median box, scaled so its longer side is 64 px, sides rounded to multiples of 8
    2. samples    positives = the target's box in each training frame (plus small shifts and a mirror image); negatives = random windows of about the target's size that
                  do not overlap it
    3. svm        a linear SVM (cv2.ml.SVM) separates the two; its weights become the detection vector of cv2.HOGDescriptor.setSVMDetector
    4. mining     the detector is run over the training frames; every detection that is not on the target is a hard negative; the SVM is trained again with them
    5. check      on the last 20 % of the frames (never trained on) the detector's recall and precision are measured (a detection counts when IoU >= 0.4)
The model is saved as <data folder>/models/user/<name>.hogsvm.npz and used by the "trained target" node (core/nodes/collect.py).

shortcut: HOG with a fixed window fits targets of a steady shape and aspect (a cup, a sign, a robot); a target that changes shape a lot needs a deep model (export the
dataset in YOLO format, core/dataset.py). Training is single-threaded OpenCV and takes seconds for a few hundred frames.
"""
import os
import time

import cv2
import numpy as np

from . import appdata, dataset

BLOCK, STRIDE, CELL, BINS = (16, 16), (8, 8), (8, 8), 9


def models_dir() -> str:
    return appdata.sub("models", "user", create=True)


def model_path(name: str) -> str:
    return os.path.join(models_dir(), dataset.safe_name(name) + ".hogsvm.npz")


def list_models() -> list[str]:
    return sorted(f[:-len(".hogsvm.npz")] for f in os.listdir(models_dir()) if f.endswith(".hogsvm.npz"))


def make_hog(win) -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(tuple(win), BLOCK, STRIDE, CELL, BINS)


def choose_window(boxes) -> tuple[int, int]:
    """(width, height) of the detection window for these target boxes (x0, y0, x1, y1)."""
    ws = np.array([b[2] - b[0] + 1 for b in boxes], float)
    hs = np.array([b[3] - b[1] + 1 for b in boxes], float)
    w, h = float(np.median(ws)), float(np.median(hs))
    k = 64.0 / max(w, h)
    return tuple(int(min(128, max(32, round(v * k / 8) * 8))) for v in (w, h))


def _iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]) + 1, min(a[3], b[3]) - max(a[1], b[1]) + 1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / float((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter)


def _window_feature(hog, img, box, win) -> np.ndarray | None:
    x0, y0, x1, y1 = (int(v) for v in box)
    H, W = img.shape[:2]
    if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H or x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = cv2.resize(img[y0:y1 + 1, x0:x1 + 1], tuple(win), interpolation=cv2.INTER_AREA)
    return hog.compute(crop).ravel()


def _positives(hog, img, box, win):
    x0, y0, x1, y1 = box
    w, h = x1 - x0 + 1, y1 - y0 + 1
    feats = []
    for dx, dy in ((0, 0), (-0.04, 0), (0.04, 0), (0, -0.04), (0, 0.04)):                 # small shifts: the tracker's box is never exact
        b = (x0 + dx * w, y0 + dy * h, x1 + dx * w, y1 + dy * h)
        f = _window_feature(hog, img, b, win)
        if f is not None:
            feats.append(f)
    flip = _window_feature(hog, img[:, ::-1], (img.shape[1] - 1 - x1, y0, img.shape[1] - 1 - x0, y1), win)   # a mirror image of the target
    if flip is not None:
        feats.append(flip)
    return feats


def _negatives(hog, img, box, win, rng, n=4):
    H, W = img.shape[:2]
    w, h = box[2] - box[0] + 1, box[3] - box[1] + 1
    feats = []
    for _ in range(n * 6):
        if len(feats) >= n:
            break
        s = rng.uniform(0.7, 1.4)
        bw, bh = max(16, int(w * s)), max(16, int(h * s))
        if bw >= W or bh >= H:
            continue
        x0, y0 = int(rng.integers(0, W - bw)), int(rng.integers(0, H - bh))
        cand = (x0, y0, x0 + bw - 1, y0 + bh - 1)
        if _iou(cand, box) > 0.05:
            continue
        f = _window_feature(hog, img, cand, win)
        if f is not None:
            feats.append(f)
    return feats


def _fit(pos, neg):
    """Linear SVM on the features; returns the detection vector for HOGDescriptor.setSVMDetector."""
    x = np.array(pos + neg, np.float32)
    y = np.array([1] * len(pos) + [-1] * len(neg), np.int32)
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(0.1)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 2000, 1e-6))
    svm.train(x, cv2.ml.ROW_SAMPLE, y)
    w = svm.getSupportVectors()[0].astype(np.float64)
    rho = float(svm.getDecisionFunction(0)[0])
    vec = np.append(w, -rho)
    score = lambda f: float(vec[:-1] @ f + vec[-1])              # noqa: E731
    if np.mean([score(f) for f in pos]) < np.mean([score(f) for f in neg]):       # OpenCV's sign convention depends on the label order: make positives score high
        vec = -vec
    return vec.astype(np.float32)


def detect(hog, img, hit=0.0, scale=1.05, stride=8):
    """[(x0, y0, x1, y1, score)] found by a HOGDescriptor that already holds a detector."""
    found, weights = hog.detectMultiScale(img, hitThreshold=hit, winStride=(stride, stride), padding=(8, 8), scale=scale)
    out = []
    for (x, y, w, h), wt in zip(found, np.asarray(weights).ravel() if len(found) else []):
        out.append((int(x), int(y), int(x + w - 1), int(y + h - 1), float(wt)))
    return out


def evaluate(hog, frames) -> dict:
    """Recall (the target is found, IoU >= 0.4) and precision (detections that are on the target) over (image, box) pairs."""
    tp = fn = fp = 0
    for img, box in frames:
        dets = detect(hog, img)
        hit = [d for d in dets if _iou(d[:4], box) >= 0.4]
        if hit:
            tp += 1
        else:
            fn += 1
        fp += len(dets) - len(hit)
    return {"frames": len(frames), "recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp), "false_positives": fp}


def train_hog_svm(name: str, model_name: str, progress=None, seed: int = 0) -> dict:
    """Train on the dataset `name` and save the model as `model_name`. progress(text) is called with a short status line. Returns the metrics
    ({"win", "train_frames", "positives", "negatives", "hard_negatives", "recall", "precision", ...}); raises ValueError for a dataset that is too small."""
    say = progress or (lambda _t: None)
    ds = dataset.Dataset(name)
    if len(ds) < 10:
        raise ValueError(f"{len(ds)} frames: collect at least 10 (a few hundred is better)")
    rng = np.random.default_rng(seed)
    data = [ds.load(i) for i in range(len(ds))]
    n_val = max(2, len(data) // 5)
    train, val = data[:-n_val], data[-n_val:]                          # the last frames never enter training: neighbours look alike, a random split would flatter the result
    win = choose_window([b for _i, b in train])
    hog = make_hog(win)
    say(f"window {win[0]}x{win[1]}, {len(train)} training frames")
    pos, neg = [], []
    for img, box in train:
        pos += _positives(hog, img, box, win)
        neg += _negatives(hog, img, box, win, rng)
    if len(pos) < 10 or len(neg) < 10:
        raise ValueError("too few usable samples (is the target too close to the frame edge or the boxes too small?)")
    say(f"{len(pos)} positive and {len(neg)} negative samples: training")
    vec = _fit(pos, neg)
    hog.setSVMDetector(vec)
    hard = []
    for img, box in train:                                             # hard negative mining: whatever the first detector finds that is not the target
        for d in detect(hog, img):
            if _iou(d[:4], box) < 0.1:
                f = _window_feature(hog, img, d[:4], win)
                if f is not None:
                    hard.append(f)
    hard = hard[:600]
    if hard:
        say(f"retraining with {len(hard)} hard negatives")
        vec = _fit(pos, neg + hard)
        hog.setSVMDetector(vec)
    metrics = evaluate(hog, val)
    metrics.update({"win": list(win), "train_frames": len(train), "positives": len(pos), "negatives": len(neg), "hard_negatives": len(hard)})
    np.savez(model_path(model_name), detector=vec, win=np.array(win), label=ds.label, created=time.strftime("%Y-%m-%d %H:%M:%S"),
             recall=metrics["recall"], precision=metrics["precision"])
    say(f"done: recall {metrics['recall']:.0%}, precision {metrics['precision']:.0%} on {metrics['frames']} unseen frames")
    return metrics


_loaded: dict = {}


def load_hog(model_name: str):
    """(HOGDescriptor with the detector, label) for a saved model; cached until the file changes. Raises FileNotFoundError when there is no such model."""
    path = model_path(model_name)
    mtime = os.path.getmtime(path)                                      # raises FileNotFoundError
    hit = _loaded.get(path)
    if hit and hit[0] == mtime:
        return hit[1], hit[2]
    z = np.load(path, allow_pickle=False)
    hog = make_hog(tuple(int(v) for v in z["win"]))
    hog.setSVMDetector(z["detector"].astype(np.float32))
    _loaded[path] = (mtime, hog, str(z["label"]))
    return hog, str(z["label"])


def delete_model(model_name: str) -> None:
    try:
        os.remove(model_path(model_name))
    except OSError:
        pass
