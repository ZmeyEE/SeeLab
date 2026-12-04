"""Datasets of collected target samples (frames with the target's box), made while a video plays and a tracker follows the target.

A dataset is a folder under <data folder>/datasets/<name>/ with img_00001.jpg ... and dataset.json:
    {"name": ..., "label": "cup", "frames": [{"file": "img_00001.jpg", "box": [x0, y0, x1, y1], "w": 640, "h": 480, "source": "video.mp4"}, ...]}
Frames are stored with their longest side at most MAX_SIDE (the box is scaled with them) so a long video does not fill the disk.
The collector node (core/nodes/collect.py) adds frames, the trainer (core/trainer.py) reads them, and export_yolo() writes the same frames in the layout
the YOLO trainer expects (images/ and labels/ with train and val parts, plus data.yaml). This file has no Qt dependency.
"""
import json
import os
import re
import shutil
import threading

import cv2
import numpy as np

from . import appdata

MAX_SIDE = 960
_LOCK = threading.Lock()                     # the collector runs in the runner thread while the UI lists datasets


def root() -> str:
    return appdata.sub("datasets", create=True)


def safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip()).strip("_") or "dataset"


def list_datasets() -> dict[str, int]:
    """{dataset name: number of frames}."""
    out = {}
    for d in sorted(os.listdir(root())):
        meta = os.path.join(root(), d, "dataset.json")
        if os.path.isfile(meta):
            try:
                with open(meta, encoding="utf-8") as f:
                    out[d] = len(json.load(f).get("frames", []))
            except (OSError, ValueError):
                continue
    return out


class Dataset:
    def __init__(self, name: str, label: str = ""):
        self.name = safe_name(name)
        self.dir = os.path.join(root(), self.name)
        self.meta_path = os.path.join(self.dir, "dataset.json")
        self.meta = {"name": self.name, "label": label or self.name, "frames": []}
        if os.path.isfile(self.meta_path):
            try:
                with open(self.meta_path, encoding="utf-8") as f:
                    self.meta = json.load(f)
            except (OSError, ValueError):
                pass
        if label:
            self.meta["label"] = label

    @property
    def label(self) -> str:
        return self.meta.get("label") or self.name

    def __len__(self) -> int:
        return len(self.meta["frames"])

    def _save(self):
        os.makedirs(self.dir, exist_ok=True)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False)

    def add(self, frame: np.ndarray, box, source: str = "") -> int:
        """Store a frame with the target's box (x0, y0, x1, y1 inclusive); returns the new number of frames. A box that is empty or outside the frame is refused (ValueError)."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            raise ValueError("box too small or outside the frame")
        s = min(1.0, MAX_SIDE / max(h, w))
        if s < 1.0:
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            x0, y0, x1, y1 = (int(round(v * s)) for v in (x0, y0, x1, y1))
            h, w = frame.shape[:2]
        with _LOCK:
            os.makedirs(self.dir, exist_ok=True)
            fname = f"img_{len(self.meta['frames']) + 1:05d}.jpg"
            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(self.dir, fname))
            self.meta["frames"].append({"file": fname, "box": [x0, y0, x1, y1], "w": w, "h": h, "source": source})
            self._save()
            return len(self.meta["frames"])

    def frames(self):
        """[(image path, (x0, y0, x1, y1))] in the order they were collected."""
        return [(os.path.join(self.dir, f["file"]), tuple(f["box"])) for f in self.meta["frames"]]

    def load(self, i: int):
        path, box = self.frames()[i]
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), box


def delete(name: str) -> None:
    shutil.rmtree(os.path.join(root(), safe_name(name)), ignore_errors=True)


def export_yolo(name: str, out_dir: str, val_fraction: float = 0.2) -> str:
    """Write the dataset in the YOLO layout (one class, normalized "0 cx cy w h" labels, the last val_fraction of the frames for validation) and return the path of data.yaml.
    Training itself needs the Ultralytics package (Extension Center -> YOLO pack): yolo detect train data=<data.yaml> model=yolov8n.pt"""
    ds = Dataset(name)
    frames = ds.frames()
    if not frames:
        raise ValueError("the dataset is empty")
    n_val = max(1, int(len(frames) * val_fraction)) if len(frames) > 4 else 0
    for part in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", part), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", part), exist_ok=True)
    for i, (path, (x0, y0, x1, y1)) in enumerate(frames):
        part = "val" if i >= len(frames) - n_val else "train"
        meta = ds.meta["frames"][i]
        w, h = meta["w"], meta["h"]
        stem = os.path.splitext(meta["file"])[0]
        shutil.copyfile(path, os.path.join(out_dir, "images", part, meta["file"]))
        cx, cy, bw, bh = (x0 + x1 + 1) / 2 / w, (y0 + y1 + 1) / 2 / h, (x1 - x0 + 1) / w, (y1 - y0 + 1) / h
        with open(os.path.join(out_dir, "labels", part, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {out_dir.replace(chr(92), '/')}\ntrain: images/train\nval: images/val\nnames:\n  0: {ds.label}\n")
    return yaml_path
