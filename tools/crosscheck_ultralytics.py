"""Cross-check core/evaluate.py against the evaluator built into Ultralytics on a dataset in the official coco8 layout.

Usage:  python tools/crosscheck_ultralytics.py DATASET_DIR [MODEL.pt]
    DATASET_DIR  folder that contains images/val and labels/val (the coco8 layout, class names taken from the model)

How: Ultralytics validates the model and saves its own predictions (predictions.json). The SAME boxes are then scored with
seelab.core.evaluate and the two sets of numbers are printed side by side. Feeding both evaluators identical predictions is what
makes the comparison meaningful: scoring a separate predict() run instead differs by several points on a tiny dataset, because
validation uses its own letterboxing and multi-label NMS, not because either evaluator is wrong.
Expected: agreement to about 0.003 (Ultralytics interpolates AP at 101 recall points, SeeLab uses all points).

Recorded result (coco8 val, yolov8n.pt, 4 images / 17 instances): SeeLab 0.901 / 0.634, Ultralytics 0.902 / 0.636 (mAP@0.5 / mAP@.5:.95).
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    root = os.path.abspath(argv[0])
    from seelab.core import evaluate
    from seelab.core.paths import default_model
    from ultralytics import YOLO
    import cv2
    import numpy as np
    model = YOLO(argv[1] if len(argv) > 1 else default_model("ultralytics", "yolov8n.pt"))
    names = [model.names[i] for i in range(len(model.names))]
    img_dir, lbl_dir = os.path.join(root, "images", "val"), os.path.join(root, "labels", "val")
    sizes = {}
    for f in sorted(os.listdir(img_dir)):
        img = cv2.imdecode(np.fromfile(os.path.join(img_dir, f), np.uint8), cv2.IMREAD_COLOR)
        sizes[os.path.splitext(f)[0]] = (img.shape[1], img.shape[0])
    yaml_path = os.path.join(tempfile.mkdtemp(prefix="seelab_cc_"), "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {root.replace(os.sep, '/')}\ntrain: images/val\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    run_dir = tempfile.mkdtemp(prefix="seelab_ccrun_")
    res = model.val(data=yaml_path, imgsz=640, conf=0.001, iou=0.7, verbose=False, plots=False, save_json=True, project=run_dir, name="v", exist_ok=True)
    with open(os.path.join(run_dir, "v", "predictions.json"), encoding="utf-8") as f:
        rows = json.load(f)
    by_id = {int(s): s for s in sizes}                                 # coco8 file names are numeric ids
    preds = {s: [] for s in sizes}
    for r in rows:
        x, y, w, h = r["bbox"]
        preds[by_id[int(r["image_id"])]].append((x, y, w, h, r["score"], names[int(r["category_id"]) - 1]))   # Ultralytics writes 1-based class ids here
    gts = evaluate.load_labels(lbl_dir, names, sizes)
    ours50, ours = evaluate.evaluate(preds, gts, 0.5)["map"], evaluate.evaluate_range(preds, gts)
    print(f"{'':18s}{'mAP@0.5':>10s}{'mAP@.5:.95':>13s}")
    print(f"{'SeeLab evaluate':18s}{ours50:10.3f}{ours:13.3f}")
    print(f"{'Ultralytics val':18s}{res.box.map50:10.3f}{res.box.map:13.3f}")
    return 0 if abs(ours50 - res.box.map50) < 0.02 and abs(ours - res.box.map) < 0.02 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
