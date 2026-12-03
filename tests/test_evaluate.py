"""Accuracy evaluation tests: matching, metrics with hand-computed answers, label loaders and the batch integration.
Run: python -m unittest tests.test_evaluate -v
"""
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
TMP = tempfile.mkdtemp(prefix="seelab_eval_")
try:
    from tests import _env
except ImportError:                                       # run as `python -m unittest discover -s tests`
    import _env
_env.isolate_home(os.path.join(TMP, "home"))
import batch                                                          # noqa: E402
from seelab.core import Graph                                         # noqa: E402
from seelab.core import evaluate as ev                                # noqa: E402


class MetricsTest(unittest.TestCase):
    def test_iou_values(self):
        self.assertAlmostEqual(ev.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(ev.iou((0, 0, 10, 10), (5, 0, 10, 10)), 50 / 150)
        self.assertEqual(ev.iou((0, 0, 10, 10), (20, 20, 5, 5)), 0.0)
        self.assertEqual(ev.iou((0, 0, 0, 0), (0, 0, 0, 0)), 0.0)          # empty boxes must not divide by zero

    def test_perfect_one_fp_one_fn(self):
        gt = {"a": [(0, 0, 10, 10, 1, "cup"), (50, 50, 10, 10, 1, "cup")]}
        perfect = ev.evaluate({"a": [(0, 0, 10, 10, .9, "cup"), (50, 50, 10, 10, .8, "cup")]}, gt)
        self.assertEqual((perfect["tp"], perfect["fp"], perfect["fn"]), (2, 0, 0))
        self.assertEqual((perfect["precision"], perfect["recall"], perfect["f1"], perfect["map"]), (1, 1, 1, 1))
        one_fp = ev.evaluate({"a": [(0, 0, 10, 10, .9, "cup"), (50, 50, 10, 10, .8, "cup"), (200, 200, 10, 10, .7, "cup")]}, gt)
        self.assertEqual((one_fp["tp"], one_fp["fp"], one_fp["fn"]), (2, 1, 0))
        self.assertAlmostEqual(one_fp["precision"], 2 / 3)
        one_fn = ev.evaluate({"a": [(0, 0, 10, 10, .9, "cup")]}, gt)
        self.assertEqual((one_fn["tp"], one_fn["fp"], one_fn["fn"]), (1, 0, 1))
        self.assertAlmostEqual(one_fn["recall"], 0.5)
        self.assertAlmostEqual(one_fn["f1"], 2 * 1 * .5 / 1.5)

    def test_duplicate_detection_counts_as_false_positive(self):
        gt = {"a": [(0, 0, 10, 10, 1, "x")]}
        m = ev.evaluate({"a": [(0, 0, 10, 10, .9, "x"), (0, 0, 10, 10, .8, "x")]}, gt)
        self.assertEqual((m["tp"], m["fp"]), (1, 1))                       # one ground truth can be matched only once

    def test_iou_threshold_and_class_rules(self):
        gt = {"a": [(0, 0, 10, 10, 1, "cat")]}
        shifted = {"a": [(3, 0, 10, 10, .9, "cat")]}                         # IoU = 70 / 130 = 0.538
        self.assertEqual(ev.evaluate(shifted, gt, 0.5)["tp"], 1)
        self.assertEqual(ev.evaluate(shifted, gt, 0.6)["tp"], 0)
        wrong = {"a": [(0, 0, 10, 10, .9, "dog")]}
        self.assertEqual(ev.evaluate(wrong, gt)["tp"], 0)
        self.assertEqual(ev.evaluate(wrong, gt, class_agnostic=True)["tp"], 1)
        tracked = {"a": [(0, 0, 10, 10, .9, "cat #7")]}
        self.assertEqual(ev.evaluate(tracked, gt)["tp"], 1)                  # the tracking id suffix is ignored

    def test_average_precision_hand_computed(self):
        """2 ground truths; predictions by score: TP, FP, TP -> precision at recall .5 is 1.0, at recall 1.0 it is 2/3.
        All-point AP = 0.5 * 1.0 + 0.5 * (2/3) = 0.8333."""
        gt = {"a": [(0, 0, 10, 10, 1, "c"), (100, 100, 10, 10, 1, "c")]}
        pred = {"a": [(0, 0, 10, 10, .9, "c"), (500, 500, 10, 10, .8, "c"), (100, 100, 10, 10, .7, "c")]}
        m = ev.evaluate(pred, gt)
        self.assertAlmostEqual(m["per_class"]["c"]["ap"], 0.5 + 0.5 * 2 / 3)
        self.assertAlmostEqual(m["map"], 0.5 + 0.5 * 2 / 3)
        # a high-scoring false positive hurts AP more than a low-scoring one
        bad = ev.evaluate({"a": [(500, 500, 10, 10, .95, "c"), (0, 0, 10, 10, .9, "c"), (100, 100, 10, 10, .7, "c")]}, gt)
        self.assertLess(bad["map"], m["map"])

    def test_images_missing_on_one_side_and_per_class(self):
        gt = {"a": [(0, 0, 10, 10, 1, "cat")], "b": [(0, 0, 10, 10, 1, "dog")]}
        pred = {"a": [(0, 0, 10, 10, .9, "cat")], "c": [(5, 5, 10, 10, .9, "cat")]}
        m = ev.evaluate(pred, gt)
        self.assertEqual(m["images"], 3)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 1))
        self.assertEqual(m["per_class"]["dog"]["fn"], 1)
        self.assertEqual(m["per_class"]["cat"]["fp"], 1)
        self.assertAlmostEqual(m["map"], (1.0 + 0.0) / 2)                    # cat AP: TP then FP -> 1.0; dog AP 0

    def test_empty_inputs(self):
        m = ev.evaluate({}, {})
        self.assertEqual((m["tp"], m["precision"], m["map"]), (0, 0.0, 0.0))
        self.assertEqual(ev.evaluate({"a": []}, {"a": [(0, 0, 5, 5, 1, "x")]})["recall"], 0.0)

    def test_map_50_95_is_lower_than_map_50_for_imperfect_boxes(self):
        gt = {"a": [(0, 0, 100, 100, 1, "c")]}
        pred = {"a": [(4, 4, 100, 100, .9, "c")]}                            # IoU about 0.85
        self.assertAlmostEqual(ev.evaluate(pred, gt, 0.5)["map"], 1.0)
        self.assertLess(ev.evaluate_range(pred, gt), 1.0)
        self.assertGreater(ev.evaluate_range(pred, gt), 0.5)


class LoaderTest(unittest.TestCase):
    def test_yolo_folder_with_classes_file(self):
        d = os.path.join(TMP, "yolo"); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "classes.txt"), "w", encoding="utf-8") as f:
            f.write("cup\nbottle\n")
        with open(os.path.join(d, "img1.txt"), "w", encoding="utf-8") as f:
            f.write("1 0.5 0.5 0.25 0.5\n")                                  # bottle, centered, 25% x 50% of a 200x100 image
        gt = ev.load_labels(d, None, {"img1": (200, 100)})
        x, y, w, h, _s, label = gt["img1"][0]
        self.assertEqual(label, "bottle")
        self.assertAlmostEqual(x, 75); self.assertAlmostEqual(y, 25); self.assertAlmostEqual(w, 50); self.assertAlmostEqual(h, 50)
        with self.assertRaises(ValueError):
            ev.load_labels(d, None, {})                                       # unknown image size

    def test_coco_and_csv(self):
        coco = {"images": [{"id": 1, "file_name": "sub/a.jpg"}], "categories": [{"id": 3, "name": "car"}],
                "annotations": [{"image_id": 1, "category_id": 3, "bbox": [10, 20, 30, 40]}]}
        p = os.path.join(TMP, "coco.json")
        json.dump(coco, open(p, "w"))
        self.assertEqual(ev.load_labels(p)["a"], [(10, 20, 30, 40, 1.0, "car")])
        c = os.path.join(TMP, "gt.csv")
        open(c, "w", encoding="utf-8").write("image,x,y,w,h,label\nz.png,1,2,3,4,cat\n")
        self.assertEqual(ev.load_labels(c)["z"], [(1.0, 2.0, 3.0, 4.0, 1.0, "cat")])
        with self.assertRaises(ValueError):
            ev.load_labels(os.path.join(TMP, "x.xml"))


class BatchEvalTest(unittest.TestCase):
    """End to end: a flow that boxes bright rectangles, scored against labels, plus a threshold sweep picked by F1."""

    def setUp(self):
        self.d = os.path.join(TMP, "imgs"); os.makedirs(self.d, exist_ok=True)
        self.truth = {}
        for i in range(3):
            img = np.zeros((120, 160, 3), np.uint8)
            boxes = [(10 + 5 * i, 10, 40, 30), (90, 60, 50, 40)]
            for x, y, w, h in boxes:
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), -1)
            cv2.imencode(".png", img)[1].tofile(os.path.join(self.d, f"im{i}.png"))
            self.truth[f"im{i}"] = boxes
        self.csv = os.path.join(TMP, "gt_batch.csv")
        with open(self.csv, "w", encoding="utf-8") as f:
            f.write("image,x,y,w,h,label\n")
            for k, bs in self.truth.items():
                for x, y, w, h in bs:
                    f.write(f"{k}.png,{x},{y},{w},{h},\n")
        g = Graph()
        g.add_node("file", "src", {"path": os.path.join(self.d, "im0.png")})
        g.add_node("cvtcolor", "gray", {"to": "gray"})
        g.add_node("threshold", "th", {"method": "binary", "thresh": 128})
        g.add_node("contours", "cnt", {"min_area": 50})
        g.connect("src", "gray"); g.connect("gray", "th"); g.connect("th", "cnt"); g.connect("src", "cnt", 1)
        self.proj = os.path.join(TMP, "eval.seelab.json")
        g.save(self.proj)

    def test_batch_scores_the_flow_and_writes_metrics_files(self):
        out = os.path.join(TMP, "eout")
        rc = batch.main([self.proj, "--input", self.d, "--out", out, "--labels", self.csv, "--class-agnostic"])
        self.assertEqual(rc, 0)
        m = json.load(open(os.path.join(out, "metrics.json"), encoding="utf-8"))
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (6, 0, 0))             # six rectangles, all found exactly
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (1, 1, 1))
        self.assertGreater(m["map_50_95"], 0.9)
        self.assertTrue(os.path.isfile(os.path.join(out, "per_class.csv")) and os.path.isfile(os.path.join(out, "per_image.csv")))
        exp = json.load(open(os.path.join(out, "experiment.json"), encoding="utf-8"))
        self.assertEqual(exp["batch"]["metrics"]["f1"], 1)                    # the experiment record carries the accuracy

    def test_sweep_with_labels_adds_accuracy_columns_and_shows_the_best_value(self):
        out = os.path.join(TMP, "sweval")
        rc = batch.main([self.proj, "--input", self.d, "--out", out, "--labels", self.csv, "--class-agnostic", "--sweep", "th.thresh=128,255"])
        self.assertEqual(rc, 0)
        import csv
        rows = list(csv.DictReader(open(os.path.join(out, "sweep.csv"), encoding="utf-8-sig")))
        by = {r["thresh"]: r for r in rows}
        self.assertEqual(float(by["128"]["f1"]), 1.0)
        self.assertEqual(float(by["255"]["f1"]), 0.0)                         # a threshold of 255 leaves nothing: recall 0
        self.assertIn("map", by["128"])

    def test_labels_without_a_boxes_node_or_with_bad_file_return_error_codes(self):
        g = Graph()
        g.add_node("file", "src", {"path": os.path.join(self.d, "im0.png")})
        g.add_node("cvtcolor", "gray", {"to": "gray"})
        g.connect("src", "gray")
        p = os.path.join(TMP, "nobox.seelab.json"); g.save(p)
        self.assertEqual(batch.main([p, "--input", self.d, "--out", os.path.join(TMP, "o1"), "--labels", self.csv]), 2)
        self.assertEqual(batch.main([self.proj, "--input", self.d, "--out", os.path.join(TMP, "o2"), "--labels", os.path.join(TMP, "none.xml")]), 2)


if __name__ == "__main__":
    unittest.main()
