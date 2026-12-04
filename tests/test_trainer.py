"""Collect samples into a dataset, train a HOG + SVM target detector and use it (core/dataset.py, core/trainer.py, core/nodes/collect.py)."""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from tests import _env
except ImportError:
    import _env
HOME = tempfile.mkdtemp(prefix="seelab_trainer_")
_env.isolate_home(HOME)
from seelab import bootstrap                              # noqa: E402
from seelab.core import Graph, dataset, trainer           # noqa: E402

bootstrap.init()


def target_patch(rng) -> np.ndarray:
    """A 56 x 56 object with a clear pattern: a dark square with a bright cross and a red dot."""
    p = np.full((56, 56, 3), 40, np.uint8)
    cv2.line(p, (28, 4), (28, 52), (230, 230, 230), 7)
    cv2.line(p, (4, 28), (52, 28), (230, 230, 230), 7)
    cv2.circle(p, (14, 14), 6, (0, 0, 220), -1)
    return p


def frame(rng, with_target=True):
    img = np.clip(np.full((240, 320, 3), (115, 120, 118), np.float32) + rng.normal(0, 8, (240, 320, 3)), 0, 255).astype(np.uint8)
    for _ in range(4):                                                 # clutter that is not the target
        x, y = int(rng.integers(0, 260)), int(rng.integers(0, 190))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(15, 50)), y + int(rng.integers(15, 50))), tuple(int(v) for v in rng.integers(30, 220, 3)), -1)
    box = None
    if with_target:
        x, y = int(rng.integers(10, 250)), int(rng.integers(10, 170))
        img[y:y + 56, x:x + 56] = target_patch(rng)
        box = (x, y, x + 55, y + 55)
    return img, box


class DatasetTest(unittest.TestCase):
    def test_add_scales_big_frames_and_refuses_bad_boxes(self):
        ds = dataset.Dataset("t_scale", "thing")
        big = np.zeros((1920, 1080, 3), np.uint8)
        self.assertEqual(ds.add(big, (100, 100, 400, 500)), 1)
        img, box = ds.load(0)
        self.assertEqual(max(img.shape[:2]), dataset.MAX_SIDE)                    # stored smaller ...
        self.assertAlmostEqual(box[2] - box[0], 300 * dataset.MAX_SIDE / 1920, delta=2)   # ... and the box scaled with it
        with self.assertRaises(ValueError):
            ds.add(big, (5, 5, 7, 7))
        self.assertIn("t_scale", dataset.list_datasets())
        dataset.delete("t_scale")
        self.assertNotIn("t_scale", dataset.list_datasets())

    def test_export_yolo_layout(self):
        rng = np.random.default_rng(3)
        ds = dataset.Dataset("t_yolo", "cross")
        for _ in range(10):
            img, box = frame(rng)
            ds.add(img, box)
        out = os.path.join(HOME, "yolo_out")
        yaml_path = dataset.export_yolo("t_yolo", out)
        self.assertTrue(os.path.isfile(yaml_path))
        self.assertEqual(len(os.listdir(os.path.join(out, "images", "val"))), 2)
        label = open(os.path.join(out, "labels", "train", "img_00001.txt")).read().split()
        self.assertEqual(label[0], "0")
        self.assertTrue(all(0 < float(v) < 1 for v in label[1:]))                   # normalized centre and size
        self.assertIn("cross", open(yaml_path).read())
        dataset.delete("t_yolo")


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        ds = dataset.Dataset("t_train", "cross")
        for _ in range(40):
            img, box = frame(rng)
            ds.add(img, box)
        cls.rng = rng
        cls.metrics = trainer.train_hog_svm("t_train", "t_model")

    def test_window_follows_the_target_shape(self):
        self.assertEqual(self.metrics["win"], [64, 64])

    def test_detector_finds_an_unseen_target_and_not_much_else(self):
        self.assertGreaterEqual(self.metrics["recall"], 0.7)                        # frames the training never saw
        self.assertGreaterEqual(self.metrics["precision"], 0.5)
        hog, label = trainer.load_hog("t_model")
        hits = 0
        for _ in range(8):
            img, box = frame(self.rng)
            dets = trainer.detect(hog, img)
            hits += any(trainer._iou(d[:4], box) >= 0.4 for d in dets)
        self.assertGreaterEqual(hits, 6)
        empty, _ = frame(self.rng, with_target=False)
        self.assertLessEqual(len(trainer.detect(hog, empty)), 2)                    # a picture without the target gives (almost) nothing

    def test_node_uses_the_model_and_says_so_when_none_is_chosen(self):
        g = Graph()
        n = g.add_node("trained_target", "tt", {"model": "t_model"})
        img, box = frame(self.rng)
        out_img, boxes = n.process([img])
        self.assertTrue(any(trainer._iou((b[0], b[1], b[0] + b[2] - 1, b[1] + b[3] - 1), box) >= 0.4 for b in boxes))
        self.assertEqual(boxes[0][5], "cross")                                      # the label of the dataset
        none = g.add_node("trained_target", "t2", {})
        out_img, boxes = none.process([img])
        self.assertEqual(boxes, [])
        self.assertIn("text", none.info)
        missing = g.add_node("trained_target", "t3", {"model": "does_not_exist"})
        with self.assertRaises(ValueError):
            missing.process([img])

    def test_a_dataset_that_is_too_small_is_refused(self):
        ds = dataset.Dataset("t_tiny", "x")
        img, box = frame(self.rng)
        for _ in range(3):
            ds.add(img, box)
        with self.assertRaises(ValueError):
            trainer.train_hog_svm("t_tiny", "t_tiny_model")


class CollectorTest(unittest.TestCase):
    def test_collector_writes_only_while_recording_and_every_n_frames(self):
        rng = np.random.default_rng(9)
        g = Graph()
        c = g.add_node("collector", "c", {"dataset": "t_collect", "label": "cross", "every": 3, "max_samples": 4})
        for i in range(12):
            img, box = frame(rng)
            c.process([img, [(box[0], box[1], 56, 56, 1.0, "track")]])
        self.assertEqual(len(dataset.Dataset("t_collect")), 0)                      # off by default: nothing written
        c.set_param("recording", True)
        c.close()                                                                   # the frame counter starts again
        for i in range(30):
            img, box = frame(rng)
            c.process([img, [(box[0], box[1], 56, 56, 1.0, "track")]])
        self.assertEqual(len(dataset.Dataset("t_collect")), 4)                      # every 3rd frame, stopped at max_samples
        c.process([frame(rng)[0], []])                                              # no box: no sample, no error
        dataset.delete("t_collect")


class EndToEndTest(unittest.TestCase):
    def test_video_to_dataset_to_model_to_detection(self):
        """A moving target in a video: the tracker follows it, the collector saves frames, the trainer learns it, the trained node finds it in a new picture."""
        rng = np.random.default_rng(11)
        path = os.path.join(HOME, "moving.avi")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
        truth = []
        bg = frame(rng, with_target=False)[0]
        for i in range(120):
            f = bg.copy()
            x, y = int(30 + i * 1.5), int(70 + 40 * np.sin(i / 12.0))
            f[y:y + 56, x:x + 56] = target_patch(rng)
            vw.write(f)
            truth.append((x, y))
        vw.release()
        g = Graph()
        src = g.add_node("file", "src", {"path": path, "loop": False})
        trk = g.add_node("tracker", "trk")
        col = g.add_node("collector", "col", {"dataset": "t_e2e", "label": "cross", "every": 3, "max_samples": 60, "recording": True})
        g.connect("src", "trk")
        g.connect("src", "col", 0)
        g.connect("trk", "col", 1, 1)
        first = g.run()["src"][0]                                                  # frame 0 is read by the source; the user samples the target on it
        x0, y0 = truth[0]
        trk.apply_sample(first, (x0, y0, x0 + 55, y0 + 55))
        for _ in range(110):
            g.run()
        g.close_all()
        n = len(dataset.Dataset("t_e2e"))
        self.assertGreaterEqual(n, 20)                                              # about one in three of the frames the tracker kept hold of
        m = trainer.train_hog_svm("t_e2e", "t_e2e_model")
        self.assertGreaterEqual(m["recall"], 0.6)
        det = Graph().add_node("trained_target", "d", {"model": "t_e2e_model"})
        newf = bg.copy()
        newf[100:156, 200:256] = target_patch(rng)                                  # the target somewhere it never was
        _, boxes = det.process([newf])
        self.assertTrue(any(trainer._iou((b[0], b[1], b[0] + b[2] - 1, b[1] + b[3] - 1), (200, 100, 255, 155)) >= 0.4 for b in boxes))
        trainer.delete_model("t_e2e_model")
        dataset.delete("t_e2e")


if __name__ == "__main__":
    unittest.main()
