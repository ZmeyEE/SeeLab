"""Tests for nodes that need extra packages and models: verify that the result is correct with real models and real images, not just that it runs.

Image sources: bus.jpg (a bus and 4 people) and zidane.jpg (two people) shipped with the Ultralytics package; the official MediaPipe gesture sample
(the models folder's samples directory, downloaded by tools). Tests whose package or model is missing are skipped automatically with a reason.
Run: use the environment that has the packages, .venv/Scripts/python.exe -m unittest tests.test_models -v
"""
import importlib.util
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from seelab.core import NODE_TYPES                       # noqa: E402
from seelab.core.nodes.util import put_text_unicode     # noqa: E402
from seelab.core.paths import MODEL_DIR                  # noqa: E402


def has(mod):
    return importlib.util.find_spec(mod) is not None


def model(*parts):
    return os.path.join(MODEL_DIR, *parts)


def exists(*parts):
    return os.path.isfile(model(*parts))


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def asset(name):
    if not has("ultralytics"):
        return None
    p = os.path.join(importlib.util.find_spec("ultralytics").submodule_search_locations[0], "assets", name)
    return imread(p) if os.path.isfile(p) else None


def run(t, params=None, inputs=None):
    n = NODE_TYPES[t]("t", params)
    out = n.process(inputs)
    return n, out


BUS, ZID = asset("bus.jpg"), asset("zidane.jpg")
need_bus = unittest.skipIf(BUS is None, "沒有 ultralytics 附的 bus.jpg")


# ------------------------------------------------------------ No model needed, only packages
@unittest.skipUnless(has("rapidocr_onnxruntime"), "沒裝 rapidocr-onnxruntime")
class OcrTest(unittest.TestCase):
    def test_english_and_chinese(self):
        img = np.full((160, 700, 3), 255, np.uint8)
        cv2.putText(img, "Hello SeeLab 123", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
        img = put_text_unicode(img, "辨識測試 輪轂", (10, 100), (0, 0, 0), 40)
        n, (out, boxes, text) = run("ocr", None, [img])
        self.assertIn("SeeLab", text)
        self.assertTrue(any(ch in text for ch in "辨識測試"), text)
        self.assertGreaterEqual(len(boxes), 2)


@unittest.skipUnless(has("zxingcpp"), "沒裝 zxing-cpp")
class ZxingTest(unittest.TestCase):
    def test_qr_and_ean13(self):
        import zxingcpp
        qr = cv2.resize(cv2.QRCodeEncoder.create().encode("ZX-QR-1"), None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
        ean = np.array(zxingcpp.write_barcode(zxingcpp.BarcodeFormat.EAN13, "5901234123457", 300, 120))
        canvas = np.full((480, 640, 3), 255, np.uint8)
        canvas[10:10 + qr.shape[0], 10:10 + qr.shape[1]] = qr if qr.ndim == 3 else cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
        e3 = ean if ean.ndim == 3 else cv2.cvtColor(ean, cv2.COLOR_GRAY2BGR)
        canvas[270:270 + e3.shape[0], 250:250 + e3.shape[1]] = e3
        n, (_, boxes) = run("zxing", None, [canvas])
        labels = " ".join(b[5] for b in boxes)
        self.assertIn("ZX-QR-1", labels)
        self.assertIn("5901234123457", labels)


@unittest.skipUnless(has("trackers") and has("supervision"), "沒裝 trackers／supervision")
class TrackingTest(unittest.TestCase):
    def test_ids_stay_stable(self):
        for algo in ("bytetrack", "sort", "ocsort"):
            with self.subTest(algo=algo):
                n = NODE_TYPES["trackboxes"]("t", {"algo": algo, "min_hits": 1})
                ids = []
                for i in range(12):
                    boxes = [(50 + 8 * i, 100, 60, 80, 0.9, "person"), (400 - 6 * i, 200, 60, 80, 0.9, "person")]
                    _, tracked = n.process([boxes, None])
                    ids.append(sorted(b[5] for b in tracked))
                last = ids[-1]
                self.assertEqual(len(last), 2, ids)
                self.assertEqual(len(set(last)), 2)                       # The two targets have different ids
                self.assertEqual(ids[-1], ids[-2])                        # Ids stay the same across adjacent frames
                self.assertTrue(all(l.startswith("person #") for l in last))

    def test_zone_count(self):
        n = NODE_TYPES["zonecount"]("z", {"polygon": "100,100;300,100;300,300;100,300"})
        boxes = [(150, 150, 40, 60, 0.9, "a"), (500, 150, 40, 60, 0.9, "b"), (120, 250, 30, 40, 0.9, "c")]
        _, inside, count = n.process([boxes, np.zeros((400, 600, 3), np.uint8)])
        self.assertEqual(count, 2)
        self.assertEqual({b[5] for b in inside}, {"a", "c"})
        with self.assertRaises(ValueError):
            run("zonecount", {"polygon": "oops"}, [boxes, None])

    def test_line_cross_counts_once(self):
        n = NODE_TYPES["linecross"]("l", {"x1": 0, "y1": 240, "x2": 640, "y2": 240})
        for y in range(100, 400, 20):                                      # Crosses y=240 from top to bottom
            n.process([[(300, y, 40, 60, 0.9, "person #1")], None])
        _, text = n.process([[(300, 400, 40, 60, 0.9, "person #1")], None])
        self.assertTrue(("進 1" in text and "出 0" in text) or ("進 0" in text and "出 1" in text), text)


@unittest.skipUnless(has("skimage") and has("imagehash"), "沒裝 scikit-image／imagehash")
class SkimageTest(unittest.TestCase):
    def setUp(self):
        self.img = cv2.resize(BUS if BUS is not None else np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8), (320, 240))

    def test_segmentation_and_texture(self):
        _, (edges, avg) = run("slic", {"n": 100}, [self.img])[0], run("slic", {"n": 100}, [self.img])[1]
        self.assertEqual(edges.shape, self.img.shape)
        self.assertLess(len(np.unique(avg.reshape(-1, 3), axis=0)), 150)   # After mean color the number of colors is far below the original image
        self.assertEqual(run("lbp", None, [self.img])[1].shape, self.img.shape[:2])
        self.assertEqual(run("felzenszwalb", None, [self.img])[1].shape, self.img.shape)
        self.assertGreater(run("hogviz", None, [self.img])[1].max(), 0)

    def test_frangi_finds_thin_line(self):
        img = np.full((100, 200), 255, np.uint8)
        cv2.line(img, (10, 50), (190, 50), 0, 2)
        out = run("frangi", {"black": True}, [img])[1]
        self.assertGreater(out[50, 100], out[20, 100] + 50)

    def test_imagehash_distance(self):
        n, d0 = run("imagehash", None, [self.img, self.img])
        self.assertEqual(d0, 0)
        shifted = cv2.GaussianBlur(self.img, (5, 5), 0)
        self.assertLessEqual(run("imagehash", None, [self.img, shifted])[1], 6)   # A slight blur is still similar
        other = np.roll(cv2.flip(self.img, 0), 80, axis=1)
        self.assertGreater(run("imagehash", None, [self.img, other])[1], d0)


# ------------------------------------------------------------ MediaPipe
@unittest.skipUnless(has("mediapipe"), "沒裝 mediapipe")
class MediaPipeTest(unittest.TestCase):
    @unittest.skipUnless(ZID is not None and exists("mediapipe", "blaze_face_short_range.tflite"), "缺圖或模型")
    def test_face_detect(self):
        _, (out, boxes, pts) = run("mp_facedetect", None, [ZID])
        self.assertGreaterEqual(len(boxes), 1)
        self.assertEqual(pts.shape[1], 2)

    @unittest.skipUnless(ZID is not None and exists("mediapipe", "face_landmarker.task"), "缺圖或模型")
    def test_face_mesh_478_points(self):
        _, (_, pts, boxes) = run("mp_facemesh", {"conf": 0.1}, [ZID])
        self.assertEqual(len(pts), 478 * len(boxes))
        self.assertGreaterEqual(len(boxes), 1)

    @need_bus
    @unittest.skipUnless(exists("mediapipe", "pose_landmarker_lite.task"), "缺模型")
    def test_pose_33_points(self):
        _, (_, pts, boxes) = run("mp_pose", {"num": 1}, [BUS])
        self.assertEqual(len(pts), 33)

    @unittest.skipUnless(exists("mediapipe", "hand_landmarker.task") and exists("samples", "thumbs_up.jpg"), "缺模型或範例圖")
    def test_hands_and_gesture(self):
        for name, gesture in (("thumbs_up", "Thumb_Up"), ("victory", "Victory"), ("pointing_up", "Pointing_Up")):
            with self.subTest(name=name):
                img = imread(model("samples", f"{name}.jpg"))
                _, (_, pts, boxes) = run("mp_hands", None, [img])
                self.assertEqual(len(pts), 21)
                _, (_, gboxes, _) = run("mp_gesture", None, [img])
                self.assertEqual(gboxes[0][5], gesture)

    @need_bus
    @unittest.skipUnless(exists("mediapipe", "efficientdet_lite0.tflite"), "缺模型")
    def test_object_detect(self):
        _, (_, boxes) = run("mp_object", None, [BUS])
        labels = [b[5] for b in boxes]
        self.assertIn("bus", labels)
        self.assertIn("person", labels)

    @need_bus
    @unittest.skipUnless(exists("mediapipe", "efficientnet_lite0.tflite"), "缺模型")
    def test_classify(self):
        n, (_, label) = run("mp_classify", None, [BUS])
        self.assertTrue(any(k in label.lower() for k in ("bus", "van", "truck", "car")), label)

    @need_bus
    @unittest.skipUnless(exists("mediapipe", "deeplab_v3.tflite"), "缺模型")
    def test_segment(self):
        n, (overlay, mask) = run("mp_segment", None, [BUS])
        self.assertEqual(mask.shape, BUS.shape[:2])
        self.assertGreater(np.count_nonzero(mask) / mask.size, 0.1)       # The bus and the people take up a large part of the picture


# ------------------------------------------------------------ YuNet of OpenCV
@unittest.skipUnless(ZID is not None and exists("opencv_zoo", "face_detection_yunet_2023mar.onnx"), "缺圖或 YuNet 模型")
class YuNetTest(unittest.TestCase):
    def test_detects_face(self):
        n, (_, boxes, pts) = run("yunet", {"model": model("opencv_zoo", "face_detection_yunet_2023mar.onnx"), "score": 0.5}, [ZID])
        self.assertGreaterEqual(len(boxes), 1)
        self.assertEqual(len(pts), 5 * len(boxes))


# ------------------------------------------------------------ Ultralytics tasks
def _ultra_version():
    try:
        from importlib.metadata import version
        return tuple(int(x) for x in version("ultralytics").split(".")[:2])
    except Exception:  # noqa: BLE001
        return (0, 0)


# Classification, oriented boxes, RT-DETR, SAM 2, YOLO-World and so on need a newer Ultralytics (8.0.200 in the system does not support them, only the newer one in the venv does)
@unittest.skipUnless(has("ultralytics") and _ultra_version() >= (8, 3), "沒裝 ultralytics，或版本低於 8.3")
class UltralyticsTest(unittest.TestCase):
    def y(self, name, params=None, img=None):
        if not exists("ultralytics", name):
            self.skipTest(f"缺模型 {name}")
        return run("yolo", {"model": model("ultralytics", name), "device": "cpu", **(params or {})}, [img if img is not None else BUS])

    @need_bus
    def test_runs_on_gpu(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("沒有可用的 CUDA")
        n, (out, boxes, _) = self.y("yolov8n-seg.pt", {"device": "cuda:0"})
        self.assertIn("bus", [b[5] for b in boxes])

    @need_bus
    def test_segment_draws_masks(self):
        n, (out, boxes, _) = self.y("yolov8n-seg.pt")
        self.assertIn("bus", [b[5] for b in boxes])
        self.assertGreater(np.abs(out.astype(int) - BUS.astype(int)).sum(), 0)    # The annotated image differs from the original (masks were drawn)

    @need_bus
    def test_pose_keypoints(self):
        n, (out, boxes, pts) = self.y("yolov8n-pose.pt")
        self.assertGreaterEqual(len(boxes), 3)
        self.assertEqual(len(pts), 17 * len(boxes))

    @need_bus
    def test_classify(self):
        n, (out, boxes, pts) = self.y("yolov8n-cls.pt")
        self.assertEqual(boxes, [])
        self.assertTrue(n.info["text"])

    @need_bus
    def test_obb_runs(self):
        n, (out, boxes, pts) = self.y("yolov8n-obb.pt")              # An aerial-view model; there may be no result on the bus image, so only check that the path runs
        self.assertEqual(out.shape, BUS.shape)

    @need_bus
    def test_rtdetr(self):
        n, (out, boxes, pts) = self.y("rtdetr-l.pt", {"conf": 0.4})
        labels = [b[5] for b in boxes]
        self.assertIn("bus", labels)
        self.assertGreaterEqual(labels.count("person"), 3)

    @need_bus
    @unittest.skipUnless(exists("ultralytics", "yolov8n-seg.pt"), "缺模型")
    def test_track_labels_have_ids(self):
        n = NODE_TYPES["yolo"]("t", {"model": model("ultralytics", "yolov8n-seg.pt"), "device": "cpu", "track": True})
        for _ in range(2):
            _, boxes, _ = n.process([BUS])
        self.assertTrue(all("#" in b[5] for b in boxes), boxes)
        n.close()

    @need_bus
    @unittest.skipUnless(exists("ultralytics", "yolov8s-worldv2.pt"), "缺模型")
    def test_yolo_world_open_vocabulary(self):
        n, (_, boxes) = run("yoloworld", {"model": model("ultralytics", "yolov8s-worldv2.pt"), "classes": "bus, person", "device": "cpu"}, [BUS])
        labels = [b[5] for b in boxes]
        self.assertIn("bus", labels)
        self.assertIn("person", labels)
        n2, (_, boxes2) = run("yoloworld", {"model": model("ultralytics", "yolov8s-worldv2.pt"), "classes": "bus", "device": "cpu"}, [BUS])
        self.assertEqual({b[5] for b in boxes2}, {"bus"})

    @need_bus
    def test_sam_with_box_prompt(self):
        for name in ("sam2_t.pt", "FastSAM-s.pt"):
            with self.subTest(model=name):
                if not exists("ultralytics", name):
                    self.skipTest(name)
                n, (overlay, mask, boxes) = run("sam", {"model": model("ultralytics", name), "device": "cpu"},
                                                [BUS, [(10, 230, 790, 650, 1.0, "bus")], None])
                self.assertGreater(np.count_nonzero(mask) / mask.size, 0.15, name)   # The bus takes up a large block of the picture


# ------------------------------------------------------------ Hugging Face
@unittest.skipUnless(has("transformers") and has("torch"), "沒裝 transformers／torch")
class HuggingFaceTest(unittest.TestCase):
    def need(self, repo):
        d = os.path.join(MODEL_DIR, "hf", "hub", "models--" + repo.replace("/", "--"))
        if not os.path.isdir(d):
            self.skipTest(f"缺模型 {repo}")

    @need_bus
    def test_detr(self):
        self.need("facebook/detr-resnet-50")
        n, (_, boxes) = run("hf_detect", {"device": "cpu"}, [BUS])
        labels = [b[5] for b in boxes]
        self.assertIn("bus", labels)
        self.assertGreaterEqual(labels.count("person"), 3)

    @need_bus
    def test_detr_on_gpu(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("沒有可用的 CUDA")
        self.need("facebook/detr-resnet-50")
        n, (_, boxes) = run("hf_detect", {"device": "cuda"}, [BUS])
        self.assertIn("bus", [b[5] for b in boxes])

    @need_bus
    def test_owl_open_vocabulary(self):
        self.need("google/owlvit-base-patch32")
        n, (_, boxes) = run("hf_owl", {"labels": "a bus, a person", "device": "cpu", "conf": 0.1}, [BUS])
        self.assertIn("a bus", [b[5] for b in boxes])

    @need_bus
    def test_depth(self):
        self.need("depth-anything/Depth-Anything-V2-Small-hf")
        n, (color, gray) = run("hf_depth", {"device": "cpu"}, [BUS])
        self.assertEqual(gray.shape, BUS.shape[:2])
        self.assertGreater(int(gray.max()) - int(gray.min()), 100)

    @need_bus
    def test_segformer(self):
        self.need("nvidia/segformer-b0-finetuned-ade-512-512")
        n, (out, boxes) = run("hf_segment", {"device": "cpu"}, [BUS])
        self.assertGreaterEqual(len(boxes), 3)
        self.assertTrue(any(b[5] in ("bus", "car", "person", "road", "building", "sky") for b in boxes), [b[5] for b in boxes])

    @need_bus
    def test_clip(self):
        if not os.path.isdir(os.path.join(MODEL_DIR, "local", "clip-vit-base-patch32")):
            self.skipTest("缺 CLIP 本機資料夾（執行 tools/fetch_models.py 組裝）")
        n, (_, best) = run("hf_clip", {"device": "cpu", "labels": "a photo of a bus, a photo of a cat, a photo of a banana"}, [BUS])
        self.assertEqual(best, "a photo of a bus")


# ------------------------------------------------------------ Paths with Chinese characters (the C++ side of OpenCV and MediaPipe cannot open them, so nodes must handle it themselves)
class NonAsciiPathTest(unittest.TestCase):
    def test_yolo_onnx_and_haar_from_chinese_dir(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory(prefix="中文資料夾_") as d:
            src = os.environ.get("SEELAB_TEST_YOLO_ONNX_640", "")      # optional: your own yolov8n at 640; skipped when unset
            if src and os.path.isfile(src) and BUS is not None:
                dst = os.path.join(d, "模型.onnx")
                shutil.copy(src, dst)
                _, (_, boxes) = run("yoloonnx", {"model": dst}, [BUS])
                self.assertIn("bus", [b[5] for b in boxes])
            xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            dst = os.path.join(d, "級聯.xml")
            shutil.copy(xml, dst)
            n = NODE_TYPES["haar"]("h", {"custom": dst})
            n.process([np.zeros((100, 100, 3), np.uint8)])                  # It only has to load without raising an error


if __name__ == "__main__":
    unittest.main()
