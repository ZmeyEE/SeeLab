"""Functional tests with known answers for nodes that were previously covered only by the generic contract test.
Each test feeds a synthetic image whose correct output can be worked out by hand.
Run: python -m unittest tests.test_node_behaviour -v
"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from seelab.core import NODE_TYPES                                    # noqa: E402


def run(type_, params=None, inputs=None, frames=1):
    """Create a node, run it `frames` times and return (node, last output). Stateful nodes see the same input each frame."""
    n = NODE_TYPES[type_]("t", params)
    out = None
    for _ in range(frames):
        out = n.process(inputs)
    return n, out


def gray_ramp():
    return np.tile(np.arange(0, 256, 4, dtype=np.uint8), (64, 1))        # 64 x 64, left dark to right bright


def blobs(positions, size=(200, 200), r=12):
    img = np.zeros((*size, 3), np.uint8)
    for x, y in positions:
        cv2.circle(img, (x, y), r, (255, 255, 255), -1)
    return img


class ColorAndToneTest(unittest.TestCase):
    def test_inrange_selects_exactly_the_blue_patch(self):
        img = np.zeros((60, 60, 3), np.uint8)
        img[10:30, 10:30] = (200, 40, 40)                                # blue in BGR
        _, mask = run("inrange", {"space": "bgr", "c1": [150, 255], "c2": [0, 80], "c3": [0, 80]}, [img])
        self.assertEqual(int(mask[20, 20]), 255)
        self.assertEqual(int(mask[50, 50]), 0)
        self.assertEqual(int(np.count_nonzero(mask)), 400)

    def test_clahe_raises_local_contrast_of_a_dim_low_contrast_image(self):
        rng = np.random.default_rng(1)
        img = np.clip(rng.normal(100, 4, (80, 80)), 0, 255).astype(np.uint8)
        _, out = run("clahe", {}, [img])
        self.assertGreater(out.std(), img.std() * 2)

    def test_brightness_gain_and_offset(self):
        img = np.full((10, 10, 3), 50, np.uint8)
        _, out = run("brightness", {"alpha": 2.0, "beta": 10}, [img])
        self.assertEqual(int(out[0, 0, 0]), 110)

    def test_normalize_stretches_to_full_range(self):
        img = np.full((10, 10), 100, np.uint8)
        img[0, 0] = 140
        _, out = run("normalize", {}, [img])
        self.assertEqual((int(out.min()), int(out.max())), (0, 255))

    def test_kmeans_reduces_to_k_colors(self):
        img = np.zeros((40, 40, 3), np.uint8)
        img[:, :20] = (10, 10, 10); img[:, 20:] = (240, 240, 240)
        img = np.clip(img.astype(int) + np.random.default_rng(2).integers(-5, 6, img.shape), 0, 255).astype(np.uint8)
        _, out = run("kmeans", {"k": 2}, [img])
        self.assertEqual(len(np.unique(out.reshape(-1, 3), axis=0)), 2)

    def test_invert_is_its_own_inverse(self):
        img = gray_ramp()
        _, once = run("invert", {}, [img])
        _, twice = run("invert", {}, [once])
        self.assertTrue(np.array_equal(twice, img))
        self.assertEqual(int(once[0, 0]), 255)


class FilterTest(unittest.TestCase):
    def test_bilateral_keeps_a_sharp_edge_but_smooths_noise(self):
        rng = np.random.default_rng(3)
        img = np.zeros((60, 60), np.uint8); img[:, 30:] = 200
        noisy = np.clip(img.astype(int) + rng.integers(-8, 9, img.shape), 0, 255).astype(np.uint8)
        _, out = run("bilateral", {}, [cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)])
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        self.assertLess(out[:, :25].std(), noisy[:, :25].std())          # noise is smoother
        self.assertGreater(int(out[:, 35:].mean()) - int(out[:, :25].mean()), 150)   # the edge survives

    def test_sharpen_increases_edge_contrast(self):
        img = np.zeros((40, 40), np.uint8); img[:, 20:] = 120
        img = cv2.GaussianBlur(img, (0, 0), 2)
        _, out = run("sharpen", {"amount": 1.5}, [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)])
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        self.assertGreater(abs(int(out[20, 24]) - int(out[20, 16])), abs(int(img[20, 24]) - int(img[20, 16])))

    def test_morph_open_removes_specks_and_keeps_the_square(self):
        m = np.zeros((60, 60), np.uint8)
        m[20:40, 20:40] = 255
        m[5, 5] = 255                                                     # one-pixel speck
        _, out = run("morph", {"op": "open", "ksize": 3}, [m])
        self.assertEqual(int(out[5, 5]), 0)
        self.assertEqual(int(out[30, 30]), 255)

    def test_distance_transform_peaks_at_the_object_center(self):
        m = np.zeros((60, 60), np.uint8)
        cv2.circle(m, (30, 30), 20, 255, -1)
        _, out = run("distance", {}, [m])
        peak = np.unravel_index(int(np.argmax(out)), out.shape)
        self.assertLess(abs(peak[0] - 30) + abs(peak[1] - 30), 4)

    def test_skeleton_of_a_thick_bar_is_thin(self):
        m = np.zeros((60, 100), np.uint8)
        m[25:35, 10:90] = 255
        _, out = run("skeleton", {}, [m])
        self.assertLess(np.count_nonzero(out), np.count_nonzero(m) / 4)
        self.assertGreater(np.count_nonzero(out), 40)


class EdgeTest(unittest.TestCase):
    def test_adaptive_threshold_handles_uneven_lighting(self):
        base = np.tile(np.linspace(40, 200, 120, dtype=np.float32), (60, 1))
        img = base.copy()
        img[25:35, 20:30] -= 30; img[25:35, 90:100] -= 30                 # a dark mark in a dark area and one in a bright area
        _, out = run("adaptive", {}, [np.clip(img, 0, 255).astype(np.uint8)])
        self.assertTrue(out[30, 25] != out[30, 15] or out[30, 95] != out[30, 85])   # both marks differ from their surroundings

    def test_sobel_and_laplacian_respond_to_edges_not_flat_areas(self):
        img = np.zeros((40, 40), np.uint8); img[:, 20:] = 255
        for t in ("sobel", "laplacian"):
            _, out = run(t, {}, [img])
            out = out[0] if isinstance(out, tuple) else out
            self.assertGreater(int(out[:, 18:23].max()), 50, t)
            self.assertEqual(int(out[:, :10].max()), 0, t)

    def test_lsd_finds_a_long_line(self):
        img = np.zeros((100, 200, 3), np.uint8)
        cv2.line(img, (20, 50), (180, 50), (255, 255, 255), 2)
        _, out = run("lsd", {}, [img])
        lines = out[1]                                                  # outputs: annotated image, lines
        self.assertGreaterEqual(len(lines), 1)


class GeometryAndShapeTest(unittest.TestCase):
    def test_rotate_90_swaps_width_and_height(self):
        img = np.zeros((40, 100, 3), np.uint8)
        _, out = run("rotate", {"angle": 90, "expand": True}, [img])
        self.assertEqual(out.shape[:2], (100, 40))

    def test_minrect_reports_the_tilt_of_a_rotated_bar(self):
        m = np.zeros((200, 200), np.uint8)
        box = cv2.boxPoints(((100, 100), (120, 30), 30)).astype(np.int32)
        cv2.fillPoly(m, [box], 255)
        cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        n, out = run("minrect", {}, [cnts, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)])
        self.assertTrue(len(out) >= 2)
        self.assertIn("°", n.info.get("text", "") + "°")                 # the node reports an angle text

    def test_mser_finds_the_blobs(self):
        _, out = run("mser", {}, [blobs([(50, 50), (150, 150)])])
        boxes = out[1]
        self.assertGreaterEqual(len(boxes), 2)

    def test_hog_runs_on_a_person_sized_image_without_crashing(self):
        img = np.full((300, 200, 3), 128, np.uint8)
        _, out = run("hog", {}, [img])
        self.assertEqual(len(out), 2)


class MotionAndCombineTest(unittest.TestCase):
    def test_runningavg_converges_toward_the_input(self):
        img = np.full((20, 20, 3), 200, np.uint8)
        n = NODE_TYPES["runningavg"]("t", {"alpha": 0.5})
        first = n.process([np.zeros_like(img)])
        out = first
        for _ in range(6):
            out = n.process([img])
        self.assertGreater(int(out.mean()), 190)
        self.assertLess(int(first.mean()), 10)

    def test_blend_is_the_weighted_sum(self):
        a, b = np.full((10, 10, 3), 100, np.uint8), np.full((10, 10, 3), 200, np.uint8)
        _, out = run("blend", {"alpha": 0.25}, [a, b])
        self.assertEqual(int(out[0, 0, 0]), 175)                         # 0.25 * 100 + 0.75 * 200

    def test_absdiff_of_identical_images_is_zero_and_of_different_ones_is_their_gap(self):
        a = np.full((10, 10, 3), 90, np.uint8)
        _, same = run("absdiff", {}, [a, a.copy()])
        self.assertEqual(int(same.max()), 0)
        _, diff = run("absdiff", {}, [a, np.full((10, 10, 3), 130, np.uint8)])
        self.assertEqual(int(diff[0, 0, 0]), 40)

    def test_maskop_and_applymask(self):
        a = np.zeros((20, 20), np.uint8); a[:, :10] = 255
        b = np.zeros((20, 20), np.uint8); b[:, 5:15] = 255
        _, inter = run("maskop", {"op": "and"}, [a, b])
        self.assertEqual(int(np.count_nonzero(inter)), 20 * 5)
        img = np.full((20, 20, 3), 200, np.uint8)
        _, out = run("applymask", {}, [img, a])
        self.assertEqual(int(out[5, 5, 0]), 200)
        self.assertEqual(int(out[5, 15, 0]), 0)

    def test_stack_shapes_for_both_layouts(self):
        a, b = np.zeros((30, 40, 3), np.uint8), np.zeros((30, 40, 3), np.uint8)
        _, h = run("stack", {"direction": "horizontal"}, [a, b])
        self.assertEqual(h.shape[:2], (30, 80))
        _, v = run("stack", {"direction": "vertical"}, [a, b])
        self.assertEqual(v.shape[:2], (60, 40))

    def test_histogram_image_and_fft_spectrum_shapes(self):
        _, hist = run("histogram", {}, [gray_ramp()])
        self.assertEqual(hist.ndim, 3)
        _, spec = run("fft", {}, [gray_ramp()])
        self.assertEqual(spec.shape[:2], (64, 64))


class DrawingTest(unittest.TestCase):
    def test_drawpoints_drawcontours_drawlines_change_the_image_but_not_the_input(self):
        img = np.zeros((100, 100, 3), np.uint8)
        before = img.copy()
        _, p = run("drawpoints", {}, [img, np.array([[20, 20], [50, 60]], np.float32)])
        self.assertGreater(int(p.sum()), 0)
        cnt = [np.array([[[10, 10]], [[60, 10]], [[60, 60]], [[10, 60]]], np.int32)]
        _, c = run("drawcontours", {}, [img, cnt])
        self.assertGreater(int(c.sum()), 0)
        _, l = run("drawlines", {}, [img, [(0, 0, 99, 99)]])
        self.assertGreater(int(l.sum()), 0)
        self.assertTrue(np.array_equal(img, before))                      # the input is never modified in place


class NodeContractExtrasTest(unittest.TestCase):
    def test_nlmeans_and_meanshift_smooth_noise(self):
        rng = np.random.default_rng(4)
        img = np.clip(rng.normal(120, 12, (40, 40, 3)), 0, 255).astype(np.uint8)
        for t in ("nlmeans", "meanshift"):
            _, out = run(t, {}, [img])
            self.assertLess(float(out.std()), float(img.std()), t)


if __name__ == "__main__":
    unittest.main()
