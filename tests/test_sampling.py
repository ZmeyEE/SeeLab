"""Sampling by painting: the mask tools (core/sampling.py) and what the nodes do with a mask."""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from tests import _env
except ImportError:
    import _env
from seelab import bootstrap                      # noqa: E402
from seelab.core import Graph, sampling           # noqa: E402

bootstrap.init()


def scene():
    """Gray background, a red disc (the target) and a blue square next to it."""
    img = np.full((120, 160, 3), 40, np.uint8)
    cv2.circle(img, (60, 60), 25, (0, 0, 200), -1)
    cv2.rectangle(img, (95, 30), (140, 80), (200, 80, 0), -1)
    return img


class MaskToolsTest(unittest.TestCase):
    def test_brush_polygon_and_erase(self):
        img = scene()
        m = sampling.paint_line(sampling.blank(img.shape), (10, 10), (50, 10), 3)
        self.assertEqual(sampling.bbox(m), (7, 7, 53, 13))
        self.assertTrue(sampling.paint_line(m, (10, 10), (50, 10), 8, 0).sum() == 0)         # erasing with a wider brush clears it
        self.assertEqual(int(m.sum() > 0), 1)                                              # and the original was not touched
        p = sampling.fill_polygon(sampling.blank(img.shape), [(10, 10), (40, 10), (40, 40)])
        self.assertGreater(int((p > 0).sum()), 400)
        self.assertEqual(int(sampling.fill_polygon(sampling.blank(img.shape), [(1, 1), (5, 5)]).sum()), 0)   # two points are no area

    def test_magic_wand_selects_the_disc_only(self):
        m = sampling.magic_wand(scene(), (60, 60), 20)
        area = int((m > 0).sum())
        self.assertAlmostEqual(area, np.pi * 25 * 25, delta=60)
        self.assertEqual(m[30, 110], 0)                                                    # the blue square is not selected
        loose = sampling.magic_wand(scene(), (60, 60), 80)
        self.assertGreaterEqual(int((loose > 0).sum()), area)                              # a looser tolerance never selects less

    def test_grab_cut_finds_the_disc_inside_a_loose_box(self):
        m = sampling.grab_cut(scene(), (25, 25, 95, 95))
        x0, y0, x1, y1 = sampling.bbox(m)
        self.assertLessEqual(abs(x0 - 35) + abs(y0 - 35) + abs(x1 - 85) + abs(y1 - 85), 8)
        self.assertEqual(int(sampling.grab_cut(scene(), (10, 10, 12, 12)).sum()), 0)       # a box too small to hold anything

    def test_region_and_masked_crop(self):
        img, m = scene(), sampling.magic_wand(scene(), (60, 60), 20)
        px = sampling.region(img, (0, 0, 5, 5), m)
        self.assertEqual(px.shape[1:], (1, 3))
        self.assertTrue((px.reshape(-1, 3) == (0, 0, 200)).all())                          # only disc pixels, no box background
        self.assertEqual(sampling.region(img, (0, 0, 5, 5), None).shape, (6, 6, 3))       # no mask: the box as before
        crop = sampling.crop_masked(img, m)
        self.assertEqual(crop.shape[:2], (51, 51))
        self.assertTrue((crop[0, 0] == (0, 0, 200)).all())                                 # the corners outside the disc are filled with the disc color

    def test_clean_removes_specks(self):
        m = np.zeros((50, 50), np.uint8)
        m[10:30, 10:30] = 255
        m[40, 40] = 255
        out = sampling.clean(m, 12)
        self.assertEqual(int(out[40, 40]), 0)
        self.assertEqual(int(out[20, 20]), 255)


class NodeSampleTest(unittest.TestCase):
    def test_hsv_range_from_a_mask_ignores_the_background_in_the_box(self):
        img = scene()
        mask = sampling.magic_wand(img, (60, 60), 20)
        box = sampling.bbox(mask)
        g = Graph()
        by_box = g.add_node("hsv", "a")
        by_mask = g.add_node("hsv", "b")
        by_box.apply_sample(img, (0, 0, 159, 119))                                          # a sloppy box that also holds gray and blue
        by_mask.apply_sample(img, box, mask)
        self.assertLess(by_mask.params["h"][1] - by_mask.params["h"][0], by_box.params["h"][1] - by_box.params["h"][0])
        self.assertLessEqual(by_mask.params["h"][1] - by_mask.params["h"][0], 10)           # one pure hue: a narrow range

    def test_template_from_a_mask_is_the_bounding_crop(self):
        img = scene()
        mask = sampling.magic_wand(img, (60, 60), 20)
        n = Graph().add_node("template", "t")
        n.apply_sample(img, sampling.bbox(mask), mask)
        from seelab.core.nodes.util import decode_blob
        self.assertEqual(decode_blob(n.params["template"]).shape[:2], (51, 51))

    def test_every_sampling_node_accepts_a_mask(self):
        from seelab.core import NODE_TYPES
        import inspect
        for t, c in NODE_TYPES.items():
            if c.SAMPLE:
                self.assertIn("mask", inspect.signature(c.apply_sample).parameters, t)


if __name__ == "__main__":
    unittest.main()
