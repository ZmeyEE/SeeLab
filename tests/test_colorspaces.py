"""Color-space conversion, range masks, color difference and the color filter nodes.

Reference values: sRGB red in CIELAB (D65) is L 53.24 a 80.09 b 67.20; in OKLab L 0.6280 a 0.2249 b 0.1258 (CSS oklch(62.8% 0.2577 29.23));
CIEDE2000 pairs 1-3 of Sharma, Wu and Dalal (2005) give 2.0425, 2.8615, 3.4412. When scikit-image is installed its deltaE_ciede2000 is compared too.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from samples.make_samples import make_cups                              # noqa: E402
from seelab.core import colorspaces as cs                             # noqa: E402
from seelab.core.node import NODE_TYPES                                # noqa: E402
import seelab.core.nodes                                               # noqa: E402,F401  registers the nodes


def px(r, g, b):
    """A 1x1 uint8 BGR image from RGB values."""
    return np.array([[[b, g, r]]], np.uint8)


class ConversionTest(unittest.TestCase):
    def test_primary_colors_in_each_space(self):
        self.assertEqual(cs.convert(px(255, 0, 0), "rgb")[0, 0].round().tolist(), [255, 0, 0])
        hsl = cs.convert(px(255, 0, 0), "hsl")[0, 0]
        np.testing.assert_allclose(hsl, [0, 100, 50], atol=0.01)
        self.assertAlmostEqual(float(cs.convert(px(0, 255, 0), "hsl")[0, 0, 0]), 120, places=1)
        self.assertAlmostEqual(float(cs.convert(px(0, 0, 255), "hsl")[0, 0, 0]), 240, places=1)
        np.testing.assert_allclose(cs.convert(px(255, 0, 0), "cmyk")[0, 0], [0, 100, 100, 0], atol=0.01)
        np.testing.assert_allclose(cs.convert(px(0, 0, 0), "cmyk")[0, 0], [0, 0, 0, 100], atol=0.01)   # black: pure K, no division by zero
        np.testing.assert_allclose(cs.convert(px(255, 255, 255), "cmyk")[0, 0], [0, 0, 0, 0], atol=0.01)

    def test_lab_and_oklab_match_published_values(self):
        np.testing.assert_allclose(cs.convert(px(255, 0, 0), "lab")[0, 0], [53.24, 80.09, 67.20], atol=0.1)
        np.testing.assert_allclose(cs.convert(px(255, 255, 255), "lab")[0, 0], [100, 0, 0], atol=0.1)
        np.testing.assert_allclose(cs.to_oklab(px(255, 0, 0))[0, 0], [0.6280, 0.2249, 0.1258], atol=0.001)
        np.testing.assert_allclose(cs.to_oklab(px(255, 255, 255))[0, 0], [1.0, 0.0, 0.0], atol=0.001)
        np.testing.assert_allclose(cs.convert(px(255, 0, 0), "oklch")[0, 0], [62.80, 25.77, 29.23], atol=0.1)

    def test_gray_input_is_accepted(self):
        g = np.full((2, 2), 128, np.uint8)
        self.assertEqual(cs.convert(g, "rgb").shape, (2, 2, 3))

    def test_every_space_matches_its_channel_table(self):
        img = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)
        for space, chans in cs.SPACES.items():
            out = cs.convert(img, space)
            self.assertEqual(out.shape, (8, 8, len(chans)), space)
            for i, c in enumerate(chans):                                       # every value lies inside the declared slider range
                self.assertGreaterEqual(float(out[..., i].min()), c.lo - 0.6, f"{space}.{c.key}")
                self.assertLessEqual(float(out[..., i].max()), c.hi + 0.6, f"{space}.{c.key}")


class RangeTest(unittest.TestCase):
    def test_hue_wraparound_selects_red_but_not_green(self):
        img = np.concatenate([px(255, 0, 0), px(250, 20, 20), px(0, 255, 0)], axis=1)
        chans = cs.SPACES["hsl"]
        mask = cs.range_mask(cs.convert(img, "hsl"), [[350, 10], [0, 100], [0, 100]], chans)
        self.assertEqual(mask[0].tolist(), [255, 255, 0])

    def test_negative_lab_range(self):
        img = np.concatenate([px(255, 0, 0), px(0, 255, 0)], axis=1)
        chans = cs.SPACES["lab"]
        red = cs.range_mask(cs.convert(img, "lab"), [[0, 100], [40, 127], [-128, 127]], chans)
        green = cs.range_mask(cs.convert(img, "lab"), [[0, 100], [-128, -40], [-128, 127]], chans)
        self.assertEqual(red[0].tolist(), [255, 0])
        self.assertEqual(green[0].tolist(), [0, 255])

    def test_full_range_keeps_every_pixel_even_at_the_edges(self):
        img = np.random.default_rng(2).integers(0, 256, (20, 20, 3), dtype=np.uint8)
        img[0, 0], img[0, 1] = (0, 0, 0), (255, 255, 255)
        for space, chans in cs.SPACES.items():
            mask = cs.range_mask(cs.convert(img, space), [[c.lo, c.hi] for c in chans], chans)
            self.assertEqual(int((mask == 0).sum()), 0, space)

    def test_histogram_has_one_bin_per_step(self):
        data = cs.convert(np.zeros((4, 4, 3), np.uint8) + 100, "lab")
        h = cs.histograms(data, cs.SPACES["lab"])
        self.assertEqual({k: len(v) for k, v in h.items()}, {"l": 101, "a": 256, "b": 256})
        self.assertEqual(float(h["l"].sum()), 16.0)

    def test_suggested_ranges_cover_the_sample_and_wrap_for_red(self):
        rng = np.random.default_rng(3)
        red = np.clip(np.stack([rng.normal(230, 12, 400), rng.normal(30, 10, 400), rng.normal(30, 10, 400)], -1), 0, 255)
        roi = red.reshape(20, 20, 3)[..., ::-1].astype(np.uint8)               # RGB -> BGR
        for space in ("hsl", "oklch", "lab", "rgb", "cmyk"):
            chans = cs.SPACES[space]
            data = cs.convert(roi, space)
            r = cs.suggest_ranges(data, chans)
            hit = np.count_nonzero(cs.range_mask(data, [r[c.key] for c in chans], chans)) / 400
            self.assertGreaterEqual(hit, 0.88, space)                           # the 90% coverage target, minus rounding
        hue = cs.suggest_ranges(cs.convert(roi, "hsl"), cs.SPACES["hsl"])["h"]
        self.assertGreater(hue[0], hue[1])                                      # red straddles 0 degrees, so lower > upper


class DeltaETest(unittest.TestCase):
    PAIRS = [((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
             ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
             ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412)]

    def test_ciede2000_published_pairs(self):
        for a, b, want in self.PAIRS:
            self.assertAlmostEqual(float(cs._ciede2000(*a, *b)), want, places=3)

    def test_ciede2000_matches_skimage_when_available(self):
        try:
            from skimage.color import deltaE_ciede2000
        except ImportError:
            self.skipTest("scikit-image is not installed")
        rng = np.random.default_rng(4)
        a = np.stack([rng.uniform(0, 100, 200), rng.uniform(-90, 90, 200), rng.uniform(-90, 90, 200)], -1)
        b = np.stack([rng.uniform(0, 100, 200), rng.uniform(-90, 90, 200), rng.uniform(-90, 90, 200)], -1)
        ours = cs._ciede2000(a[:, 0], a[:, 1], a[:, 2], b[:, 0], b[:, 1], b[:, 2])
        np.testing.assert_allclose(ours, deltaE_ciede2000(a, b), atol=1e-6)

    def test_identical_color_is_zero_and_far_color_is_large(self):
        for m in cs.METHODS:
            self.assertAlmostEqual(float(cs.delta_e(px(200, 80, 40), (200, 80, 40), m)[0, 0]), 0.0, places=1)
            self.assertGreater(float(cs.delta_e(px(255, 0, 0), (0, 0, 255), m)[0, 0]), 30)

    def test_closer_color_has_smaller_difference(self):
        img = np.concatenate([px(250, 20, 20), px(200, 60, 60), px(0, 0, 255)], axis=1)
        for m in cs.METHODS:
            d = cs.delta_e(img, (255, 0, 0), m)[0]
            self.assertLess(d[0], d[1], m)
            self.assertLess(d[1], d[2], m)

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            cs.delta_e(px(1, 2, 3), (1, 2, 3), "nope")

    def test_hex_parsing(self):
        self.assertEqual(cs.parse_hex("#FF8800"), (255, 136, 0))
        self.assertEqual(cs.parse_hex("f80"), (255, 136, 0))
        self.assertEqual(cs.to_hex((255, 136, 0)), "#FF8800")
        for bad in ("", "#12", "#GG0000", "#1234567"):
            with self.assertRaises(ValueError, msg=bad):
                cs.parse_hex(bad)


class NodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        cls.cups = cv2.imread(make_cups(os.path.join(tempfile.gettempdir(), "seelab_cups_cs.png")))

    def make(self, type_, **params):
        n = NODE_TYPES[type_]("n")
        for k, v in params.items():
            n.set_param(k, v)
        return n

    def test_color_words_find_the_right_nodes_in_search(self):
        from seelab.core.catalog import search
        found = lambda q: {c.TYPE for c in search(q)}                            # noqa: E731
        self.assertIn("hsv", found("HSB"))                                       # HSB is the same space as HSV
        self.assertIn("oklchfilter", found("oklch"))
        self.assertIn("labfilter", found("cielab"))
        self.assertIn("cmykfilter", found("cmyk"))
        self.assertIn("colordist", found("hex"))
        self.assertIn("colordist", found("色差"))

    def test_all_new_nodes_are_registered_and_run(self):
        for t in ("rgbfilter", "hslfilter", "labfilter", "oklchfilter", "cmykfilter", "colordist"):
            self.assertIn(t, NODE_TYPES)
            out = self.make(t).process([self.cups])
            mask = out[0] if isinstance(out, tuple) else out
            self.assertEqual(mask.shape, self.cups.shape[:2], t)

    def test_range_filter_default_keeps_everything_and_reports_hit_rate(self):
        n = self.make("oklchfilter")
        mask = n.process([self.cups])
        self.assertEqual(int((mask == 0).sum()), 0)
        self.assertIn("hist", n.info)
        self.assertEqual(set(n.info["hist"]), {"l", "c", "h"})

    def test_hsl_node_finds_the_red_cup_like_the_hsv_node_does(self):
        hsv = self.make("hsv", h=[170, 10], s=[120, 255], v=[60, 255]).process([self.cups])
        hsl = self.make("hslfilter", h=[340, 20], s=[45, 100], l=[10, 90]).process([self.cups])
        both = np.count_nonzero((hsv > 0) & (hsl > 0))
        self.assertGreater(both / max(np.count_nonzero(hsv), 1), 0.8)

    def test_color_distance_picks_the_target_and_returns_a_similarity_map(self):
        n = self.make("colordist", hex="#E02020", tol=18.0)
        mask, sim = n.process([self.cups])
        self.assertGreater(np.count_nonzero(mask), 500)
        self.assertLess(np.count_nonzero(mask), mask.size * 0.5)
        self.assertGreater(float(sim[mask > 0].mean()), float(sim[mask == 0].mean()))     # bright where the color matches
        self.assertIn("#E02020", n.info["text"])

    def test_color_distance_on_a_shrunk_copy_keeps_the_original_size_and_binary_mask(self):
        import cv2
        big = cv2.resize(self.cups, (1920, 1440), interpolation=cv2.INTER_NEAREST)
        n = self.make("colordist", hex="#E02020", tol=18.0, max_side=480)
        mask, sim = n.process([big])
        self.assertEqual(mask.shape, big.shape[:2])
        self.assertEqual(sim.shape, big.shape[:2])
        self.assertEqual(set(np.unique(mask)), {0, 255})
        full = self.make("colordist", hex="#E02020", tol=18.0, max_side=0).process([big])[0]
        agree = np.count_nonzero((mask > 0) == (full > 0)) / mask.size
        self.assertGreater(agree, 0.98)                                          # shrinking changes only the edges

    def test_color_distance_rejects_a_bad_hex_with_a_readable_message(self):
        with self.assertRaises(ValueError) as cm:
            self.make("colordist", hex="red").process([self.cups])
        self.assertIn("HEX", str(cm.exception))

    def test_gray_input_is_refused(self):
        with self.assertRaises(ValueError):
            self.make("labfilter").process([np.zeros((4, 4), np.uint8)])

    def test_box_sampling_sets_the_ranges_around_the_boxed_color(self):
        img = np.zeros((40, 40, 3), np.uint8)
        img[10:30, 10:30] = (40, 90, 200)                                       # BGR: a warm orange-red patch
        for t in ("rgbfilter", "hslfilter", "labfilter", "oklchfilter", "cmykfilter"):
            n = self.make(t)
            n.apply_sample(img, (12, 12, 27, 27))
            mask = n.process([img])
            self.assertEqual(int(np.count_nonzero(mask[10:30, 10:30])), 400, t)  # the whole patch is inside the sampled ranges
            self.assertEqual(int(np.count_nonzero(mask[:8, :8])), 0, t)          # the black background is not

    def test_color_distance_sampling_uses_the_median_color(self):
        img = np.zeros((40, 40, 3), np.uint8)
        img[10:30, 10:30] = (40, 90, 200)
        n = self.make("colordist")
        n.apply_sample(img, (12, 12, 27, 27))
        self.assertEqual(n.params["hex"], "#C85A28")
        self.assertLessEqual(n.params["tol"], 3.0)                               # a flat patch needs almost no tolerance
        self.assertEqual(int(np.count_nonzero(n.process([img])[0][10:30, 10:30])), 400)


class ExampleTest(unittest.TestCase):
    """The "color space comparison" example must do what its description says on the bundled cups image."""
    CUPS = {"red": (110, 120), "pink": (290, 130), "darkred": (470, 110), "blue": (160, 340), "green": (420, 340)}

    def test_every_filter_keeps_the_red_cup_and_drops_blue_green_and_background(self):
        from seelab.core.templates import TEMPLATES
        idx = next(i for i, t in enumerate(TEMPLATES) if "色彩空間比較" in t[0])
        g = TEMPLATES[idx][2]()
        self.assertEqual(len([n for n in g.nodes.values() if n.TYPE != "file"]), 7)
        out = g.run()
        self.assertEqual(g.nodes["src"].error, "")
        for nid, node in g.nodes.items():
            if nid == "src":
                continue
            self.assertEqual(node.error, "", nid)
            mask = out[nid][0]
            hit = {k: float((mask[y - 20:y + 20, x - 20:x + 20] > 0).mean()) for k, (x, y) in self.CUPS.items()}
            self.assertGreater(hit["red"], 0.95, f"{nid} {hit}")
            self.assertLess(hit["blue"] + hit["green"], 0.02, f"{nid} {hit}")
            self.assertLess(float((mask[200:260, 20:120] > 0).mean()), 0.02, f"{nid} background")

    def test_the_example_shows_that_spaces_differ(self):
        """The point of the example: with the same sample, RGB / CIELAB / CMYK stay on the red cup while HSL and OKLCH also take the purplish cup."""
        from seelab.core.templates import TEMPLATES
        g = next(t[2] for t in TEMPLATES if "色彩空間比較" in t[0])()
        out = g.run()
        x, y = self.CUPS["pink"]
        pink = {nid: float((out[nid][0][y - 20:y + 20, x - 20:x + 20] > 0).mean()) for nid in ("rgb", "lab", "cmyk", "hsl", "oklch")}
        for nid in ("rgb", "lab", "cmyk"):
            self.assertLess(pink[nid], 0.05, pink)
        for nid in ("hsl", "oklch"):
            self.assertGreater(pink[nid], 0.8, pink)


class SliderTest(unittest.TestCase):
    def test_slider_with_a_negative_minimum(self):
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from seelab.ui.range_slider import RangeSlider
        s = RangeSlider("a*", 127, min_val=-128)
        s.resize(300, 200)
        self.assertEqual((s.lo, s.hi), (-128, 127))
        self.assertEqual((s.spin_min.minimum(), s.spin_max.maximum()), (-128, 127))
        r = s._plot_rect()
        self.assertEqual(s._value_at(r.left() + 1), -128)
        self.assertEqual(s._value_at(r.right() - 1), 127)
        mid = s._value_at(r.left() + r.width() / 2)
        self.assertLessEqual(abs(mid), 1)                                         # the middle of -128..127 is about 0
        self.assertAlmostEqual(s._x(mid), r.left() + r.width() / 2, delta=3)
        s.set_range(-50, 20)
        self.assertEqual((s.spin_min.value(), s.spin_max.value()), (-50, 20))
        del app


if __name__ == "__main__":
    unittest.main()
