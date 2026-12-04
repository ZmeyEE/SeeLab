"""The technique advisor: it measures the target, builds candidate flows, runs them on the picture and variants of it, and ranks them."""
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
from seelab import bootstrap                              # noqa: E402
from seelab.core import Graph, advisor, sampling          # noqa: E402

bootstrap.init()


def noisy_background():
    rng = np.random.default_rng(1)
    img = np.full((240, 320, 3), (110, 120, 115), np.uint8)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (200, 40), (260, 100), (180, 70, 30), -1)        # a blue square and a green disc that are not the target
    cv2.circle(img, (250, 180), 20, (60, 160, 60), -1)
    return img, rng


def red_disc():
    img, _ = noisy_background()
    cv2.circle(img, (80, 100), 28, (0, 0, 210), -1)
    return img, sampling.grab_cut(img, (35, 55, 125, 145))


def textured_card():
    img, rng = noisy_background()
    card = cv2.GaussianBlur(cv2.cvtColor(rng.integers(60, 200, (60, 80), np.uint8), cv2.COLOR_GRAY2BGR), (3, 3), 0)
    img[120:180, 40:120] = card
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[120:180, 40:120] = 255
    return img, mask


class ScoreTest(unittest.TestCase):
    def test_variant_score_rewards_the_target_and_punishes_other_boxes(self):
        tb = (10, 10, 29, 29)                                              # 20 x 20
        self.assertEqual(advisor.variant_score([], tb), 0.0)
        self.assertAlmostEqual(advisor.variant_score([(10, 10, 20, 20, 1.0, "")], tb), 1.0)
        self.assertAlmostEqual(advisor.variant_score([(10, 10, 20, 20, 1.0, ""), (100, 100, 20, 20, 1.0, "")], tb), 1.0 / 1.5)
        self.assertEqual(advisor.variant_score([(100, 100, 20, 20, 1.0, "")], tb), 0.0)

    def test_a_tiny_target_is_refused(self):
        img, _ = red_disc()
        m = np.zeros(img.shape[:2], np.uint8)
        m[5:8, 5:8] = 255
        with self.assertRaises(ValueError):
            advisor.analyze(img, m)

    def test_variants_move_the_mask_with_the_picture(self):
        img, mask = red_disc()
        for vimg, vmask in advisor.variants(img, mask):
            self.assertEqual(vimg.shape, img.shape)
            self.assertEqual(vmask.shape, mask.shape)
            self.assertIsNotNone(sampling.bbox(vmask))


class SuggestTest(unittest.TestCase):
    def test_a_red_disc_among_other_colors_gets_color_or_circle_first(self):
        img, mask = red_disc()
        prof, sugg = advisor.suggest(img, mask)
        self.assertGreater(prof["circularity"], 0.85)
        self.assertLess(prof["color_fpr"], 0.01)
        best = sugg[0]
        self.assertIn(best.key, ("circle", "color"))
        self.assertGreaterEqual(best.score, advisor.GOOD_SCORE)
        by = {s.key: s for s in sugg}
        self.assertFalse(by["template"].evaluated)                         # a flat disc has no texture to match: listed with the reason, not scored
        self.assertTrue(by["template"].reason)
        self.assertNotIn("deep", by)                                       # a good score means no need for deep learning

    def test_the_flow_of_a_suggestion_finds_the_target_when_inserted_into_a_graph(self):
        img, mask = red_disc()
        _, sugg = advisor.suggest(img, mask)
        s = next(x for x in sugg if x.key == "color")
        g = Graph()
        path = os.path.join(os.environ.get("TEMP", "."), "advisor_test.png")
        cv2.imencode(".png", img)[1].tofile(path)
        src = g.add_node("file", "s", {"path": path})
        ids = advisor.insert_suggestion(g, s, src.id)
        self.assertEqual(len(ids), 3)                                       # hsv, morph, contours
        out = g.run()
        boxes = out[ids[-1]][s.boxes_port]
        tb = sampling.bbox(mask)
        self.assertGreater(advisor.variant_score(boxes, tb), 0.8)
        g.close_all()

    def test_a_textured_card_can_use_a_template_and_color_is_not_offered_as_good(self):
        img, mask = textured_card()
        _, sugg = advisor.suggest(img, mask)
        by = {s.key: s for s in sugg}
        self.assertTrue(by["template"].evaluated)
        self.assertGreater(by["template"].per_variant[0], 0.9)             # on the picture it came from the template finds itself
        self.assertLess(by["template"].score, 0.9)                         # but it does not survive the scaled and rotated variants
        self.assertFalse(by["color"].evaluated)                            # the card is gray: no color to threshold

    def test_deep_learning_is_offered_when_nothing_scores_well(self):
        img, mask = textured_card()
        _, sugg = advisor.suggest(img, mask)
        self.assertEqual(sugg[-1].key, "deep")
        self.assertFalse(sugg[-1].evaluated)


if __name__ == "__main__":
    unittest.main()
