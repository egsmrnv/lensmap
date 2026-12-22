import unittest

import cv2
import numpy as np

from lensmap.line_review import map_candidates
from lensmap.optics import optical_profile, review_optics


class OpticalTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((1600, 1600, 3), 50, np.uint8)
        self.inside = np.ones((1600, 1600), bool)
        self.ends = np.array([[788, 398], [812, 402]], dtype=float)

    def profile(self, color=(240, 55, 20)):
        gray = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        return optical_profile(self.image, gray, self.inside, self.ends, color) or {}

    def test_edge_must_continue_beyond_both_ends(self):
        cv2.circle(self.image, (800, 800), 400, (180, 180, 180), -1)
        self.assertEqual(self.profile()["reason"], "edge")
        self.image[:, 830:] = 50
        self.assertIsNone(self.profile()["reason"])

    def test_band_but_not_crossing_or_high_contrast_line(self):
        self.image[:] = 180
        self.assertIsNone(self.profile()["reason"])
        cv2.circle(self.image, (800, 800), 435, (105, 105, 105), 8)
        cv2.line(self.image, (788, 398), (812, 402), (193, 193, 193), 2)
        self.assertEqual(self.profile()["reason"], "band")
        cv2.line(self.image, (788, 398), (812, 402), (232, 232, 232), 2)
        self.assertIsNone(self.profile()["reason"])
        self.ends = np.array([[790, 390], [810, 410]], dtype=float)
        cv2.line(self.image, (790, 390), (810, 410), (195, 195, 195), 2)
        self.assertFalse(self.profile().get("reason"))

    def test_two_matching_colour_patches_required(self):
        self.image[390:415, 800:830] = (150, 70, 50)
        self.assertIsNone(self.profile()["reason"])
        self.image[450:480, 800:830] = (150, 70, 50)
        self.assertEqual(self.profile()["reason"], "reflection")
        for target in [(15, 145, 195), (246, 246, 246)]:
            self.assertIsNone(self.profile(target)["reason"])
        self.image[415:450, 800:830] = (150, 70, 50)
        self.assertIsNone(self.profile()["reason"])

    def test_voting_needs_consistent_rotation_pair_and_no_clear_ridge(self):
        items = [
            dict(frame=k, optics={"reason": "band"}, motion_links=[])
            for k in ["a", "b", "c"]
        ]
        obj = dict(category="Line", source="automatic", motion="glass", evidence=items)
        review_optics([obj])
        self.assertNotIn("optical_artifact", obj)
        items[0]["motion_links"] = [dict(space="glass", frame="b", angle=24)]
        items[1]["optics"]["reason"] = "edge"
        review_optics([obj])
        self.assertNotIn("optical_artifact", obj)
        items[1]["optics"]["reason"] = "band"
        items[2]["optics"] = {"reason": None, "peak": 65}
        review_optics([obj])
        self.assertNotIn("optical_artifact", obj)
        items[2].pop("optics")
        review_optics([obj])
        self.assertEqual(map_candidates([obj]), [])
        obj["keep_line"] = True
        self.assertEqual(map_candidates([obj]), [obj])
        self.assertEqual(map_candidates([obj], automatic_only=True), [])
        obj["line_group"] = "a"
        review_optics([obj])
        self.assertNotIn("optical_artifact", obj)
        self.assertEqual(len(obj["evidence"]), 3)
        self.assertEqual(map_candidates([dict(obj, source="manual", motion="manual")])[0]["source"], "manual")
