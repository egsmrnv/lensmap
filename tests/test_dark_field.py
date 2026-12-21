"""Dark-field controls and a regression on the selected Sigma 35 mm region."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from scipy.spatial import cKDTree

from lensmap.detection import DISC, detect, point_support, samples
from lensmap.pipeline import inspect
from lensmap.settings import Settings, SIZE


class DarkFieldTests(unittest.TestCase):
    def test_native_neighbors_must_stand_out_from_noise(self):
        patch = np.zeros((15, 15), np.uint8)
        patch[7, 7] = 80
        self.assertFalse(point_support(patch, 7, 7, 1)["supported"])
        patch[7, 8] = 45
        self.assertTrue(point_support(patch, 7, 7, 1)["supported"])
        patch[7, 7:9] = 10, 9
        self.assertTrue(point_support(patch, 7, 7, 1)["supported"])
        # Same central contrast, with a larger background variation.
        noisy = np.where(np.indices(patch.shape).sum(axis=0) % 2, 35, 45).astype(np.uint8)
        noisy[6:9, 6:9] = 40 + patch[6:9, 6:9]
        self.assertFalse(point_support(noisy, 7, 7, 1)["supported"])

    def test_faint_line_and_spot_on_black(self):
        gray = np.zeros((SIZE, SIZE), np.uint8)
        gray[700:702, 800:802] = 22
        cv2.line(gray, (810, 800), (970, 845), 14, 1)
        coverage = DISC.copy()
        coverage[690:710, 740:760] = False
        gray[700:702, 750:752] = 22
        objects, _, mask = detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), coverage,
                                  Settings(), "a", "estimated")
        self.assertTrue(mask[750, 750])
        self.assertFalse(mask[700, 750])
        points = [o for o in objects if o["category"] == "Point"]
        self.assertEqual(len(points), 1)
        np.testing.assert_allclose(samples(points[0]["geometry"])[0] * SIZE / 1000,
                                   [800.5, 700.5], atol=1)
        lines = [samples(o["geometry"]) * SIZE / 1000 for o in objects if o["category"] == "Line"]
        reference = np.linspace([810, 800], [970, 845], 100)
        self.assertGreater(np.mean(cKDTree(np.concatenate(lines)).query(reference)[0] < 3), .95)

    def test_noise_only(self):
        for sigma in (1, 3, 8):
            gray = np.random.default_rng(811).normal(0, sigma, DISC.shape).clip(0, 255).astype(np.uint8)
            objects, _, _ = detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), DISC,
                                   Settings(point_threshold=3), "noise", "estimated")
            self.assertEqual(objects, [], sigma)


class Sigma35Tests(unittest.TestCase):
    def test_selected_dark_spots_and_isolated_pixel(self):
        root = Path(__file__).resolve().parents[1]
        photo = next(root.glob("made*/Sigma Art 35 mm/DSC00209.HIF"), None)
        if photo is None:
            self.skipTest("DSC00209.HIF is not distributed with the portable bundle")
        # Original photo coordinates, independent of the aligned image size.
        spots = [(1314, 1167), (1336, 1172), (1338, 1107), (1248, 1090),
                 (1445, 1265), (1435, 1283), (1452, 1217), (1421, 1001),
                 (1357, 1097), (1375, 1181), (1491, 1207), (1522, 1182),
                 (1270, 1074), (1363, 1050), (1525, 1051), (1451, 1148),
                 (1340, 1185), (1408, 1229)]
        settings = Settings(overrides={photo.name: {
            "cx": 1458, "cy": 1419, "radius": 563.6026969417375,
        }}, line_threshold=16.5, line_low_ratio=1, point_threshold=3)
        for enabled in (True, False):
            settings.filter_point_noise = enabled
            with TemporaryDirectory() as out:
                result = inspect([photo], out, settings)
            frame = result["frames"][0]
            self.assertGreater(frame["exposure"]["black_fraction"], .9)
            inverse = cv2.invertAffineTransform(np.array(frame["matrix"]))
            points = [o for o in result["objects"] if o["category"] == "Point"]
            centers = np.array([o["geometry"]["points"][0] for o in points]) * SIZE / 1000
            tree = cKDTree(cv2.transform(centers[None], inverse)[0])
            distances, indices = tree.query(spots)
            self.assertEqual(len(set(indices)), len(spots))
            self.assertLess(max(distances), 4)
            distance, idx = tree.query([1324, 1162])
            if enabled:
                self.assertGreater(distance, 4)
            else:
                self.assertLess(distance, 2)
                self.assertFalse(points[idx]["evidence"][0]["native_support"]["supported"])
