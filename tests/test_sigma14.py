"""Regression regions on the original DSC00135.HIF, in source pixels."""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial import cKDTree

from lensmap.detection import samples
from lensmap.pipeline import inspect
from lensmap.settings import SIZE, Settings


class Sigma14Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.photo = next(root.glob("made*/Sigma Art 14 mm/DSC00135.HIF"), None)
        if cls.photo is None:
            raise unittest.SkipTest("DSC00135.HIF is not distributed with the portable bundle")
        with tempfile.TemporaryDirectory() as directory:
            result = inspect([cls.photo], directory)
        inverse = cv2.invertAffineTransform(np.array(result["frames"][0]["matrix"]))
        cls.features = {}
        for kind in ("point", "polyline"):
            coordinates = np.concatenate([samples(o["geometry"]) for o in result["objects"]
                                          if o["geometry"]["type"] == kind])
            original = cv2.transform((coordinates * SIZE / 1000)[None], inverse)[0]
            cls.features[kind] = cKDTree(original)

    def test_three_visible_diagonals_near_glare(self):
        # Only visible sections. No expectation of a line through the clipped area.
        for start, end in [((1381, 1350), (1411, 1400)),
                           ((1449, 1448), (1497, 1508)),
                           ((1404, 1487), (1463, 1568))]:
            with self.subTest(start=start):
                distances, _ = self.features["polyline"].query(np.linspace(start, end, 100))
                self.assertGreaterEqual(np.mean(distances <= 3.5), .85)

    def test_manual_boundary_keeps_each_visible_section_in_one_track(self):
        settings = Settings(overrides={self.photo.name: {
            "cx": 1281, "cy": 1363, "radius": 1017.5092137174975,
        }})
        with tempfile.TemporaryDirectory() as directory:
            result = inspect([self.photo], directory, settings)
        inverse = cv2.invertAffineTransform(np.array(result["frames"][0]["matrix"]))
        tracks = []
        for obj in result["objects"]:
            if obj["category"] == "Point":
                self.assertIn(obj["evidence"][0]["area_px"], range(2, 501))
                continue
            pixels = samples(obj["geometry"]) * SIZE / 1000
            tracks.append(cKDTree(cv2.transform(pixels[None], inverse)[0]))
        for start, end in [((1381, 1350), (1411, 1400)),
                           ((1449, 1448), (1497, 1508)),
                           ((1404, 1487), (1463, 1568))]:
            reference = np.linspace(start, end, 100)
            best = max(np.mean(t.query(reference)[0] <= 3.5) for t in tracks)
            self.assertGreaterEqual(best, .85, start)

    def test_bright_pinpoints_above_glare(self):
        centers = [(1355, 1317), (1404, 1298), (1514, 1384), (1330, 1376), (1490, 1348),
                   (1306, 1333), (1390, 1283), (1546, 1311), (1578, 1338), (1530, 1359)]
        distances, _ = self.features["point"].query(centers)
        self.assertGreaterEqual(np.count_nonzero(distances <= 3.5), 9)
