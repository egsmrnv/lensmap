import unittest
import cv2
import numpy as np

from lensmap.detection import candidate, merge
from lensmap.motion import classify_motion


def series(angles, raw_points):
    frames, points = [], []
    for i, (angle, observations) in enumerate(zip(angles, raw_points)):
        matrix = cv2.getRotationMatrix2D((800, 800), angle, 1)
        frames.append(dict(id=str(i), rotation=angle, width=1600, height=1600, matrix=matrix.tolist()))
        for x, y in observations:
            p = matrix @ np.array([x, y, 1])
            points.append(candidate("Point", [p], "point", 8, 6, str(i), "estimated", 2))
    objects = merge(points)
    classify_motion(objects, frames)
    return objects


class MotionTests(unittest.TestCase):
    def test_rotating_point_and_fixed_pixel(self):
        objects = series([0, 90], [[(900, 800), (1100, 800)], [(800, 900), (1100, 800)]])
        self.assertCountEqual([o["motion"] for o in objects], ["glass", "sensor", "sensor"])
        track = next(o for o in objects if o["motion"] == "glass")
        self.assertEqual(len(track["evidence"]), 2)
        self.assertEqual(track["evidence"][0]["motion_links"][0]["angle"], 90)

    def test_center_single_and_small_angle_are_inconclusive(self):
        for angles in ([0, 90], [359, 1]):
            points = series(angles, [[(800, 800), (1100, 1000)], [(800, 800)]])
            self.assertTrue(all(o["motion"] == "unknown" for o in points))
        self.assertEqual(series([359, 1], [[(850, 800)], [(850, 802)]])[0]["motion"], "unknown")

    def test_competing_explanations_are_not_confirmed(self):
        objects = series([0, 90], [[(900, 800)], [(900, 800), (800, 900)]])
        self.assertIn("ambiguous", [o["motion"] for o in objects])
