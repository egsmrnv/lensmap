import unittest

import cv2
import numpy as np

from lensmap.detection import candidate, merge
from lensmap.evaluate import evaluate
from lensmap.settings import Settings
from lensmap.tracking import BINS, follow, register, select_frames
from lensmap.video import coverage_map, features, line_motion


def track():
    return dict(
        seconds=np.arange(9) / 25,
        width=1600,
        height=1600,
        radius=768,
        angle=np.arange(9) * 10.0 + 350,
        xy=np.full((9, 2), 800.0),
        good=np.array([1, 1, 1, 0, 0, 0, 1, 1, 1], bool),
        distance=np.full(9, 740.0),
        focus=np.ones(9),
    )


class TrackingTests(unittest.TestCase):
    def test_cross_zero_stationary_glint_and_occlusion(self):
        p = np.zeros((90, BINS), np.float32)
        p[:, 100] = 50
        for i in range(90):
            if not 37 <= i < 53:
                p[i, (690 + i) % BINS] = 3
        angle, seen = follow(p)
        self.assertLess(abs((angle[-1] - angle[0]) - 44.5), 2)
        self.assertFalse(seen[40])
        self.assertTrue(seen[60])
        self.assertAlmostEqual(angle[45], 367.5, delta=0.1)

    def test_manual_correction_in_gap_preserves_neighbouring_track(self):
        settings = Settings(
            video_frames=4,
            overrides={
                "video-000004": {"rotation": 36, "radius": 730, "cx": 802},
                "video-000008": {"radius": 750, "cx": 806},
            },
        )
        data = track()
        frames = register(data, settings)
        self.assertAlmostEqual(frames[4]["rotation"], 396)
        self.assertAlmostEqual(frames[3]["rotation"], 383)
        self.assertEqual(frames[2]["rotation"], 370)
        self.assertEqual(frames[6]["cx"], 804)
        self.assertEqual(frames[6]["radius"], 740)
        self.assertIn(4, select_frames(frames, data, settings))
        self.assertEqual(frames[4]["quality"], "manual")
        self.assertEqual(frames[5]["quality"], "review")

    def test_no_marker_does_not_create_fake_rotation(self):
        data = track()
        data["good"][:] = False
        self.assertTrue(all(f["matrix"] is None for f in register(data, Settings())))
        frames = register(data, Settings(overrides={"video-000004": {"marker2": [1200, 800]}}))
        self.assertAlmostEqual(frames[4]["rotation"], 90)
        self.assertEqual(frames[3]["marker_source"], "interpolated")

    def test_rotating_scratch_and_stationary_line(self):
        frames = []
        items = []
        for i, angle in enumerate([0, 30, 60]):
            m = cv2.getRotationMatrix2D((800, 800), angle, 1)
            frames.append(dict(id=str(i), quality="estimated", rotation=angle, matrix=m.tolist()))
            # One observation stays fixed on glass, one in camera pixels.
            static = cv2.transform(np.float32([[[1000, 900], [1060, 960]]]), m)[0]
            for pts in ([[420, 580], [470, 630]], static):
                items.append(candidate("Line", pts, "polyline", 10, 5, str(i), "estimated"))
        result = merge(items)
        line_motion(result, frames)
        self.assertCountEqual([o["motion"] for o in result], ["glass", "sensor", "sensor", "sensor"])
        self.assertEqual(len(result[0]["evidence"]), 3)

    def test_glare_and_ring_tangent(self):
        image = np.full((1600, 1600, 3), 38, np.uint8)
        cv2.circle(image, (800, 800), 270, (250, 250, 250), 2)
        cv2.line(image, (310, 470), (430, 560), (190, 190, 190), 2)
        cv2.circle(image, (1090, 1100), 45, (255, 255, 255), -1)
        frame = dict(matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], quality="estimated", id="1")
        items, _, usable, _, _, _ = features(image, frame, Settings())
        self.assertFalse(usable[1100, 1090])
        self.assertEqual(sum(o["category"] == "Line" for o in items), 1)

    def test_coverage_requires_separated_views(self):
        mask = np.ones((1600, 1600), bool)
        self.assertEqual(coverage_map({0: mask, 1: mask, 23: mask})[0, 0], 1)
        self.assertEqual(coverage_map({0: mask, 3: mask, 6: mask})[0, 0], 3)

    def test_metrics_count_duplicates_and_misses(self):
        line = [[50, 200], [120, 100]]
        item = {"category": "Line", "motion": "glass", "geometry": {"points": line}}
        result = evaluate([item, item], [line, [[500, 500], [510, 520]]])
        self.assertEqual(result, dict(tp=1, fp=1, fn=1, precision=0.5, recall=0.5))
        self.assertIsNone(evaluate([], [])["precision"])
        self.assertIsNone(evaluate([], [])["recall"])
