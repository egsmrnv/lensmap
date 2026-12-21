import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from lensmap.label import write_reference
from lensmap.settings import Settings
from lensmap.tracking import BINS, capture, follow, register, sampled_profile


class SampleTests(unittest.TestCase):
    def test_dot_tape_and_neutral_marks(self):
        center = np.array([180.0, 180.0])
        for color, background in [
            ((25, 20, 215), 35),
            ((19, 190, 60), 80),
            ((240,) * 3, 35),
            ((10,) * 3, 190),
        ]:
            with self.subTest(color=color):
                image = np.full((360, 360, 3), background, np.uint8)
                cv2.circle(image, (330, 180), 4, color, -1)
                cv2.rectangle(image, (170, 65), (190, 90), color, -1)
                profile, distances = sampled_profile(image, center, np.array(color, dtype=float), 150)
                self.assertGreater(profile.max(), 1)
                self.assertLessEqual(min(profile.argmax(), BINS - profile.argmax()), 2)
                self.assertLessEqual(abs(distances[0] - 150), 5)

    def test_anchor_chooses_weaker_moving_mark(self):
        profiles = np.zeros((60, BINS))
        for i, p in enumerate(profiles):
            p[60 + i] = 3
            p[440 + i] = 2
        angles, good = follow(profiles, (30, 470))
        self.assertTrue(good.all())
        self.assertAlmostEqual(angles[5], 222.5, delta=0.2)
        self.assertAlmostEqual(angles[-6], 247, delta=0.2)

    def test_sample_read_from_original_and_position_fixed(self):
        def movie(path):
            for i in range(20):
                im = np.full((540, 540, 3), 40, np.uint8)
                x, y = (
                    (270 + 210 * np.array([np.cos(np.deg2rad(i)), np.sin(np.deg2rad(i))])).round().astype(int)
                )
                cv2.rectangle(im, (x - 4, y - 8), (x + 4, y + 8), (20, 40, 220), -1)
                yield i, i / 25, im, 20

        with patch("lensmap.tracking.decode", movie):
            s = Settings(video_marker="video-000000", overrides={"video-000000": {"marker2": [480, 270]}})
            frames = register(capture("input", s), s)
            self.assertEqual(frames[0]["marker_source"], "manual")
            np.testing.assert_allclose(frames[0]["markers"][1], [480, 270])
            self.assertAlmostEqual(frames[15]["rotation"], 105, delta=1.5)
            with self.assertRaises(ValueError):
                capture(
                    "input",
                    Settings(
                        video_marker="video-000030", overrides={"video-000030": {"marker2": [480, 270]}}
                    ),
                )


class ReviewTests(unittest.TestCase):
    def test_no_predictions_or_executable_file_name_on_blind_page(self):
        data = {
            "video": {"file": "</script><script>junk.mov"},
            "objects": [{"id": "hidden-id"}],
            "frames": [
                dict(
                    index=10,
                    matrix=[[1, 0, 0], [0, 1, 0]],
                    seconds=0.4,
                    width=100,
                    height=100,
                    marker_source="manual",
                    images={"original": "a.png", "aligned": "prediction.jpg"},
                )
            ],
        }
        with tempfile.TemporaryDirectory() as path:
            write_reference(data, Path(path))
            html = (Path(path) / "reference.html").read_text()
            self.assertNotIn("hidden-id", html)
            self.assertNotIn("prediction.jpg", html)
            self.assertNotIn("</script><script>", html)
            self.assertIn("a.png", html)

    def test_review_has_unique_objects_and_direct_links(self):
        with (Path(__file__).resolve().parents[1] / "docs/sigma14-review.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({row["id"] for row in rows}), 131)
        base = {r["number"] for r in rows if not r["related"]}
        for row in rows:
            if row["related"]:
                self.assertIn(row["related"], base)
                self.assertIn(row["label"], ["Повтор", "Фрагмент"])
