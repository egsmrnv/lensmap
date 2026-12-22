import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from lensmap.geometry import estimate
from lensmap.server import analyze_sample, get_samples
from lensmap.settings import Settings
from lensmap.tracking import capture, combine_tracks, register


class MarkerTests(unittest.TestCase):
    def test_video_catalog_only(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LENSMAP_VIDEO_DIR=root):
            for name in ["sigmaart-14.mov", "test.MP4", "a.m4v", "photo.png", ".tmp.mov"]:
                (Path(root) / name).touch()
            (Path(root) / "folder.mov").mkdir()
            self.assertEqual([s["name"] for s in get_samples()], ["a.m4v", "sigmaart-14.mov", "test.MP4"])
            with patch("lensmap.server.create_job") as create:
                analyze_sample("test.MP4", "{}")
                self.assertEqual(create.call_args.args[0], [Path(root) / "test.MP4"])

    def test_wrap_loss_and_disagreement(self):
        primary = dict(angle=np.array([358, 359, 360, 361, 362.]), good=np.array([1, 1, 0, 1, 1], bool))
        second = dict(angle=np.array([89, 89, 90, 130, 92.]), good=np.array([1, 0, 1, 1, 1], bool))
        angles, valid, error = combine_tracks(primary, second, 90)
        np.testing.assert_allclose(angles, [358.5, 359, 360, 361, 362])
        np.testing.assert_array_equal(valid, [True, True, True, False, True])
        self.assertEqual(error[3], 39)

    def test_single_photo_marker_ignores_inactive_correction(self):
        settings = Settings(photo_marker_count=1, overrides={"photo": {
            "cx": 400, "cy": 400, "radius": 240, "marker1": [700, 400], "marker2": [400, 700],
        }})
        frame, _, _ = estimate(np.zeros((800, 800, 3), np.uint8), settings, "photo")
        self.assertEqual(frame["markers"], [[700, 400], None])
        self.assertAlmostEqual(frame["rotation"], 90)

    def test_invalid_counts(self):
        for value in [True, 0, 3, 1.2]:
            with self.assertRaises(ValueError):
                Settings(video_marker_count=value)
        with self.assertRaises(ValueError):
            Settings(video_marker_count=2, video_secondary_angle=-1)

    @staticmethod
    def movie(path):
        # Clockwise with two different marks, each missing for part of the turn.
        for i in range(90):
            frame = np.full((540, 540, 3), 35, np.uint8)
            for offset, color, lost in [(0, (185,156,50), range(25, 40)),
                                        (90, (50,64,232), range(60,75))]:
                if i not in lost:
                    a = np.radians(2*i + offset)
                    x, y = np.rint(270 + 214*np.array([np.sin(a), -np.cos(a)])).astype(int)
                    cv2.circle(frame, (x,y), 8, color, -1)
            yield i, i / 25, frame, 90

    @patch("lensmap.tracking.rings", return_value=np.array([270., 270.]))
    def test_both_colours_and_alternating_occlusion(self, rings):
        config = Settings(video_marker_count=2, video_secondary_angle=90)
        with patch("lensmap.tracking.decode", self.movie):
            track = capture("test", config)
        frames = register(track, config)
        for i in (10, 32, 67, 80):
            self.assertEqual(frames[i]["marker_source"], "tracked")
            self.assertAlmostEqual((frames[i]["rotation"] - 2*i + 180) % 360 - 180, 0, delta=1.5)
        self.assertEqual(frames[32]["marker_sources"], ["tracked", "missing"])
        self.assertEqual(frames[67]["marker_sources"], ["missing", "tracked"])
        self.assertLess(frames[10]["marker_disagreement"], 2)
        config.overrides = {"video-000032": {"marker1": [270,484]}}
        edited = register(track, config)
        self.assertAlmostEqual(edited[32]["rotation"] % 360, 90)
        self.assertEqual(edited[32]["marker_sources"], ["manual","missing"])
        self.assertEqual(edited[32]["markers"][0], [270,484])

    @patch("lensmap.tracking.rings", return_value=np.array([270., 270.]))
    def test_separate_click_samples(self, rings):
        config = Settings(video_marker_count=2, video_secondary_angle=90,
                          video_marker="video-000000", video_secondary_sample="video-000000",
                          overrides={"video-000000": {"marker2": [270, 56], "marker1": [484, 270]}})
        with patch("lensmap.tracking.decode", self.movie):
            track = capture("test", config)
        frames = register(track, config)
        self.assertEqual(frames[0]["marker_sources"], ["manual","manual"])
        self.assertEqual(track["tracks"][1]["rgb"], [232,64,50])
        self.assertEqual(frames[0]["rotation"] % 360, 0)
        config.video_secondary_angle = 180
        with self.assertRaises(ValueError):
            register(track, config)
