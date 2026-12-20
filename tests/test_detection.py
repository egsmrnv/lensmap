import unittest

import numpy as np

from lensmap.detection import line_components
from lensmap.geometry import estimate, marker_candidates
from lensmap.settings import Settings


class HysteresisTests(unittest.TestCase):
    def test_weak_tail_and_diagonal_survive_but_gap_stops_growth(self):
        response = np.array([[5, 4, 0, 0, 4],
                             [0, 0, 4, 3.99, 4]], dtype=np.float32)
        mask, _, _, ids = line_components(response, 5, .8)
        np.testing.assert_array_equal(mask, [[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]])
        self.assertEqual(len(ids), 1)

    def test_single_threshold_and_no_seed(self):
        response = np.array([[1, 4, 5, 6]], dtype=np.float32)
        np.testing.assert_array_equal(line_components(response, 5, 1)[0], response >= 5)
        self.assertFalse(line_components(response, 7, .5)[0].any())

    def test_invalid_ratios(self):
        for ratio in (0, .49, 1.1):
            with self.assertRaises(ValueError):
                Settings(line_low_ratio=ratio)


class MarkerTests(unittest.TestCase):
    def test_non_default_hue(self):
        image = np.zeros((320, 320, 3), np.uint8)
        image[22:40, 151:169, 1] = 255
        self.assertFalse(marker_candidates(image, "#ff0000", 20))
        self.assertTrue(marker_candidates(image, "#00ff00", 20))

    def test_clicks_control_rotation_only_for_that_file(self):
        image = np.zeros((800, 800, 3), np.uint8)
        settings = Settings(overrides={"a": {
            "cx": 380, "cy": 400, "radius": 230,
            "marker1": [700, 400], "marker2": [60, 400],
        }})
        info, matrix, _ = estimate(image, settings, "a")
        self.assertEqual(info["quality"], "manual")
        self.assertAlmostEqual(info["rotation"], 90)
        np.testing.assert_allclose(matrix @ [380, 400, 1], [800, 800])
        self.assertEqual(info["markers"], [[700, 400], [60, 400]])
        self.assertIsNone(estimate(image, settings, "b")[1])


if __name__ == "__main__":
    unittest.main()
