"""Metric-only unit tests. Inspection results are always based on real photos."""
import unittest

import numpy as np

from lensmap.reference import Line, compare_geometry


def line(name, start, end):
    return Line(name, np.array([start, end], dtype=float))


class ReferenceComparisonTests(unittest.TestCase):
    def test_exact_reversed_match(self):
        reference = [line("r", (100, 100), (150, 100))]
        candidate = [line("d", (150, 100), (100, 100))]
        comparison = compare_geometry(reference, candidate)
        result = comparison["at_tolerance"]["5"]
        self.assertEqual(comparison["reference_lines"][0]["nearby_candidate_ids"]["5"], ["d"])
        self.assertEqual(result["reference_length_fraction_near_candidates"], 1)
        self.assertEqual(result["candidate_length_fraction_near_reference"], 1)
        self.assertEqual(result["reference_lines_at_least_half_covered"], 1)

    def test_crossing_is_not_parallel_match(self):
        reference = [line("r", (100, 100), (150, 100))]
        candidate = [line("d", (125, 75), (125, 125))]
        result = compare_geometry(reference, candidate)["at_tolerance"]["20"]
        self.assertEqual(result["reference_length_fraction_near_candidates"], 0)

    def test_tolerance_and_partial_extent(self):
        reference = [line("r", (100, 100), (200, 100))]
        candidate = [line("d", (100, 108), (140, 108))]
        result = compare_geometry(reference, candidate)["at_tolerance"]
        self.assertEqual(result["5"]["reference_length_fraction_near_candidates"], 0)
        self.assertGreater(result["10"]["reference_length_fraction_near_candidates"], .4)
        self.assertLess(result["10"]["reference_length_fraction_near_candidates"], .5)
        self.assertEqual(result["10"]["candidate_length_fraction_near_reference"], 1)

    def test_empty_reference_is_not_negative_truth(self):
        candidate = [line("d", (100, 100), (150, 100))]
        result = compare_geometry([], candidate)["at_tolerance"]["10"]
        self.assertIsNone(result["reference_length_fraction_near_candidates"])
        self.assertIsNone(result["candidate_length_fraction_near_reference"])

    def test_no_detected_lines_means_zero_reference_overlap(self):
        reference = [line("r", (100, 100), (150, 100))]
        result = compare_geometry(reference, [])["at_tolerance"]["10"]
        self.assertEqual(result["reference_length_fraction_near_candidates"], 0)
        self.assertIsNone(result["candidate_length_fraction_near_reference"])


if __name__ == "__main__":
    unittest.main()
