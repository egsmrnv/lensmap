import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
from PIL import Image

from lensmap.detection import candidate
from lensmap.evaluate import evaluate
from lensmap.export import save_exports
from lensmap.line_review import line_groups, map_candidates, review_lines
from lensmap.settings import Settings
from lensmap.video import features


def segment(key, start, end, *, pattern="ridge", frames=("a", "b"), motion="glass"):
    obj = candidate("Line", [start, end], "polyline", 15, 5, frames[0], "estimated")
    obj.update(id=key, motion=motion)
    first = obj["evidence"][0]
    obj["evidence"] = [dict(first, frame=frame, line_profile={"pattern": pattern}) for frame in frames]
    return obj


class LineReviewTests(unittest.TestCase):
    def test_beads_are_not_a_line_and_point_detection_still_runs(self):
        image = np.full((1600, 1600, 3), 30, np.uint8)
        for x in range(400, 500, 6):
            cv2.circle(image, (x, 800), 2, (180, 180, 180), -1)
        cv2.line(image, (400, 850), (510, 850), (95, 95, 95), 2)
        cv2.circle(image, (470, 850), 2, (145, 145, 145), -1)
        frame = dict(id="a", matrix=np.eye(2, 3).tolist(), quality="estimated")
        items, *_ = features(image, frame, Settings())
        lines = [o["evidence"][0]["line_profile"] for o in items if o["category"] == "Line"]
        self.assertCountEqual([p["pattern"] for p in lines], ["chain", "ridge"])
        self.assertGreater(sum(o["category"] == "Point" for o in items), 5)

    def test_majority_vote_preserves_ties_and_manual_edits(self):
        spot = segment("spot", [400, 400], [420, 400], pattern="spot")
        line = segment("line", [440, 400], [460, 400], pattern="chain")
        line["evidence"][0]["line_profile"]["pattern"] = "ridge"
        manual = segment("manual", [480, 400], [500, 400], pattern="spot", motion="manual")
        manual["source"] = "manual"
        objects = [spot, line, manual]
        review_lines(objects)
        self.assertEqual(spot["line_pattern"], "spot")
        self.assertEqual(map_candidates(objects), [line, manual])
        self.assertEqual(len(spot["evidence"]), 2)

    def test_restored_spot_does_not_change_automatic_precision(self):
        spot = segment("spot", [400, 400], [420, 400], pattern="spot")
        review_lines([spot])
        spot["keep_line"] = True
        self.assertEqual(map_candidates([spot]), [spot])
        result = evaluate([spot], [spot["geometry"]["points"]])
        self.assertEqual(result["fn"], 1)
        self.assertIsNone(result["precision"])

    def test_neighbours_join_without_drawing_across_gap(self):
        parts = [segment("long", [400, 400], [480, 400]), segment("short", [540, 400], [494, 400])]
        review_lines(parts)
        self.assertEqual(list(line_groups(parts)), ["long"])
        self.assertEqual(evaluate(parts, [[[250, 250], [337.5, 250]]])["tp"], 1)
        self.assertEqual(evaluate(parts, [[[250, 250], [337.5, 250]]])["fp"], 0)
        with tempfile.TemporaryDirectory() as directory:
            save_exports(dict(objects=parts, settings=Settings().to_dict()), directory)
            svg = ElementTree.parse(Path(directory) / "map.svg").getroot()
            self.assertEqual(len(svg[0]), 1)
            self.assertEqual(svg[0][0].get("d").count("M"), 2)
            with Image.open(Path(directory) / "map.png") as image:
                self.assertEqual(image.getpixel((609, 500))[3], 0)
                self.assertTrue(image.getpixel((560, 500))[3])

    def test_parallel_crossing_far_and_unconfirmed_stay_separate(self):
        for other in [
            segment("b", [430, 405], [510, 405]),
            segment("b", [482, 400], [520, 430]),
            segment("b", [520, 400], [600, 400]),
            segment("b", [482, 400], [560, 400], motion="unknown"),
            segment("b", [482, 400], [560, 400], motion="sensor"),
            segment("b", [490, 400], [560, 400], frames=("a", "c")),
            segment("b", [482, 400], [560, 400], frames=("c", "d")),
        ]:
            items = [segment("a", [400, 400], [480, 400]), other]
            review_lines(items)
            self.assertEqual(len(line_groups(items)), 2, other)

    def test_different_frames_require_repeatable_overlap(self):
        parts = [
            segment("a", [400, 400], [480, 400]),
            segment("b", [460, 401], [530, 401], frames=("c", "d")),
        ]
        review_lines(parts)
        self.assertEqual(len(line_groups(parts)), 1)
        parts[1]["evidence"] = parts[1]["evidence"][:1]
        review_lines(parts)
        self.assertEqual(len(line_groups(parts)), 2)
