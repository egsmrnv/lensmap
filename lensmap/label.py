"""Generate an offline, prediction-free annotation page beside a video analysis."""

import argparse
import json
from pathlib import Path


def registration(result):
    return [[f["index"], f["matrix"]] for f in result["frames"] if f["matrix"] is not None]


def write_reference(result, directory):
    template = Path(__file__).with_name("reference.html").read_text(encoding="utf-8")
    data = {
        "file": result["video"]["file"],
        "registration": registration(result),
        "frames": [
            [f["seconds"], f["images"]["original"], f["width"], f["height"], f["marker_source"]]
            for f in result["frames"]
            if f["matrix"] is not None
        ],
    }
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    (directory / "reference.html").write_text(template.replace("/*DATA*/ null", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    write_reference(json.loads(args.analysis.read_text(encoding="utf-8")), args.analysis.parent)
