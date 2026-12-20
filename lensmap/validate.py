"""Process the bundled real series and record candidate counts and coverage."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

from .pipeline import inspect, EXTENSIONS
from .settings import Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/validation"))
    parser.add_argument("--input", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in sorted(args.input.glob("made*/Sigma*")):
        if not folder.is_dir():
            continue
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p.stem != "scratch-map")
        destination = args.output / folder.name
        result = inspect(paths, destination, Settings(), lambda i, n, name: print(folder.name, i + 1, n, name, flush=True))
        reference = ET.parse(folder / "scratch-map.svg").getroot()
        group = next(g for g in reference if g.attrib.get("id") == "scratches")
        row = {
            "series": folder.name, "photographs": len(paths),
            "reference_lines": len(group), "candidate_counts": result["counts"],
            "usable_area_fraction": result["usable_area_fraction"],
            "review_frames": sum(f["quality"] == "review" for f in result["frames"]),
            "excluded_frames": sum(f["quality"] == "excluded" for f in result["frames"]),
        }
        with Image.open(destination / "map.png") as png:
            assert png.size == (2000, 2000) and png.mode == "RGBA"
        ids = [item["id"] for item in result["objects"]]
        assert len(ids) == len(set(ids))
        for item in result["objects"]:
            assert item["evidence"] and item["geometry"]["points"]
            assert all(e["frame"] in {f["id"] for f in result["frames"]} for e in item["evidence"])
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
