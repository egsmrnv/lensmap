"""Run reproducible checks on the bundled real photos and approximate SVG maps."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from .pipeline import inspect, EXTENSIONS
from .reference import compare_reference
from .settings import CATEGORIES, Settings


PROFILES = {
    "single": (5, 6),
    "baseline": (5, 6),
    "unfiltered": (5, 6),
    "strong-lines": (10, 6),
    "sensitive-points": (5, 4),
    "strong-lines-sensitive-points": (10, 4),
}


def check_inspection(result, directory, paths):
    frames = result["frames"]
    objects = result["objects"]
    assert len(frames) == len(paths)
    assert [frame["name"] for frame in frames] == [path.name for path in paths]
    frame_ids = {frame["id"] for frame in frames if "aligned" in frame["images"]}
    ids = [item["id"] for item in objects]
    assert len(ids) == len(set(ids))
    counts = Counter(item["category"] for item in objects)
    assert result["counts"] == {category: counts[category] for category in CATEGORIES}
    assert 0 <= result["usable_area_fraction"] <= 1
    for frame in frames:
        for image in frame["images"].values():
            assert (directory / image).is_file(), image
    for item in objects:
        points = np.asarray(item["geometry"]["points"])
        assert np.isfinite(points).all() and points.ndim == 2 and points.shape[1] == 2
        assert len(points) >= (2 if item["geometry"]["type"] == "polyline" else 1)
        assert np.all(np.linalg.norm(points - [500, 500], axis=1) <= 480.5)
        assert item["evidence"] and 0 <= item["confidence"] <= 1
        assert all(e["frame"] in frame_ids for e in item["evidence"])
    links = set()
    for item in objects:
        if item["category"] != "Point":
            continue
        spaces = set()
        for evidence in item["evidence"]:
            for link in evidence.get("motion_links", []):
                space = link["space"]
                assert space in ("glass", "sensor") and link["angle"] >= 12
                assert evidence["frame"] != link["frame"]
                assert (item["id"] == link["id"]) == (space == "glass")
                spaces.add(space)
                links.add((item["id"], evidence["frame"], link["id"], link["frame"], space))
        assert item["motion"] == ("ambiguous" if len(spaces) > 1 else next(iter(spaces), "unknown"))
    assert all((b, fb, a, fa, space) in links for a, fa, b, fb, space in links)
    with Image.open(directory / "map.png") as png:
        assert png.size == (2000, 2000) and png.mode == "RGBA"
        assert png.getpixel((0, 0))[3] == 0
    svg = ET.parse(directory / "map.svg").getroot()
    assert svg.get("viewBox") == "0 0 1000 1000"
    assert {group.get("id") for group in svg} == {category.lower() for category in CATEGORIES}
    assert {obj.get("id") for group in svg for obj in group} == set(ids)



def check_profiles(destinations):
    """Test threshold independence and mask monotonicity on identical photos."""
    checks = []
    for (name_a, path_a), (name_b, path_b) in combinations(destinations, 2):
        a = json.loads((path_a / "analysis.json").read_text())
        b = json.loads((path_b / "analysis.json").read_text())
        assert [f["name"] for f in a["frames"]] == [f["name"] for f in b["frames"]]
        threshold_a, threshold_b = [(r["settings"]["line_threshold"], r["settings"]["line_low_ratio"]) for r in (a, b)]
        assert a["usable_area_fraction"] == b["usable_area_fraction"]
        for frame_a, frame_b in zip(a["frames"], b["frames"]):
            for key in ("matrix", "quality"):
                assert frame_a.get(key) == frame_b.get(key)
            if "line_candidates" not in frame_a["images"]:
                assert "line_candidates" not in frame_b["images"]
                continue
            with Image.open(path_a / frame_a["images"]["line_candidates"]) as image:
                mask_a = np.asarray(image) > 0
            with Image.open(path_b / frame_b["images"]["line_candidates"]) as image:
                mask_b = np.asarray(image) > 0
            if threshold_a == threshold_b:
                assert np.array_equal(mask_a, mask_b), frame_a["name"]
            else:
                lower, higher = (mask_a, mask_b) if threshold_a < threshold_b else (mask_b, mask_a)
                assert not np.any(higher & ~lower), frame_a["name"]
        identical_lines = None
        if threshold_a == threshold_b:
            objects_a = {obj["id"]: obj for obj in a["objects"] if obj["geometry"]["type"] == "polyline"}
            objects_b = {obj["id"]: obj for obj in b["objects"] if obj["geometry"]["type"] == "polyline"}
            assert objects_a == objects_b, "Point threshold changed line geometry or evidence"
            identical_lines = True
        checks.append({
            "profiles": [name_a, name_b],
            "same_registration_and_usable_coverage": True,
            "line_mask_monotonic_or_identical": True,
            "identical_line_objects_at_fixed_line_threshold": identical_lines,
        })
    return checks


def summarize(folder, paths, result, comparison, profile):
    return {
        "series": folder.name,
        "profile": profile,
        "filter_point_noise": result["settings"]["filter_point_noise"],
        "exposure_medians": {
            key: round(float(np.median([f["exposure"][key] for f in result["frames"] if "exposure" in f])), 5)
            for key in ("black_fraction", "near_clip_fraction", "glare_fraction")
            if any("exposure" in f for f in result["frames"])
        },
        "photographs": len(paths),
        "line_threshold": result["settings"]["line_threshold"],
        "point_threshold": result["settings"]["point_threshold"],
        "reference_lines": comparison["reference_lines"],
        "candidate_counts": result["counts"],
        "point_motion": Counter(o["motion"] for o in result["objects"] if o["category"] == "Point"),
        "usable_area_fraction": result["usable_area_fraction"],
        "review_frames": sum(f["quality"] == "review" for f in result["frames"]),
        "excluded_frames": sum(f["quality"] == "excluded" for f in result["frames"]),
        "line_low_threshold": result["settings"]["line_low_ratio"] * result["settings"]["line_threshold"],
        "all_line_comparison": comparison["all_lines"]["at_tolerance"],
        "diagnostic_support": comparison["diagnostics"],
    }


def percent(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def write_summary(directory, rows):
    (directory / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    report = [
        "# Проверка на реальных фотографиях",
        "",
        "Координатная близость к независимым картам. Метрики условны из-за приблизительного совмещения и неполноты эталонов. Допуск 10 единиц viewBox и 30° по направлению. Для пустой карты доли не определены.",
        "",
        "| Серия | Профиль | Пороги Л/Т | Эталон | Линии | Point | Длина эталона рядом с линиями | Длина линий рядом с эталоном | Эталон рядом с маской линий (5) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        counts = row["candidate_counts"]
        metric = row["all_line_comparison"]["10"]
        report.append(
            f"| {row['series']} | {row['profile']} | {row['line_low_threshold']:g}–{row['line_threshold']}/{row['point_threshold']} | {row['reference_lines']} | "
            f"{counts['Line']} | {counts['Point']} | "
            f"{percent(metric['reference_length_fraction_near_candidates'])} | "
            f"{percent(metric['candidate_length_fraction_near_reference'])} | "
            f"{percent(row['diagnostic_support']['reference_length_near_line_response'])} |"
        )
    report.extend(["", "Полные метрики допусков 5, 10 и 20, все линейные кандидаты и покадровые данные сохранены в JSON. В SVG-сопоставлении бирюзовые линии — эталон, оранжевые — найденные линии."])
    report.extend([
        "", "## Движение точек", "",
        "Количество объектов карты. Совпадение координат само по себе не доказывает происхождение точки.", "",
        "| Серия | Профиль | Со стеклом | На месте в кадре | Противоречия | Мало данных | Кадров с сомнительной привязкой |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        counts = row["point_motion"]
        report.append(
            f"| {row['series']} | {row['profile']} | {counts.get('glass', 0)} | {counts.get('sensor', 0)} | "
            f"{counts.get('ambiguous', 0)} | {counts.get('unknown', 0)} | {row['review_frames']} |"
        )
    (directory / "summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/validation"))
    parser.add_argument("--input", type=Path, default=Path.cwd())
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["baseline"])
    parser.add_argument("--series", nargs="+", help="Exact folder names, for example 'Sigma Art 20 mm'")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folders = [folder for folder in sorted(args.input.glob("made*/Sigma*"))
               if folder.is_dir() and (folder / "scratch-map.svg").exists()
               and (args.series is None or folder.name in args.series)]
    if not folders:
        parser.error("No reference series found")
    if args.series and set(args.series) != {folder.name for folder in folders}:
        parser.error("One or more requested reference series were not found")

    rows = []
    completed = {folder.name: [] for folder in folders}
    for profile in dict.fromkeys(args.profiles):
        line_threshold, point_threshold = PROFILES[profile]
        settings = Settings(line_low_ratio=1 if profile == "single" else .8,
                            filter_point_noise=profile != "unfiltered",
                            line_threshold=line_threshold, point_threshold=point_threshold)
        for folder in folders:
            paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p.stem != "scratch-map")
            destination = args.output / folder.name if args.profiles == ["baseline"] else args.output / profile / folder.name
            result = inspect(paths, destination, settings, lambda i, n, name: print(profile, folder.name, i + 1, n, name, flush=True))
            check_inspection(result, destination, paths)
            comparison = compare_reference(folder / "scratch-map.svg", result, destination)
            (destination / "reference-comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False))
            row = summarize(folder, paths, result, comparison, profile)
            rows.append(row)
            completed[folder.name].append((profile, destination))
            write_summary(args.output, rows)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    checks = {name: check_profiles(destinations) for name, destinations in completed.items()}
    (args.output / "profile-checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
