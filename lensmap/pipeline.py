"""End-to-end inspection and intermediate files, using only local images."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import pillow_heif

from .geometry import estimate
from .motion import classify_motion
from .detection import DISC, detect, merge
from .settings import SIZE, CATEGORIES, Settings
from .export import save_exports

pillow_heif.register_heif_opener()
EXTENSIONS = {".hif", ".heif", ".heic", ".jpg", ".jpeg", ".png"}


def write_image(path, image):
    Image.fromarray(image).save(path, compress_level=1)


def inspect(paths, directory, settings=None, progress=None):
    settings = settings or Settings()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frames, all_candidates = [], []
    combined_max = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    brightest = np.zeros((SIZE, SIZE), dtype=np.uint8)
    coverage_count = np.zeros((SIZE, SIZE), dtype=np.uint16)
    usable_count = np.zeros((SIZE, SIZE), dtype=np.uint16)
    paths = list(paths)
    if not paths:
        raise ValueError("No images supplied")
    for index, path in enumerate(paths):
        path = Path(path)
        frame_id = f"frame-{index+1:03}"
        frame_dir = directory / frame_id
        frame_dir.mkdir(exist_ok=True)
        if progress:
            progress(index, len(paths), path.name)
        frame = {"id": frame_id, "name": path.name, "images": {}}
        frames.append(frame)
        try:
            with Image.open(path) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        except Exception as exc:
            frame.update(quality="excluded", error=str(exc), candidate_count=0)
            continue

        def save(name, image, extension="png"):
            filename = f"{name}.{extension}"
            write_image(frame_dir / filename, image)
            frame["images"][name] = f"{frame_id}/{filename}"

        # Keep a full decoded preview for inspection; never modify the input file.
        save("original", rgb)
        scale = 160 / max(rgb.shape[:2])
        save("thumbnail", cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), "jpg")
        info, matrix, edge = estimate(rgb, settings, path.name)
        frame.update(info)
        debug = rgb.copy()
        center = (round(info["cx"]), round(info["cy"]))
        if info["ellipse"]:
            cv2.ellipse(debug, center, tuple(round(a) for a in info["ellipse"]["axes"]), info["ellipse"]["angle"], 0, 360, (0, 220, 255), 5)
        else:
            cv2.circle(debug, center, round(info["radius"]), (0, 220, 255), 5)
        cv2.drawMarker(debug, center, (0, 220, 255), cv2.MARKER_CROSS, 40, 5)
        for marker, color in zip(info["markers"], [settings.orange_color, settings.blue_color]):
            if marker is not None:
                cv2.circle(debug, tuple(map(round, marker)), 32, tuple(bytes.fromhex(color[1:])), 6)
        save("boundary", debug, "jpg")
        del debug
        save("edges", edge)
        if matrix is None:
            frame["candidate_count"] = 0
            continue
        aligned = cv2.warpAffine(rgb, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        coverage = cv2.warpAffine(np.ones(rgb.shape[:2], np.uint8), matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST) > 0
        aligned[~DISC] = 0
        save("aligned", aligned)
        candidates, diagnostics, usable = detect(aligned, coverage, settings, frame_id, info["quality"],
                                                   source=rgb, matrix=matrix)
        for name, value in diagnostics.items():
            save(name, value)
        overlay = aligned.copy()
        for obj in candidates:
            geom = obj["geometry"]
            vertices = np.round(np.array(geom["points"]) * SIZE / 1000).astype(np.int32)
            color = tuple(bytes.fromhex(settings.colors[obj["category"]][1:]))
            if geom["type"] == "point":
                cv2.circle(overlay, tuple(vertices[0]), max(3, round(geom["radius"] * SIZE / 1000)), color, 2)
            else:
                cv2.polylines(overlay, [vertices], False, color, 2)
        save("candidates", overlay, "jpg")
        frame["candidate_count"] = len(candidates)
        frame["usable_fraction"] = round(float(usable.sum() / DISC.sum()), 4)
        all_candidates.extend(candidates)
        coverage_count += (coverage & DISC)
        usable_count += usable
        # Pixelwise maximum of usable observations, retaining the RGB of the brightest observation.
        intensity = cv2.cvtColor(aligned, cv2.COLOR_RGB2HSV)[..., 2]
        # Exposure statistics refer to the whole covered disc, including glare.
        values = intensity[coverage & DISC]
        if values.size:
            frame["exposure"] = {
                "black_fraction": round(float(np.mean(values == 0)), 5),
                "near_clip_fraction": round(float(np.mean(values >= 250)), 5),
                "glare_fraction": round(float(np.mean(diagnostics["glare"][coverage & DISC] != 0)), 5),
            }
        brighter = usable & (intensity > brightest)
        brightest[brighter] = intensity[brighter]
        combined_max[brighter] = aligned[brighter]

    objects = merge(all_candidates)
    classify_motion(objects, frames)
    write_image(directory / "combined.png", combined_max)
    write_image(directory / "coverage.png", np.round(coverage_count / len(paths) * 255).astype(np.uint8))
    write_image(directory / "usable_coverage.png", np.round(usable_count / len(paths) * 255).astype(np.uint8))
    result = {
        "version": 2, "coordinate_system": {"viewBox": [0, 0, 1000, 1000], "center": [500, 500], "radius": 480},
        "settings": settings.to_dict(), "frames": frames, "objects": objects,
        "images": {"combined": "combined.png", "coverage": "coverage.png", "usable": "usable_coverage.png"},
        "counts": {category: sum(item["category"] == category for item in objects) for category in CATEGORIES},
        "usable_area_fraction": round(float(np.count_nonzero(usable_count) / DISC.sum()), 4),
        "warnings": ["Surface boundary and orientation are estimates; inspect frame diagnostics.",
                     "Confidence is a heuristic, not a calibrated probability.",
                     "Depth and physical origin of features cannot be determined from these images."],
    }
    if not any(f["quality"] != "excluded" for f in frames):
        result["warnings"].append("All frames excluded: supply manual geometry and orientation.")
    save_exports(result, directory)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settings", type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in EXTENSIONS and p.stem.lower() != "scratch-map")
    settings = Settings(**json.loads(args.settings.read_text())) if args.settings else Settings()
    result = inspect(paths, args.output, settings, lambda i, n, f: print(f"[{i+1}/{n}] {f}", flush=True))
    print(json.dumps({"counts": result["counts"], "usable_area_fraction": result["usable_area_fraction"]}, indent=2))


if __name__ == "__main__":
    main()
