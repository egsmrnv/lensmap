"""Two-pass inspection of a rotating lens with a fixed light and camera."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .detection import DISC, candidate, line_components, merge, point_support
from .export import save_exports
from .geometry import angle_difference
from .label import write_reference
from .line_review import line_groups, line_profile, map_candidates, review_lines
from .motion import classify_motion
from .optics import optical_profile, review_optics
from .settings import SIZE, Settings
from .tracking import capture, decode, register, select_frames


def features(rgb, frame, settings, marker_rgb=None):
    """Test both sides of a bright ridge. Reject broad steps and ring tangents."""
    m = np.asarray(frame["matrix"])
    aligned = cv2.warpAffine(rgb, m, (SIZE, SIZE))
    gray = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
    original = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    inverse = cv2.invertAffineTransform(m)
    background = cv2.GaussianBlur(gray, (0, 0), 4)
    glare = cv2.dilate((background >= settings.glare_threshold).astype(np.uint8), np.ones((11, 11), np.uint8))
    inside = cv2.warpAffine(np.ones(original.shape, np.uint8), m, (SIZE, SIZE)) > 0
    valid = DISC & inside & (glare == 0) & (background >= settings.min_signal)
    usable = valid & (background >= 8)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0.7).astype(np.float32)
    residual = smooth - background
    response = np.zeros_like(smooth)
    for x, y in [(3, 0), (0, 3), (2, 2), (2, -2)]:
        flank = np.maximum(np.roll(smooth, (x, y), (1, 0)), np.roll(smooth, (-x, -y), (1, 0)))
        np.maximum(response, smooth - flank, out=response)
    response[~valid] = 0
    binary, labels, stats, strong = line_components(
        response, settings.line_threshold * 2, settings.line_low_ratio
    )
    if marker_rgb is None:
        marker_rgb = list(bytes.fromhex(settings.blue_color[1:]))
    items = []
    spot_labels = set()
    for j in strong:
        x, y, w, h, area = stats[j]
        if max(w, h) < 15 or area < 19 or area > 2500:
            continue
        py, px = np.nonzero(labels[y : y + h, x : x + w] == j)
        pts = np.column_stack((px + x, py + y)).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        direction = np.array([vx, vy])
        center = np.array([x0, y0])
        t = (pts - center) @ direction
        length = np.ptp(t)
        if length < 18 or area / length > 5 or np.std((pts - center) @ [-vy, vx]) > 1.9:
            continue
        radial = center - SIZE / 2
        if abs(radial @ direction) < 0.16 * np.linalg.norm(radial):
            continue
        ends = center + np.array([t.min(), t.max()])[:, None] * direction
        score = float(np.percentile(response[py + y, px + x], 75)) / 2
        items.append(
            candidate("Line", ends, "polyline", score, settings.line_threshold, frame["id"], frame["quality"])
        )
        profile = line_profile(smooth, ends, area)
        evidence = items[-1]["evidence"][0]
        evidence["line_profile"] = profile
        if frame["quality"] != "review":
            optics = optical_profile(aligned, gray, inside, ends, marker_rgb)
            if optics:
                evidence["optics"] = optics
        if profile["pattern"] != "ridge":
            spot_labels.add(j)
    # Compact, isolated peaks on a local background. Bound the work per view.
    maxima = (residual == cv2.dilate(residual, np.ones((9, 9), np.uint8))) & valid
    maxima &= (residual >= settings.point_threshold * 2) & (response >= settings.point_threshold)
    y, x = np.nonzero(maxima)
    for j in np.argsort(-residual[y, x], kind="stable")[:240]:
        u, v = x[j], y[j]
        if binary[v, u] and stats[labels[v, u], 4] > 45 and labels[v, u] not in spot_labels:
            continue
        ox, oy = inverse @ [u, v, 1]
        support = point_support(original, ox, oy, 2)
        if settings.filter_point_noise and not (support and support["supported"]):
            continue
        obj = candidate(
            "Point",
            [[u, v]],
            "point",
            float(residual[v, u]) / 2,
            settings.point_threshold,
            frame["id"],
            frame["quality"],
            2.5,
        )
        obj["evidence"][0]["native_support"] = support
        items.append(obj)
    aligned[~DISC] = 0
    return items, aligned, usable, glare, binary, residual


def line_motion(objects, frames):
    """Use matched midpoints AND directions in camera and glass coordinates."""
    by_id = {f["id"]: f for f in frames}
    entries = []
    for obj in objects:
        if obj["category"] != "Line":
            continue
        for e in obj["evidence"]:
            f = by_id[e["frame"]]
            p = np.asarray(e["geometry"]["points"])
            raw = cv2.transform((p * SIZE / 1000)[None], cv2.invertAffineTransform(np.array(f["matrix"])))[0]
            direction = raw[-1] - raw[0]
            entries.append((obj, e, f, p.mean(0), raw.mean(0), direction / np.linalg.norm(direction)))
    if not entries:
        return
    pairs = cKDTree([row[4] for row in entries]).query_pairs(6)
    groups = {}
    for i, (obj, *_) in enumerate(entries):
        for j in groups.setdefault(obj["id"], []):
            pairs.add((j, i))
        groups[obj["id"]].append(i)
    for i, j in sorted(pairs):
        a, ea, fa, pa, ra, va = entries[i]
        b, eb, fb, pb, rb, vb = entries[j]
        angle = abs(angle_difference(fa["rotation"], fb["rotation"]))
        if angle < 12 or "review" in (fa["quality"], fb["quality"]):
            continue
        gap, shift = np.linalg.norm(pa - pb), np.linalg.norm(ra - rb)
        if a is b and shift >= 8 and gap < 6:
            space, dist = "glass", gap
        elif a is not b and gap >= 8 and shift <= 6 and abs(va @ vb) > 0.985:
            space, dist = "sensor", shift
        else:
            continue
        for e, other, partner in ((ea, b, fb), (eb, a, fa)):
            e.setdefault("motion_links", []).append(
                {
                    "space": space,
                    "id": other["id"],
                    "frame": partner["id"],
                    "angle": round(angle, 2),
                    "distance": round(float(dist), 3),
                }
            )
    for obj in objects:
        if obj["category"] == "Line":
            spaces = {link["space"] for e in obj["evidence"] for link in e.get("motion_links", [])}
            obj["motion"] = "ambiguous" if len(spaces) > 1 else next(iter(spaces), "unknown")


def coverage_map(views):
    """Count distinct 15-degree sectors, excluding adjacent bins as repeats."""
    count = np.zeros_like(DISC, dtype=np.uint8)
    previous = np.zeros_like(DISC)
    first = np.zeros_like(DISC)
    for k in range(24):
        take = views.get(k, False) & ~previous
        if k == 23:
            take &= ~first
        if not k:
            first = take
        count += take
        previous = take
    return count


def tiles(usable, detail, frame_id, best):
    for y in range(0, SIZE - 199, 150):
        for x in range(0, SIZE - 199, 150):
            area = np.s_[y : y + 250, x : x + 250]
            if not DISC[area].any():
                continue
            values = detail[area][usable[area]]
            if len(values) < 500:
                continue
            score = float(np.minimum(np.abs(values), 12).sum() / DISC[area].sum())
            key = (x, y)
            if key not in best or score > best[key]["score"]:
                best[key] = {"x": x, "y": y, "frame": frame_id, "score": score}


def inspect_video(path, directory, settings=None, progress=None):
    settings = settings or Settings()
    path, directory = Path(path), Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    previews = directory / "previews"
    previews.mkdir(exist_ok=True)
    track = capture(path, settings, progress, previews)
    minimum = np.full(DISC.shape, 255, np.uint8)
    maximum = np.zeros(DISC.shape, np.uint8)
    all_frames = register(track, settings)
    indices = select_frames(all_frames, track, settings)
    frames, candidates, views, best = [], [], {}, {}
    for i, _, bgr, _ in decode(path):
        if i not in indices:
            continue
        f = all_frames[i]
        if progress:
            progress(len(frames), len(indices), f"Видео · {f['seconds']:.2f} с")
        fid = f"frame-{i:06d}"
        folder = directory / fid
        folder.mkdir(exist_ok=True)
        f.update(id=fid, images={}, candidate_count=0)
        frames.append(f)

        def save(key, image, ext="png", folder=folder, f=f, fid=fid):
            dest = folder / f"{key}.{ext}"
            if not cv2.imwrite(str(dest), image):
                raise OSError(str(dest))
            f["images"][key] = f"{fid}/{dest.name}"

        save("original", bgr)
        save(
            "thumbnail",
            cv2.resize(bgr, None, fx=160 / max(bgr.shape[:2]), fy=160 / max(bgr.shape[:2])),
            "jpg",
        )
        if not f["matrix"]:
            continue
        items, aligned, usable, glare, binary, detail = features(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), f, settings, track["marker_rgb"]
        )
        f["usable_fraction"] = float(usable.sum() / DISC.sum())
        if f["quality"] != "review":
            k = int(f["rotation"] % 360 // 15)
            views.setdefault(k, np.zeros_like(DISC))[:] |= usable
            tiles(usable, detail, fid, best)
            level = cv2.GaussianBlur(cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY), (0, 0), 6)
            np.minimum(minimum, level, out=minimum, where=usable)
            np.maximum(maximum, level, out=maximum, where=usable)
        candidates.extend(items)
        f["candidate_count"] = len(items)
        save("aligned", cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR), "jpg")
        save("usable", usable.astype(np.uint8) * 255)
        save("glare", glare * 255)
        save("line_candidates", binary * 255)
    objects = merge(candidates)
    classify_motion(objects, [f for f in frames if f["quality"] != "review"])
    line_motion(objects, frames)
    review_lines(objects)
    review_optics(objects)
    count = coverage_map(views)
    covered = (count >= 3) & (maximum.astype(int) - minimum >= 12)
    coverage = float(covered.sum() / DISC.sum())
    heat = np.zeros((SIZE, SIZE, 3), np.uint8)
    heat[DISC] = (55, 54, 158)
    heat[count > 0] = (55, 169, 242)
    # Among eligible regions, show how many separated views contributed.
    heat[covered] = (np.minimum(count[covered], 12)[:, None].astype(float) / 12 * 0.55 + 0.45) * [
        182,
        196,
        48,
    ]
    if not cv2.imwrite(str(directory / "inspection.png"), heat):
        raise OSError("Не удалось сохранить покрытие")
    metrics = {"coverage": coverage, "precision": None, "recall": None}
    video = {
        "file": path.name,
        "marker_rgb": track["marker_rgb"],
        "marker_colors": [t["rgb"] for t in track["tracks"]],
        "decoded": len(all_frames),
        "selected": len(frames),
        "metrics": metrics,
        "tracking": dict(Counter(f["marker_source"] for f in all_frames)),
        "trajectory": [
            {
                k: f[k]
                for k in ("index", "seconds", "cx", "cy", "radius", "markers", "rotation", "marker_source", "marker_sources", "marker_disagreement")
            }
            for f in all_frames
        ],
        "tiles": list(best.values()),
    }
    result = {
        "version": 2,
        "video": video,
        "frames": frames,
        "objects": objects,
        "settings": settings.to_dict(),
        "images": {"usable": "inspection.png"},
        "usable_area_fraction": coverage,
        "coordinate_system": {"viewBox": [0, 0, 1000, 1000], "center": [500, 500], "radius": 480},
        "counts": {c: sum(o["category"] == c for o in objects) for c in ("Line", "Point")},
    }
    write_reference(result, directory)
    save_exports(result, directory, map_objects=map_candidates(objects))
    (directory / "settings.json").write_text(json.dumps(settings.to_dict(), indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()
    config = json.loads(args.settings.read_text()) if args.settings else {}
    if args.frames is not None:
        config["video_frames"] = args.frames
    result = inspect_video(args.input, args.output, Settings(**config))
    visible = map_candidates(result["objects"])
    print(
        "Линий на карте", len(line_groups(visible)), "· точек", sum(o["category"] == "Point" for o in visible)
    )
    reasons = {"band": "светлое кольцо", "edge": "граница кольца", "reflection": "отражение метки"}
    hidden = Counter(reasons[o["optical_artifact"]] for o in result["objects"] if o.get("optical_artifact"))
    print("Скрыто по оптическим признакам", sum(hidden.values()), dict(hidden))
    print(
        result["video"]["metrics"],
        result["counts"],
        Counter((o["category"], o["motion"]) for o in result["objects"]),
    )


if __name__ == "__main__":
    main()
