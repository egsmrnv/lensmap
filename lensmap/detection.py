"""Multi-scale local contrast, ridge and spot detection in registered images."""
import hashlib

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .settings import SIZE, RADIUS, CENTER, Settings

YY, XX = np.ogrid[:SIZE, :SIZE]
DISC = (XX - CENTER) ** 2 + (YY - CENTER) ** 2 <= (RADIUS - 5) ** 2


def normalize(rgb, coverage, settings):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    luminance = np.sqrt(gray / 255) * 255
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[..., 2] >= settings.glare_threshold
    # Also exclude broad, bright reflections surrounding clipped highlights.
    # Strong chromatic highlights and bright bands indicate optical reflections.
    chromatic_glint = (hsv[..., 1] > 125) & (hsv[..., 2] > 85)
    # A clipped speck or narrow ridge is evidence, not a broad reflection.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bright = (saturation | chromatic_glint).astype(np.uint8)
    core = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    glare = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    local_background = cv2.GaussianBlur(gray, (0, 0), 3)
    glare |= local_background > settings.glare_threshold * .68
    peak = cv2.GaussianBlur(gray, (0, 0), .65) - local_background
    usable = DISC & coverage & ~glare
    # In dark-field photography a black background is expected. Only apply
    # the legacy mean-brightness cutoff if the operator explicitly requests it.
    if settings.min_signal > 0:
        usable &= cv2.GaussianBlur(gray, (0, 0), 8) >= settings.min_signal
    background = cv2.GaussianBlur(luminance, (0, 0), 14)
    fine = luminance - cv2.GaussianBlur(luminance, (0, 0), 1.2)
    noise = cv2.GaussianBlur(np.abs(fine), (0, 0), 8)
    # Suppress the steep edges of broad reflections, without removing faint single-frame features.
    broad_gradient = cv2.magnitude(cv2.Sobel(background, cv2.CV_32F, 1, 0, ksize=3),
                                   cv2.Sobel(background, cv2.CV_32F, 0, 1, ksize=3)) / 8
    medium = cv2.GaussianBlur(luminance, (0, 0), 4)
    medium_gradient = cv2.magnitude(cv2.Sobel(medium, cv2.CV_32F, 1, 0, ksize=3),
                                    cv2.Sobel(medium, cv2.CV_32F, 0, 1, ksize=3)) / 8
    denominator = 2.2 + 1.7 * noise + 1.2 * broad_gradient + .9 * medium_gradient
    return luminance, background, denominator, usable, glare, peak


def response_maps(luminance, denominator, usable):
    line = np.zeros_like(luminance)
    point = np.zeros_like(luminance)
    broad = np.zeros_like(luminance)
    for sigma in (0.8, 1.4, 2.4, 3.8, 6.0):
        smoothed = cv2.GaussianBlur(luminance, (0, 0), sigma)
        xx = cv2.Sobel(smoothed, cv2.CV_32F, 2, 0, ksize=3) / 4 * sigma ** 2
        yy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 2, ksize=3) / 4 * sigma ** 2
        xy = cv2.Sobel(smoothed, cv2.CV_32F, 1, 1, ksize=3) / 4 * sigma ** 2
        root = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
        a, b = (xx + yy + root) / 2, (xx + yy - root) / 2
        large = np.maximum(np.abs(a), np.abs(b))
        small = np.minimum(np.abs(a), np.abs(b))
        ridge = (large - small) * 3 / denominator
        # Same-sign curvatures are a spot; a saddle isn't.
        spots = np.where(a * b > 0, small, 0) * 4 / denominator
        if sigma <= 2.4:
            line = np.maximum(line, ridge)
            point = np.maximum(point, spots)
        if sigma >= 3.8:
            broad = np.maximum(broad, spots)
    # Oriented matched filters recover faint but coherent thin lines that an
    # isolated Hessian response can miss. Require a local contrast observation
    # at each retained pixel so the filter does not bridge invisible gaps.
    detail = luminance - cv2.GaussianBlur(luminance, (0, 0), 2.2)
    local = np.abs(detail) * 3 / denominator
    coherent = np.zeros_like(line)
    for length in (13, 25):
        extent = length // 2 + 4
        size = 2 * extent + 1
        gy, gx = np.mgrid[-extent:extent+1, -extent:extent+1]
        for theta in np.linspace(0, np.pi, 12, endpoint=False):
            along = gx * np.cos(theta) + gy * np.sin(theta)
            across = -gx * np.sin(theta) + gy * np.cos(theta)
            window = np.exp(-.5 * (along / (length / 4)) ** 2) * (np.abs(along) <= length / 2)
            central = window * np.exp(-.5 * (across / .65) ** 2)
            flank = window * (np.exp(-.5 * ((across - 2.6) / .8) ** 2) +
                              np.exp(-.5 * ((across + 2.6) / .8) ** 2))
            kernel = (central / central.sum() - flank / flank.sum()).astype(np.float32)
            contrast = np.abs(cv2.filter2D(luminance, cv2.CV_32F, kernel)) * 5 / denominator
            coherent = np.maximum(coherent, contrast)
    line = np.maximum(line, np.minimum(coherent, local * 2))
    return [np.where(usable, response, 0) for response in (line, point, broad)], detail


def paths_from_skeleton(mask):
    skeleton = skeletonize(mask)
    pixels = set(map(tuple, np.argwhere(skeleton)))
    if not pixels:
        return []
    neighbors = {}
    for y, x in pixels:
        neighbors[y, x] = [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                           if (dx or dy) and (y + dy, x + dx) in pixels
                           and not (dx and dy and ((y + dy, x) in pixels or (y, x + dx) in pixels))]
    visited = set()
    paths = []
    starts = sorted(pixels, key=lambda p: len(neighbors[p]) == 2)
    for start in starts:
        for second in neighbors[start]:
            edge = frozenset((start, second))
            if edge in visited:
                continue
            visited.add(edge)
            path = [start, second]
            while len(neighbors[path[-1]]) == 2:
                choices = [p for p in neighbors[path[-1]] if p != path[-2]]
                next_pixel = choices[0]
                edge = frozenset((path[-1], next_pixel))
                if edge in visited:
                    break
                visited.add(edge)
                path.append(next_pixel)
            paths.append(np.array([(x, y) for y, x in path], dtype=np.float32))
    return paths


def geometry(points, kind, radius=None):
    result = {"type": kind, "points": np.round(np.asarray(points) * 1000 / SIZE, 3).tolist()}
    if radius is not None:
        result["radius"] = round(float(radius) * 1000 / SIZE, 3)
    return result


def candidate(category, points, kind, score, threshold, frame, quality, radius=None):
    confidence = min(.89, .35 + .18 * max(0, score / threshold - 1))
    if quality == "review":
        confidence *= .72
    return {
        "category": category, "geometry": geometry(points, kind, radius),
        "confidence": round(confidence, 3), "score": round(float(score), 3),
        "evidence": [{"frame": frame, "geometry": geometry(points, kind, radius), "score": round(float(score), 3)}],
        "source": "automatic",
    }


def line_components(response, high, ratio):
    """Keep 8-connected low-threshold regions containing a strong seed."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (response >= high * ratio).astype(np.uint8), connectivity=8)
    seeded = np.zeros(count, dtype=bool)
    seeded[labels[response >= high]] = True
    seeded[0] = False
    return seeded[labels].astype(np.uint8), labels, stats, np.flatnonzero(seeded)


def join_tracks(paths, mask):
    """Continue across short skeleton junctions only on observed ridge pixels."""
    if len(paths) < 2:
        return paths
    ends = np.array([p[i] for p in paths for i in (0, -1)])
    tangents = ends - np.array([p[i] for p in paths for i in (8, -9)])
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1)
    links = {}
    pairs = sorted(cKDTree(ends).query_pairs(3.1),
                   key=lambda pair: (np.dot(tangents[pair[0]], tangents[pair[1]]), pair))
    for a, b in pairs:
        if a // 2 == b // 2 or a in links or b in links:
            continue
        delta = ends[b] - ends[a]
        if np.dot(tangents[a], tangents[b]) > -.91:
            continue
        if np.dot(delta, tangents[a]) < -.5 or np.dot(delta, tangents[b]) > .5:
            continue
        x, y = np.rint(np.linspace(ends[a], ends[b], 5)).astype(int).T
        if np.all(mask[y, x]):
            links[a], links[b] = b, a
    joined, visited = [], set()
    for start in sorted(range(len(ends)), key=lambda end: end in links):
        if start // 2 in visited:
            continue
        parts = []
        while start // 2 not in visited:
            visited.add(start // 2)
            path = paths[start // 2]
            parts.append(path[::-1] if start % 2 else path)
            if start ^ 1 not in links:
                break
            start = links[start ^ 1]
        joined.append(np.concatenate(parts))
    return joined


def point_support(gray, x, y, radius):
    """Check spatial support in native pixels, before registration interpolation."""
    x, y = round(x), round(y)
    inner = max(2, int(np.ceil(radius)) + 1)
    outer = inner + 3
    h, w = gray.shape
    if not (1 <= x < w-1 and 1 <= y < h-1):
        return None
    y0, x0 = max(0, y-outer), max(0, x-outer)
    patch = gray[y0:y+outer+1, x0:x+outer+1]
    dy, dx = np.ogrid[y0-y:y0-y+patch.shape[0], x0-x:x0-x+patch.shape[1]]
    ring = patch[np.maximum(abs(dy), abs(dx)) > inner]
    if not ring.size:
        return None
    level = float(np.median(ring))
    sigma = 1.4826 * float(np.median(np.abs(ring - level)))
    center = gray[y-1:y+2, x-1:x+2].astype(float) - level
    iy, ix = np.unravel_index(np.abs(center).argmax(), center.shape)
    peak = float(center[iy, ix])
    # Require a second adjacent pixel on the same side of the background.
    adjacent = center[max(0, iy-1):iy+2, max(0, ix-1):ix+2] * np.sign(peak)
    second = float(np.sort(adjacent.ravel())[-2])
    return {
        "contrast": round(peak, 2), "noise": round(sigma, 2),
        "neighbor": round(second, 2),
        "supported": abs(peak) >= max(5, 4*sigma) and second >= max(3, 2*sigma, .18*abs(peak)),
    }


def detect(rgb, coverage, settings: Settings, frame, quality, *, source=None, matrix=None):
    if (source is None) != (matrix is None):
        raise ValueError("Provide both source and matrix for native point checks")
    gray = cv2.cvtColor(rgb if source is None else source, cv2.COLOR_RGB2GRAY)
    inverse = cv2.invertAffineTransform(np.asarray(matrix, dtype=float)) if matrix is not None else np.eye(2, 3)
    pixel_scale = np.sqrt(abs(np.linalg.det(inverse[:, :2])))
    luminance, background, denominator, usable, glare, peak = normalize(rgb, coverage, settings)
    (line, point, broad), detail = response_maps(luminance, denominator, usable)
    objects = []
    used = np.zeros(line.shape, np.uint8)
    line_binary = np.zeros_like(used)
    # Separate bright and dark ridges before thinning. A narrow bright streak
    # otherwise joins its own dark flanks into one thick branched component.
    for polarity in (1, -1):
        response = np.where(detail * polarity > 0, line, 0)
        if polarity < 0:
            # Require a real local trough, not a halo beside a bright spot.
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            trough = cv2.morphologyEx(luminance, cv2.MORPH_BLACKHAT, kernel)
            response[(trough < 4) | (-detail < cv2.dilate(detail, kernel))] = 0
        mask, labels, stats, components = line_components(
            response, settings.line_threshold, settings.line_low_ratio)
        line_binary |= mask
        tracks = []
        for i in components:
            x, y, w, h, area = stats[i]
            if area < 9 or max(w, h) < 8 or area > 15000:
                continue
            component = labels[y:y+h, x:x+w] == i
            for path in paths_from_skeleton(component):
                if len(path) < 10:
                    continue
                path += [x, y]
                length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                extent = float(np.linalg.norm(np.ptp(path, axis=0)))
                if length < 11 or extent < 7 or length / max(extent, 1) > 2.6:
                    continue
                # Broad regions and almost circular arcs often originate in reflections.
                width = area / max(length, 1)
                if width > 10:
                    continue
                tracks.append(path)
        for path in join_tracks(tracks, mask):
            indices = path.astype(int)
            score = float(np.percentile(line[indices[:, 1], indices[:, 0]], 75))
            simplified = cv2.approxPolyDP(path, .65, False).reshape(-1, 2)
            objects.append(candidate("Line", simplified, "polyline", score, settings.line_threshold, frame, quality))
            cv2.polylines(used, [indices], False, 255, 5)
    # High-contrast pinpoints can inflate their own local noise estimate.
    # Add an absolute, compact bright-spot response independent of that estimate.
    point = np.maximum(point, np.where(usable, peak / 8, 0))
    # Spot components: compact, scale-limited, excluding line evidence nearby.
    for response, kind, threshold, min_area, max_area in (
        (point, "Point", settings.point_threshold, 2, 100),
        (broad, "Point", settings.point_threshold * 1.35, 35, 500),
    ):
        binary = ((response >= threshold) & (used == 0)).astype(np.uint8)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if not min_area <= area <= max_area or max(w, h) / max(1, min(w, h)) > 2.8:
                continue
            component = labels[y:y+h, x:x+w] == i
            score = float(response[y:y+h, x:x+w][component].max())
            cx, cy = centers[i]
            radius = max(1.3, np.sqrt(area / np.pi))
            sx, sy = inverse @ [cx, cy, 1]
            support = point_support(gray, sx, sy, radius * pixel_scale)
            if settings.filter_point_noise and (not support or not support["supported"]):
                continue
            obj = candidate(kind, [(cx, cy)], "point", score, threshold, frame, quality, radius)
            obj["evidence"][0].update(area_px=int(area), native_support=support)
            objects.append(obj)
            cv2.circle(used, (round(cx), round(cy)), round(radius + 3), 255, -1)
    diagnostics = {
        "normalized": np.clip(128 + (luminance - background) * 3, 0, 255).astype(np.uint8),
        "glare": glare.astype(np.uint8) * 255,
        "usable": usable.astype(np.uint8) * 255,
        "lines": np.clip(line / settings.line_threshold * 100, 0, 255).astype(np.uint8),
        "points": np.clip(point / settings.point_threshold * 100, 0, 255).astype(np.uint8),
        "broad": np.clip(broad / settings.point_threshold * 100, 0, 255).astype(np.uint8),
        "line_candidates": line_binary * 255,
    }
    return objects, diagnostics, usable


def samples(geometry):
    points = np.asarray(geometry["points"], dtype=float)
    if len(points) <= 1:
        return points
    segments = []
    for a, b in zip(points[:-1], points[1:]):
        segments.append(np.linspace(a, b, max(2, int(np.linalg.norm(b - a)) + 1)))
    return np.concatenate(segments)


def same_feature(a, b):
    ga, gb = a["geometry"], b["geometry"]
    if ga["type"] != gb["type"]:
        return False
    pa, pb = samples(ga), samples(gb)
    if ga["type"] == "point":
        return np.linalg.norm(pa[0] - pb[0]) <= max(3, min(ga["radius"], gb["radius"]) + 1)
    if np.linalg.norm(pa.mean(axis=0) - pb.mean(axis=0)) > 35:
        return False
    da, db = pa[-1] - pa[0], pb[-1] - pb[0]
    if abs(np.dot(da, db)) < .78 * np.linalg.norm(da) * np.linalg.norm(db):
        return False
    # Both paths must overlap; do not join disconnected pieces or extend geometry.
    return (np.mean(cKDTree(pb).query(pa)[0] < 4) >= .55 and
            np.mean(cKDTree(pa).query(pb)[0] < 4) >= .55)


def merge(candidates):
    merged = []
    cells = {}
    for item in sorted(candidates, key=lambda c: c["confidence"], reverse=True):
        item["evidence"][0]["confidence"] = item["confidence"]
        frame = item["evidence"][0]["frame"]
        center = np.asarray(item["geometry"]["points"]).mean(axis=0)
        gx, gy = np.floor(center / 40).astype(int)
        nearby = [obj for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                  for obj in cells.get((gx + dx, gy + dy), [])]
        match = next((existing for existing in nearby
                      if frame not in {e["frame"] for e in existing["evidence"]}
                      and same_feature(existing, item)), None)
        if match is None:
            merged.append(item)
            cells.setdefault((gx, gy), []).append(item)
        else:
            match["evidence"].extend(item["evidence"])
            if item["category"] == "Line":
                match["confidence"] = round(min(.96, match["confidence"] + .06), 3)
    for item in merged:
        first = item["evidence"][0]
        fingerprint = f'{first["frame"]}:{item["geometry"]}'
        item["id"] = "D-" + hashlib.sha256(fingerprint.encode()).hexdigest()[:14]
    return merged
