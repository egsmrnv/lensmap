"""Estimate the front surface and marker-based similarity transform."""
import math

import cv2
import numpy as np

from .settings import CENTER, RADIUS, SIZE, Settings


def clock_angle(x, y):
    return math.degrees(math.atan2(x, -y)) % 360


def angle_difference(a, b):
    return (a - b + 180) % 360 - 180


def marker_candidates(rgb, color, tolerance):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    target = np.array([[list(bytes.fromhex(color[1:]))]], dtype=np.uint8)
    hue = int(cv2.cvtColor(target, cv2.COLOR_RGB2HSV)[0, 0, 0])
    distance = np.abs(hsv[..., 0].astype(np.int16) - hue)
    distance = np.minimum(distance, 180 - distance)
    min_saturation = 125 if hue < 25 or hue > 155 else 65
    mask = ((distance <= tolerance / 2) & (hsv[..., 1] >= min_saturation) & (hsv[..., 2] >= 10)).astype(np.uint8)
    h, w = mask.shape
    yy, xx = np.ogrid[:h, :w]
    radius = np.hypot((xx - w / 2) / w, (yy - h / 2) / h)
    mask[(radius < .29) | (radius > .70)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i in range(1, count):
        x, y, width, height, area = stats[i]
        if not 45 <= area <= w * h * .027 or min(width, height) < 7:
            continue
        fill = area / (width * height)
        if fill < .24 or max(width, height) / min(width, height) > 5:
            continue
        cx, cy = centers[i]
        component = (labels[y:y+height, x:x+width] == i).astype(np.uint8)
        coordinates = cv2.findNonZero(component)
        _, (rw, rh), _ = cv2.minAreaRect(coordinates)
        rectangularity = area / max(1, rw * rh)
        if rectangularity < .48:
            continue
        candidates.append((float(cx), float(cy), float(area * fill * rectangularity ** 2)))
    return sorted(candidates, key=lambda c: c[2], reverse=True)[:5]



def ellipse_rectification(edge, center, radius):
    """Accept only a near-complete ellipse supported by observed edge pixels.

    The affine stretch is a weak-perspective approximation, not a homography.
    """
    contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    best = None
    for contour in contours:
        if len(contour) < radius * 2.8:
            continue
        (cx, cy), (width, height), angle = cv2.fitEllipse(contour)
        axes = np.array([width, height]) / 2
        if min(axes) < radius * .67 or max(axes) > radius * 1.2:
            continue
        ratio = min(axes) / max(axes)
        if not .72 <= ratio < .965 or np.linalg.norm([cx-center[0], cy-center[1]]) > radius * .10:
            continue
        t = math.radians(angle)
        basis = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        local = (contour.reshape(-1, 2) - [cx, cy]) @ basis / axes
        residual = np.abs(np.linalg.norm(local, axis=1) - 1)
        angles = np.arctan2(local[:, 1], local[:, 0])
        bins = np.histogram(angles, bins=24, range=(-np.pi, np.pi))[0]
        if np.count_nonzero(bins) < 22 or np.percentile(residual, 90) > .025:
            continue
        score = float(np.median(residual) + abs(max(axes)-radius)/radius)
        if best is None or score < best[0]:
            stretch = basis @ np.diag(max(axes) / axes) @ basis.T
            best = (score, np.array([cx, cy]), float(max(axes)), stretch, axes, angle)
    return best


def estimate(rgb, settings: Settings, filename):
    h, w = rgb.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    marker_sets = [
        marker_candidates(small, settings.orange_color, settings.marker_hue_tolerance),
        marker_candidates(small, settings.blue_color, settings.marker_hue_tolerance) if settings.photo_marker_count == 2 else [],
    ]
    override = settings.overrides.get(filename, {})
    for index, key in enumerate(("marker1", "marker2")):
        if index < settings.photo_marker_count and key in override:
            x, y = override[key]
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"Invalid {key} for {filename}")
            # A clicked marker takes precedence over competing colour matches.
            marker_sets[index] = [(x * scale, y * scale, float("inf"))]
    targets = [settings.orange_angle, settings.blue_angle]
    center = np.array([sw / 2, sh / 2], dtype=float)
    selected = [m[0] if m else None for m in marker_sets]
    # A pair of opposing markers constrains the center and orientation.
    opposite = abs(angle_difference(targets[0], targets[1])) > 155
    pairs = []
    for a in marker_sets[0]:
        for b in marker_sets[1]:
            av, bv = np.array(a[:2]) - center, np.array(b[:2]) - center
            err = abs(angle_difference(clock_angle(*av) - clock_angle(*bv), targets[0] - targets[1]))
            if err < 48 and min(np.linalg.norm(av), np.linalg.norm(bv)) > min(sh, sw) * .28:
                pairs.append((a[2] + b[2] - err * 12, a, b))
    paired = bool(pairs)
    if paired:
        _, a, b = max(pairs)
        selected = [a, b]
        if opposite:
            midpoint = (np.array(a[:2]) + np.array(b[:2])) / 2
            if np.linalg.norm(midpoint - center) < min(sh, sw) * .19:
                center = midpoint

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    bright = (np.sqrt(gray.astype(np.float32) / 255) * 255).astype(np.uint8)
    edge = cv2.Canny(cv2.GaussianBlur(bright, (5, 5), 0), 26, 65)
    marker_distances = [np.linalg.norm(np.array(m[:2]) - center) for m in selected if m]
    marker_radius = float(np.median(marker_distances)) if marker_distances else min(sh, sw) * .43
    expected = marker_radius * settings.radius_ratio
    # Search the strongest concentric edge near the adjustable glass-to-marker ratio.
    # Reject remote Hough circles caused by highlights or other barrel rings.
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(bright, (5, 5), 0), cv2.HOUGH_GRADIENT, 1.2, 13,
        param1=65, param2=30, minRadius=max(20, round(expected * .79)),
        maxRadius=round(expected * 1.21),
    )
    best = None
    if circles is not None:
        for cx, cy, radius in circles[0]:
            offset = np.linalg.norm(np.array([cx, cy]) - center)
            if offset > min(sh, sw) * .12:
                continue
            # Relative radius prior resolves the many concentric ring candidates.
            penalty = offset / min(sh, sw) + .8 * abs(radius - expected) / expected
            if best is None or penalty < best[0]:
                best = (penalty, cx, cy, radius)
    if best:
        _, cx, cy, radius = best
        center = np.array([cx, cy])
        boundary_source = "circle estimate"
    else:
        radius = expected
        boundary_source = "marker ratio estimate"
    rectification = ellipse_rectification(edge, center, radius) if best and paired else None
    stretch = np.eye(2)
    ellipse = None
    if rectification is not None:
        _, center, radius, stretch, axes, angle = rectification
        ellipse = {"axes": (axes / scale).tolist(), "angle": float(angle)}
        boundary_source = "ellipse estimate"
    cx, cy = center / scale
    cx = float(override.get("cx", cx))
    cy = float(override.get("cy", cy))
    radius = float(override.get("radius", radius / scale))
    manual_boundary = any(key in override for key in ("cx", "cy", "radius"))
    if manual_boundary:
        stretch = np.eye(2)
        ellipse = None
        center = np.array([cx, cy]) * scale
    shifts = [angle_difference(clock_angle(*(stretch @ (np.array(m[:2]) - center))), t)
              for m, t in zip(selected, targets) if m]
    disagreement = abs(angle_difference(shifts[0], shifts[1])) if len(shifts) == 2 else None
    if disagreement is not None and disagreement > 45:
        # Competing marker-like colors: use the stronger observation, flag ambiguity.
        shifts = [shifts[int(selected[1][2] > selected[0][2])]]
    rotation = math.degrees(math.atan2(np.mean(np.sin(np.deg2rad(shifts))),
                                       np.mean(np.cos(np.deg2rad(shifts))))) if shifts else None

    rotation = override.get("rotation", rotation)
    if not (0 <= cx < w and 0 <= cy < h and 10 < radius <= max(w, h)):
        raise ValueError(f"Invalid geometry override for {filename}")
    if rotation is not None:
        rotation = float(rotation)
    manual = any(key != "excluded" for key in override)
    quality = "review"
    if paired and best and disagreement is not None and disagreement < 16:
        quality = "estimated"
    if manual:
        quality = "manual"
    if rotation is None or override.get("excluded", False):
        quality = "excluded"
    matrix = None
    if quality != "excluded":
        rotation_matrix = cv2.getRotationMatrix2D((0, 0), rotation, RADIUS / radius)[:, :2]
        linear = rotation_matrix @ stretch
        matrix = np.column_stack((linear, [CENTER, CENTER] - linear @ [cx, cy]))
    info = dict(
        cx=cx, cy=cy, radius=radius, rotation=rotation, quality=quality,
        boundary_source="manual" if manual_boundary else boundary_source,
        markers=[None if m is None else [m[0] / scale, m[1] / scale] for m in selected],
        marker_disagreement=disagreement, width=w, height=h,
        matrix=None if matrix is None else matrix.tolist(),
        ellipse=ellipse,
        perspective="weak-perspective ellipse correction" if ellipse else "not estimated: insufficient planar correspondences",
    )
    return info, matrix, edge
