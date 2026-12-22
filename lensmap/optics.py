"""Evidence for optical contours that survive registration with the glass."""

import cv2
import numpy as np

from .settings import CENTER


def _sample(image, coords):
    return cv2.remap(image, coords.astype(np.float32), None, cv2.INTER_LINEAR).astype(np.float32)


def _arc(gray, inside, center, radius, normal, half_length, sign):
    """Compare radial profiles beyond opposite ends, excluding the fitted segment."""
    along = np.array([-normal[1], normal[0]])
    start = max(32, half_length + 8)
    offsets = np.linspace(start, start + (36 if half_length > 50 else 80), 41)
    theta = np.r_[-offsets, offsets][:, None] / radius
    axes = np.cos(theta) * normal + np.sin(theta) * along
    coords = center - radius * normal + (radius + np.arange(-50, 51)[:, None, None]) * axes
    if not _sample(inside.view(np.uint8), coords).all():
        return 0.0, 0.0, 0.0
    strips = _sample(gray, coords)
    left, right = (np.median(side, axis=1) for side in np.split(strips, 2, axis=1))
    # A broad band has matching signed gradients on both sides. A single
    # intersection or a bright flank on just one side is insufficient.
    left_step = left[7:] - left[:-7]
    right_step = right[7:] - right[:-7]
    agreement = left_step * right_step
    edge = np.maximum(0, sign * left_step) * np.maximum(0, sign * right_step)
    # A strongly offset edge can drift across the strip. Require a step
    # of the same polarity on most cross-sections beyond BOTH endpoints.
    gradients = sign * (strips[39:72] - strips[29:62])
    sustained = min(np.percentile(side, 30) for side in np.split(gradients.max(axis=0), 2))
    return np.sqrt(max(0, agreement.mean())), np.sqrt(edge[38:56].max()), sustained


def _marker_copies(rgb, center, target):
    """Look for separate patches of the chosen colour along the registered marker ray."""
    axis = np.array(target, dtype=float)
    axis -= axis.mean()
    if np.ptp(axis) < 25:
        return False
    axis /= np.linalg.norm(axis)
    # Registration puts the marker at twelve o'clock. Sample across its ray
    # and check for a second coloured band with a neutral gap between them.
    coords = np.stack(np.meshgrid(np.arange(-48, 49, 2), np.arange(-110, 111, 2)), axis=2)
    patch = _sample(rgb, [CENTER, center[1]] + coords)
    chroma = patch - patch.mean(axis=2, keepdims=True)
    projection = chroma @ axis
    mask = (projection > 25) & (projection > 0.86 * np.linalg.norm(chroma, axis=2))
    near = np.linalg.norm(coords + [CENTER - center[0], 0], axis=2) <= 36
    rows = mask.sum(axis=1) >= 6
    bands = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
    bands = [(a, b) for a, b in bands if b - a >= 5]
    return any(
        (mask[a:b] & near[a:b]).sum() >= 15 and any(c - b >= 6 or a - d >= 6 for c, d in bands)
        for a, b in bands
    )


def optical_profile(rgb, gray, inside, ends, target):
    """Local measurements in the unmasked, aligned 1600 px image."""
    center = ends.mean(axis=0)
    radial = center - CENTER
    radius = np.linalg.norm(radial)
    delta = ends[1] - ends[0]
    length = np.linalg.norm(delta)
    if radius < 90 or length < 1:
        return None
    radial /= radius
    along = delta / length
    angle = np.degrees(np.arcsin(min(1, abs(radial @ along))))
    normal = np.array([-along[1], along[0]])
    if normal @ radial < 0:
        normal *= -1
    axis = center + np.linspace(-0.4, 0.4, 31)[:, None] * delta
    strip = _sample(gray, axis + np.arange(-16, 17)[:, None, None] * normal)
    inner, outer = strip[:10].mean(), strip[-10:].mean()
    step = abs(inner - outer)
    background = (inner + outer) / 2
    flank = np.maximum(strip[9:13].mean(axis=0), strip[20:24].mean(axis=0))
    peak = np.median(strip[15:18].max(axis=0) - flank)
    if angle > 30:
        # A strong independent ridge on a crossing view vetoes exclusion.
        return {"reason": None, "tangent_deg": round(float(angle), 1), "peak": round(float(peak), 1)}
    sign = np.sign(outer - inner)
    band, edge, sustained = _arc(gray, inside, center, radius, radial, length / 2, sign)
    if angle <= 17 and step >= 22:
        # Optical rings can be off-centre. Also test the fitted local tangent.
        for curvature_radius in (radius, radius * 2):
            tilted = _arc(gray, inside, center, curvature_radius, normal, length / 2, sign)
            sustained = max(sustained, tilted[2])
            if min(tilted[0] / 9, tilted[1] / 30) > min(band / 9, edge / 30):
                band, edge = tilted[:2]
    reason = None
    if length <= 42 and radial[1] < -0.96 and peak < 50 and _marker_copies(rgb, center, target):
        reason = "reflection"
    elif angle <= 17 and step >= 50 and sustained >= 45 and peak < 0.8 * step:
        reason = "edge"
    elif length <= 38 and background >= 150 and band >= 8 and peak < 0.11 * background:
        reason = "band"
    elif angle <= 17 and step >= 22 and edge >= 30 and band >= 9 and peak < step + 15:
        reason = "edge"
    return {
        "reason": reason,
        "tangent_deg": round(float(angle), 1),
        "background": round(float(background), 1),
        "peak": round(float(peak), 1),
        "step": round(float(step), 1),
        "arc_band": round(float(band), 1),
        "arc_edge": round(float(edge), 1),
        "sustained": round(float(sustained), 1),
    }


def review_optics(objects):
    """Require the same explanation at both ends of a trusted rotation link."""
    for obj in objects:
        if obj["category"] != "Line" or obj["source"] != "automatic":
            continue
        obj.pop("optical_artifact", None)
        if obj.get("motion") != "glass" or obj.get("line_pattern") or obj.get("line_group"):
            continue
        observations = obj["evidence"]
        if any(e.get("optics", {}).get("peak", 0) >= 55 for e in observations):
            continue
        for reason in ("edge", "band", "reflection"):
            hits = {e["frame"] for e in observations if e.get("optics", {}).get("reason") == reason}
            if len(hits) * 2 <= len(observations):
                continue
            if any(
                e["frame"] in hits
                and link["space"] == "glass"
                and link["frame"] in hits
                and link["frame"] != e["frame"]
                for e in observations for link in e.get("motion_links", [])
            ):
                obj["optical_artifact"] = reason
