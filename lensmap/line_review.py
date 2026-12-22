"""Separate point-like responses from tracks, and relate observed video fragments."""

from collections import defaultdict

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from .settings import SIZE


def line_profile(gray, ends, area):
    """Measure ridge contrast along a segment, allowing subpixel fitting error."""
    vector = ends[1] - ends[0]
    length = np.linalg.norm(vector)
    normal = np.array([-vector[1], vector[0]]) / length
    axis = np.linspace(*ends, round(length) + 1)
    offsets = np.arange(-4.5, 4.51, 0.5)[:, None, None]
    coords = (axis[None] + offsets * normal).astype(np.float32)
    strip = cv2.remap(gray, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Centre ±1.5 px, both flanks 3 px from each proposed centre.
    ridge = (strip[6:13] - np.maximum(strip[:7], strip[12:])).max(axis=0)
    low, high = np.percentile(ridge[2:-2], [25, 90])
    peaks = find_peaks(ridge, distance=4, height=max(3, high * 0.52), prominence=max(2, high * 0.28))[0]
    valleys = sum(ridge[i:j].min() < 0.48 * min(ridge[i], ridge[j]) for i, j in zip(peaks, peaks[1:]))
    aspect = length * length / area
    # A couple of bright inclusions on a long continuous scratch are not a chain.
    if valleys >= 2 and valleys * 16 >= length:
        pattern = "chain"
    elif aspect < 8 and low < 0.68 * high:
        pattern = "spot"
    else:
        pattern = "ridge"
    return dict(pattern=pattern, aspect=round(float(aspect), 2), valleys=int(valleys))


def _segment(item):
    return np.asarray(item["geometry"]["points"], dtype=float) * (SIZE / 1000)


def _alignment(a, b):
    """Reject incompatible directions, then measure lateral offset and signed gap."""
    da, db = a[1] - a[0], b[1] - b[0]
    da /= np.linalg.norm(da)
    db /= np.linalg.norm(db)
    if da @ db < 0:
        db = -db
    cosine = da @ db
    if cosine < np.cos(np.deg2rad(10)):
        return None
    along = da + db
    along /= np.linalg.norm(along)
    across = np.array([-along[1], along[0]])
    ua, ub = a @ along, b @ along
    lo, hi = max(min(ua), min(ub)), min(max(ua), max(ub))
    mid = (lo + hi) / 2
    at_a = a[0] + da * ((mid - ua[0]) / (da @ along))
    at_b = b[0] + db * ((mid - ub[0]) / (db @ along))
    return abs((at_a - at_b) @ across), lo - hi


def _compatible(a, b):
    geometry = _alignment(_segment(a), _segment(b))
    if geometry is None:
        return False
    offset, gap = geometry
    if offset > 6 or gap > 20:
        return False
    # Same-frame neighbours must meet along the axis. Registration drift
    # cannot justify an offset between two lines visible in the same image.
    left = {e["frame"]: _segment(e) for e in a["evidence"]}
    right = {e["frame"]: _segment(e) for e in b["evidence"]}
    common = left.keys() & right.keys()
    if common:
        joins = [_alignment(left[k], right[k]) for k in sorted(common)]
        matches = [link[1] for link in joins if link is not None and link[0] <= 2 and -3 <= link[1] <= 18]
        if not matches:
            return False
        if min(matches) <= 4 or len(matches) >= 2:
            return True
    # One large gap, or no common view: require overlap on two
    # independently observed pairs, without reusing the same frame.
    overlaps = []
    for ka, p in left.items():
        for kb, q in right.items():
            if ka == kb:
                continue
            link = _alignment(p, q)
            if link is not None and link[0] <= 1.5 and link[1] <= -6:
                if any(ka not in pair and kb not in pair for pair in overlaps):
                    return True
                overlaps.append((ka, kb))
    return False


def _coherent(items):
    """Prevent a chain of locally plausible joins from walking around a ring."""
    segments = np.stack([_segment(o) for o in items])
    points = segments.reshape(-1, 2)
    centered = points - points.mean(axis=0)
    along, across = np.linalg.svd(centered, full_matrices=False)[2]
    d = segments[:, 1] - segments[:, 0]
    return np.max(abs(centered @ across)) <= 6 and np.all(
        abs(d @ along) >= np.cos(np.deg2rad(10)) * np.linalg.norm(d, axis=1)
    )


def review_lines(objects):
    """Keep original geometry, IDs, motion tests and every observation available."""
    lines = []
    for obj in objects:
        if obj["category"] != "Line" or obj["source"] != "automatic":
            continue
        obj.pop("line_group", None)
        obj.pop("line_pattern", None)
        votes = [e["line_profile"]["pattern"] for e in obj["evidence"]]
        if votes.count("ridge") * 2 < len(votes):
            obj["line_pattern"] = "chain" if votes.count("chain") >= votes.count("spot") else "spot"
        elif obj["motion"] == "glass":
            lines.append(obj)
    if len(lines) < 2:
        return
    # Index endpoints; include containment where a short segment is wholly
    # inside a longer one by also indexing its sampled interior.
    points, owners = [], []
    for i, item in enumerate(lines):
        p = _segment(item)
        samples = np.linspace(*p, max(2, int(np.linalg.norm(p[1] - p[0]) / 12) + 2))
        points.extend(samples)
        owners.extend([i] * len(samples))
    pairs = {(owners[i], owners[j]) for i, j in cKDTree(points).query_pairs(22) if owners[i] != owners[j]}
    groups = [[i] for i in range(len(lines))]
    for i, j in sorted(pairs):
        if groups[i] is groups[j] or not _compatible(lines[i], lines[j]):
            continue
        merged = groups[i] + groups[j]
        if _coherent([lines[k] for k in merged]):
            for k in merged:
                groups[k] = merged
    for i, members in enumerate(groups):
        if len(members) > 1 and members[0] == i:
            leader = max(members, key=lambda k: np.linalg.norm(np.diff(_segment(lines[k]), axis=0)))
            for k in members:
                lines[k]["line_group"] = lines[leader]["id"]


def map_candidates(objects, *, automatic_only=False):
    return [
        o
        for o in objects
        if (o.get("motion") == "glass" and o.get("source") != "manual"
            and (not (o.get("line_pattern") or o.get("optical_artifact"))
                 or (not automatic_only and o.get("keep_line"))))
        or (not automatic_only and o.get("source") == "manual")
    ]


def line_groups(objects):
    groups = defaultdict(list)
    for i, obj in enumerate(objects):
        if obj["category"] == "Line":
            groups[obj.get("line_group", obj.get("id", i))].append(obj)
    return groups
