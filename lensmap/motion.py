"""Compare two hypotheses for a point: fixed to the glass or fixed in the image."""
from collections import defaultdict
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import angle_difference
from .settings import SIZE


def classify_motion(objects, frames):
    """Store pairwise evidence so editing one frame can invalidate its links."""
    registered = {f["id"]: f for f in frames if f.get("matrix") is not None}
    by_frame = defaultdict(list)
    for obj in objects:
        if obj["category"] != "Point" or obj["source"] != "automatic":
            continue
        for e in obj["evidence"]:
            if e["frame"] in registered:
                by_frame[e["frame"]].append((obj["id"], e))

    coords = {}
    for fid, entries in by_frame.items():
        inverse = cv2.invertAffineTransform(np.asarray(registered[fid]["matrix"], dtype=float))
        glass = np.array([e["geometry"]["points"][0] for _, e in entries], dtype=float)
        raw = cv2.transform((glass * SIZE / 1000)[None], inverse)[0]
        coords[fid] = (glass, raw)

    for a, b in combinations(by_frame, 2):
        fa, fb = registered[a], registered[b]
        if (fa["width"], fa["height"]) != (fb["width"], fb["height"]):
            continue
        angle = abs(angle_difference(fa["rotation"], fb["rotation"]))
        if angle < 12:
            continue
        ga, ra = coords[a]
        gb, rb = coords[b]
        # A near-axis feature barely moves under rotation. Do not let camera
        # translation, scale changes or repeated shots alone count as rotation.
        for space, left, right, tolerance in (("glass", ga, gb, 2.5), ("sensor", ra, rb, 1.5)):
            distances, matches = cKDTree(right).query(left)
            reverse = cKDTree(left).query(right)[1]
            for i in np.flatnonzero(distances <= tolerance):
                j = matches[i]
                if reverse[j] != i:
                    continue
                aid, ae = by_frame[a][i]
                bid, be = by_frame[b][j]
                radius = min(np.linalg.norm(ga[i] - 500), np.linalg.norm(gb[j] - 500))
                if 2 * radius * np.sin(np.deg2rad(angle / 2)) < 8:
                    continue
                if space == "glass":
                    if aid != bid or np.linalg.norm(ra[i] - rb[j]) < 6:
                        continue
                elif np.linalg.norm(ga[i] - gb[j]) < 8:
                    continue
                for evidence, other, frame in ((ae, bid, b), (be, aid, a)):
                    evidence.setdefault("motion_links", []).append({
                        "space": space, "frame": frame, "id": other,
                        "angle": round(angle, 2), "distance": round(float(distances[i]), 3),
                    })

    for obj in objects:
        if obj["category"] != "Point":
            continue
        spaces = {link["space"] for e in obj["evidence"] for link in e.get("motion_links", [])}
        obj["motion"] = ("ambiguous" if len(spaces) > 1 else next(iter(spaces), "unknown"))
