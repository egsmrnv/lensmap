"""Measure object-level precision and recall against independent line annotations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .detection import samples
from .label import registration
from .line_review import line_groups, map_candidates


def evaluate(objects, truth, tolerance=5):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive")
    detected = [
        np.concatenate([samples(o["geometry"]) for o in group])
        for group in line_groups(map_candidates(objects, automatic_only=True)).values()
    ]
    expected = []
    for line in truth:
        points = np.asarray(line, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or not 2 <= len(points)
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points > 1000).any()
            or not np.ptp(points, axis=0).any()
        ):
            raise ValueError("Expected non-degenerate polylines on the 0–1000 map")
        expected.append(samples({"points": points}))
    hits = np.zeros((len(expected), len(detected)), dtype=int)
    for i, p in enumerate(expected):
        for j, q in enumerate(detected):
            if np.any(p.min(0) > q.max(0) + tolerance) or np.any(q.min(0) > p.max(0) + tolerance):
                continue
            hits[i, j] = min(np.mean(cKDTree(a).query(b)[0] <= tolerance) for a, b in ((p, q), (q, p))) >= 0.6
    tp = int(hits[linear_sum_assignment(hits, maximize=True)].sum())
    return {
        "tp": tp,
        "fp": len(detected) - tp,
        "fn": len(expected) - tp,
        "precision": tp / len(detected) if detected else None,
        "recall": tp / len(expected) if expected else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--tolerance", type=float, default=5)
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text())
    truth = json.loads(args.truth.read_text())
    if truth.get("complete", True) is not True or any(
        r["kind"] == "pending" for r in truth.get("records", [])
    ):
        parser.error("Разметка ещё не завершена. Проверьте спорные линии и весь круг.")
    if "registration" in truth and truth["registration"] != registration(result):
        parser.error("Кадры или геометрия изменились. Проверьте совмещение эталона.")
    if truth["file"] != result["video"]["file"]:
        parser.error("Разметка относится к другому видео")
    print(
        json.dumps(
            {
                "coverage": result["video"]["metrics"]["coverage"],
                **evaluate(result["objects"], truth["lines"], args.tolerance),
            },
            indent=2,
        )
    )
