"""Compare observed polylines with approximate, independently drawn reference maps.

All distances use the existing 0–1000 inspection coordinates. The reference is
never used by the detector, to fit registration, or to select a threshold.
"""

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .settings import SIZE

TOLERANCES = (5, 10, 20)
DIRECTION_COSINE = float(np.cos(np.deg2rad(30)))
CLASSIFIED_LINES = {"Scratch", "Micro-scratch"}
SVG_NS = "http://www.w3.org/2000/svg"
TOKEN = re.compile(r"[A-Za-z]|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass
class Line:
    id: str
    vertices: np.ndarray
    category: str = "Reference"


@dataclass
class Samples:
    positions: np.ndarray
    tangents: np.ndarray
    weights: np.ndarray
    owners: np.ndarray


def read_reference(path: Path) -> list[Line]:
    root = ET.parse(path).getroot()
    if root.get("viewBox", "").split() != ["0", "0", "1000", "1000"]:
        raise ValueError(f"Unsupported reference coordinate system: {path}")
    group = next((g for g in root.iter() if g.attrib.get("id") == "scratches"), None)
    if group is None:
        raise ValueError(f"Missing scratches group: {path}")
    lines = []
    for element in group:
        if element.tag not in (f"{{{SVG_NS}}}path", "path"):
            raise ValueError(f"Unsupported reference element: {element.tag}")
        tokens = TOKEN.findall(element.get("d", ""))
        if len(tokens) < 6 or len(tokens) % 3 or tokens[0] != "M":
            raise ValueError(f"Expected absolute M/L polyline: {element.get('id')}")
        if any(tokens[i] != "L" for i in range(3, len(tokens), 3)):
            raise ValueError(f"Unsupported reference path: {element.get('id')}")
        vertices = np.array([[float(tokens[i+1]), float(tokens[i+2])]
                             for i in range(0, len(tokens), 3)])
        lines.append(Line(element.get("id", f"ref-{len(lines)+1}"), vertices))
    return lines


def sample_lines(lines: list[Line]) -> Samples:
    positions, tangents, weights, owners = [], [], [], []
    for index, line in enumerate(lines):
        for start, end in zip(line.vertices[:-1], line.vertices[1:]):
            direction = end - start
            length = np.linalg.norm(direction)
            if length <= 0:
                continue
            count = max(1, int(np.ceil(length)))
            fractions = (np.arange(count) + .5) / count
            positions.append(start + fractions[:, None] * direction)
            tangents.append(np.repeat((direction / length)[None, :], count, axis=0))
            weights.append(np.full(count, length / count))
            owners.append(np.full(count, index, dtype=int))
    if not positions:
        return Samples(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int))
    return Samples(np.concatenate(positions), np.concatenate(tangents),
                   np.concatenate(weights), np.concatenate(owners))


def matching_distances(source: Samples, target: Samples) -> tuple[np.ndarray, np.ndarray]:
    """Nearest tangent-compatible observation, up to the largest test distance."""
    distances = np.full(len(source.positions), np.inf)
    owners = np.full(len(source.positions), -1, dtype=int)
    if not len(target.positions) or not len(source.positions):
        return distances, owners
    neighbors = cKDTree(target.positions).query_ball_point(source.positions, max(TOLERANCES))
    for index, nearby in enumerate(neighbors):
        if not nearby:
            continue
        candidates = np.asarray(nearby)
        aligned = np.abs(target.tangents[candidates] @ source.tangents[index]) >= DIRECTION_COSINE
        candidates = candidates[aligned]
        if candidates.size:
            nearby_distances = np.linalg.norm(target.positions[candidates] - source.positions[index], axis=1)
            nearest = int(np.argmin(nearby_distances))
            distances[index] = nearby_distances[nearest]
            owners[index] = target.owners[candidates[nearest]]
    return distances, owners


def weighted_fraction(weights, mask):
    total = float(weights.sum())
    return round(float(weights[mask].sum() / total), 4) if total else None


def line_fractions(samples: Samples, distances, count, tolerance):
    return [weighted_fraction(samples.weights[samples.owners == i],
                              distances[samples.owners == i] <= tolerance)
            for i in range(count)]


def compare_geometry(reference: list[Line], candidates: list[Line]) -> dict:
    a, b = sample_lines(reference), sample_lines(candidates)
    a_to_b, nearest = matching_distances(a, b)
    b_to_a, _ = matching_distances(b, a)
    metrics = {}
    per_reference = {line.id: {"id": line.id, "fraction_near_candidates": {}, "nearby_candidate_ids": {}}
                     for line in reference}
    for distance in TOLERANCES:
        reference_fractions = line_fractions(a, a_to_b, len(reference), distance)
        candidate_fractions = line_fractions(b, b_to_a, len(candidates), distance)
        for index, line in enumerate(reference):
            support = (a.owners == index) & (a_to_b <= distance)
            nearby = np.unique(nearest[support])
            per_reference[line.id]["fraction_near_candidates"][str(distance)] = reference_fractions[index]
            per_reference[line.id]["nearby_candidate_ids"][str(distance)] = [candidates[i].id for i in nearby]
        metrics[str(distance)] = {
            "reference_length_fraction_near_candidates": weighted_fraction(a.weights, a_to_b <= distance),
            "candidate_length_fraction_near_reference": weighted_fraction(b.weights, b_to_a <= distance) if reference else None,
            "reference_lines_at_least_half_covered": sum(f is not None and f >= .5 for f in reference_fractions),
            "candidate_lines_at_least_half_near_reference": sum(f is not None and f >= .5 for f in candidate_fractions) if reference else None,
        }
    return {
        "candidate_lines": len(candidates),
        "candidate_length": round(float(b.weights.sum()), 2),
        "at_tolerance": metrics,
        "reference_lines": list(per_reference.values()),
    }


def diagnostic_support(reference, result, directory):
    """Reference-path proximity to usable pixels and the pre-vectorization mask."""
    sampled = sample_lines(reference)
    if not len(sampled.positions):
        return {"reference_length_usable": None, "reference_length_near_line_response": None}
    response = np.zeros((SIZE, SIZE), dtype=bool)
    usable = np.zeros((SIZE, SIZE), dtype=bool)
    for frame in result["frames"]:
        images = frame["images"]
        if "line_candidates" not in images:
            continue
        with Image.open(directory / images["line_candidates"]) as image:
            response |= np.asarray(image) > 0
        with Image.open(directory / images["usable"]) as image:
            usable |= np.asarray(image) > 0
    indices = np.clip(np.round(sampled.positions * SIZE / 1000).astype(int), 0, SIZE - 1)
    x, y = indices.T
    if response.any():
        distance = cv2.distanceTransform((~response).astype(np.uint8), cv2.DIST_L2, 5)[y, x]
        near = distance <= 5 * SIZE / 1000
    else:
        near = np.zeros(len(x), dtype=bool)
    return {
        "reference_length_usable": weighted_fraction(sampled.weights, usable[y, x]),
        "reference_length_near_line_response": weighted_fraction(sampled.weights, near),
        "response_proximity_tolerance": 5,
    }


def write_comparison(path, reference, candidates):
    """A visual overlay with independent reference and detected-line groups."""
    root = ET.Element("svg", xmlns=SVG_NS, viewBox="0 0 1000 1000", width="1000", height="1000")
    ET.SubElement(root, "rect", width="1000", height="1000", fill="#131820")
    ET.SubElement(root, "circle", cx="500", cy="500", r="480", fill="none", stroke="#64748b", **{"stroke-width": "1"})
    groups = (
        ("uncertain", [line for line in candidates if line.category == "Uncertain"], "#64748b", "1", ".65"),
        ("classified", [line for line in candidates if line.category in CLASSIFIED_LINES], "#f59e0b", "1.8", ".9"),
        ("reference", reference, "#2dd4bf", "2.2", "1"),
    )
    for name, lines, color, width, opacity in groups:
        group = ET.SubElement(root, "g", id=name, fill="none", stroke=color,
                              **{"stroke-width": width, "opacity": opacity, "stroke-linecap": "round"})
        for line in lines:
            vertices = " ".join(f"{x:.3f},{y:.3f}" for x, y in line.vertices)
            ET.SubElement(group, "polyline", id=f"{name}-{line.id}", points=vertices)
    for index, (label, color) in enumerate((
        ("Reference", "#2dd4bf"), ("Scratch / Micro-scratch", "#f59e0b"), ("Uncertain", "#64748b"),
    )):
        text = ET.SubElement(root, "text", x="22", y=str(22 + index * 19),
                             fill=color, **{"font-size": "13", "font-family": "sans-serif"})
        text.text = label
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def compare_reference(path: Path, result: dict, directory: Path) -> dict:
    reference = read_reference(path)
    candidates = [
        Line(obj["id"], np.asarray(obj["geometry"]["points"]), obj["category"])
        for obj in result["objects"] if obj["geometry"]["type"] == "polyline"
    ]
    classified = [line for line in candidates if line.category in CLASSIFIED_LINES]
    write_comparison(directory / "reference-comparison.svg", reference, candidates)
    sampled = sample_lines(reference)
    return {
        "reference_lines": len(reference),
        "reference_length": round(float(sampled.weights.sum()), 2),
        "units": "viewBox units (0–1000), not physical dimensions",
        "direction_tolerance_degrees": 30,
        "classified": compare_geometry(reference, classified),
        "all_lines": compare_geometry(reference, candidates),
        "diagnostics": diagnostic_support(reference, result, directory),
        "warning": "Approximate map alignment and incomplete reference; proximity is not validated precision or recall.",
    }
