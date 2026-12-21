"""Video registration. No assumed rotation speed or fixed centre."""

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .settings import CENTER, RADIUS

VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v"}
BINS = 720


def decode(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Не удалось открыть видео. Проверьте поддержку HEVC в OpenCV.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            seconds = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            yield index, seconds if seconds > 0 else index / fps, image, count
            index += 1
        if not index or index + 1 < count:
            raise ValueError(f"Декодировано {index} из {count} кадров")
    finally:
        cap.release()


def rings(gray):
    """Robust intersection of radial gradient lines from several concentric rims."""
    size = min(gray.shape)
    mid = np.array(gray.shape[::-1]) / 2
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    grad = np.hypot(dx, dy)
    y, x = np.nonzero(grad > 24)
    use = np.hypot(x - mid[0], y - mid[1]) < size * 0.466
    x, y = x[use][::3], y[use][::3]
    a = np.stack([dy[y, x], -dx[y, x]], 1) / grad[y, x, None]
    b = np.sum(a * np.stack([x, y], 1), axis=1)
    center = mid
    if len(a) >= 80:
        for _ in range(6):
            w = (1 / (1 + ((a @ center - b) / 20) ** 2)) ** 0.5
            proposal = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
            if np.linalg.norm(proposal - mid) > size * 0.15:
                break
            center = proposal
    return center


def marker_profile(image, center, color):
    """Angular trace of chromatic excess on the outer third of the image."""
    r = round(min(image.shape[:2]) * 0.56)
    polar = cv2.warpPolar(image, (r, BINS), tuple(center), r, cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS)[
        :, round(r * 0.61) :
    ]
    target = np.array(list(bytes.fromhex(color[1:]))[::-1], np.float32)
    axis = target - target.mean()
    axis /= max(1, np.abs(axis).sum() / 2)
    chroma = polar.astype(np.float32) @ axis
    strength = np.maximum(chroma, 0) / np.sqrt(24 + polar.max(axis=2).astype(np.float32))
    profile = np.partition(strength, -9, axis=1)[:, -9:].mean(axis=1)
    return gaussian_filter1d(profile, 4, mode="wrap"), strength.argmax(axis=1) + round(r * 0.61)


def follow(profiles):
    # Dynamic programming on a cylinder. A bright reflection cannot teleport
    # the path. Subtract the persistent response at each camera angle.
    signal = profiles - np.median(profiles, axis=0)
    score = np.clip(signal, 0, 4)
    previous = score[0]
    offsets = np.arange(-6, 7)
    parents = np.zeros(score.shape, np.int8)
    for i in range(1, len(score)):
        choices = np.stack([np.roll(previous, j) - 0.026 * j * j for j in offsets])
        parents[i] = offsets[choices.argmax(axis=0)]
        previous = choices.max(axis=0) + score[i]
    path = [previous.argmax()]
    for i in range(len(score) - 1, 0, -1):
        path.append((path[-1] - parents[i, path[-1]]) % BINS)
    raw = np.unwrap(np.array(path[::-1]) * 2 * np.pi / BINS) * 180 / np.pi
    weights = np.take_along_axis(signal, (np.array(path[::-1])[:, None] + np.arange(-16, 17)) % BINS, axis=1)
    weights = np.maximum(weights - weights.max(axis=1, keepdims=True) * 0.35, 0)
    raw += weights @ np.arange(-16, 17) / np.maximum(weights.sum(axis=1), 1e-5) / 2
    good = weights.max(axis=1) > 0.24
    idx = np.flatnonzero(good)
    if len(idx):
        raw = np.interp(np.arange(len(raw)), idx, raw[idx])
    return gaussian_filter1d(raw, 2), good


def capture(path, settings, progress=None, previews=None):
    profiles, distances, centers, times, focus, edges = [], [], {}, [], [], []
    for i, t, image, count in decode(path):
        if progress and i % 10 == 0:
            progress(i, count or i + 1, "Движение метки")
        h, w = image.shape[:2]
        if min(h, w) < 128:
            raise ValueError("Слишком маленькое видео")
        scale = 540 / min(h, w)
        small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        if previews is not None and not cv2.imwrite(str(previews / f"{name_for(i)}.jpg"), small):
            raise OSError("Нет места для превью")
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if i % 6 == 0:
            center = rings(gray)
            centers[i] = center
            polar = cv2.warpPolar(
                gray, (270, 360), tuple(center), 270, cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS
            )
            edges.append(np.abs(polar[:, 2:].astype(float) - polar[:, :-2]).mean(0))
        profile, distance = marker_profile(small, center, settings.blue_color)
        profiles.append(profile)
        distances.append(distance)
        times.append(t)
        x, y = np.rint(center).astype(int)
        roi = gray[y - 136 : y + 136, x - 136 : x + 136]
        focus.append(float(np.mean(np.minimum(np.abs(cv2.Laplacian(roi, cv2.CV_32F)), 25))))
    ticks = np.arange(len(times))
    xy = np.array([np.interp(ticks, list(centers), values) for values in zip(*centers.values())]).T
    angles, good = follow(np.asarray(profiles))
    # Use the inner strong edge at the start of a bank of mechanical rings.
    energy = np.median(edges, axis=0)
    band = np.arange(145, 221)
    prior = 270 * settings.radius_ratio
    strength = energy[band - 1] * np.exp(-0.5 * ((band - prior) / 26) ** 2)
    radius = int(band[strength.argmax()]) if strength.max() > 4 else round(prior)
    observed = np.array(distances)[ticks, np.rint(angles * 2).astype(int) % BINS]
    # The same tape may appear reflected deep inside the glass.
    typical = np.median(observed[good]) if good.any() else 245
    distance = median_filter(np.where(abs(observed - typical) < 22, observed, typical), 17)
    if good.any():
        distance = np.interp(ticks, ticks[good], distance[good])
    return {
        "width": w,
        "height": h,
        "seconds": times,
        "xy": xy / scale,
        "angle": angles + 90 - 360 * math.floor((angles[0] + 90) / 360),
        "good": good,
        "distance": distance / scale,
        "radius": radius / scale,
        "focus": focus,
    }


def name_for(i):
    return f"video-{i:06d}"


def register(track, settings):
    n = len(track["seconds"])
    keys = {i: settings.overrides[name_for(i)] for i in range(n) if name_for(i) in settings.overrides}
    ticks = np.arange(n)

    def correct(values, anchors, circular=False):
        if not anchors:
            return values
        delta = np.array([v - values[i] for i, v in anchors.items()])
        if circular:
            delta = np.rad2deg(np.unwrap(np.deg2rad((delta + 180) % 360 - 180)))
        return values + np.interp(ticks, list(anchors), delta)

    cx, cy, r = [
        correct(v, {i: float(k[field]) for i, k in keys.items() if field in k})
        for field, v in zip(("cx", "cy", "radius"), (*track["xy"].T, np.full(n, track["radius"])))
    ]
    anchors, distances = {}, {}
    for i, k in keys.items():
        if "marker2" in k:
            x, y = k["marker2"]
            distances[i] = math.hypot(x - cx[i], y - cy[i])
            if distances[i] < 5:
                raise ValueError("Метка слишком близка к центру")
            anchors[i] = math.degrees(math.atan2(x - cx[i], cy[i] - y))
        if "rotation" in k:
            anchors[i] = float(k["rotation"])

    def bounded(values, edits):
        # Corrections inside a gap should not rotate the whole movie. Keep
        # neighbouring good reads outside the correction interval as anchors.
        points = dict(edits)
        for i in edits:
            for step in (-1, 1):
                for j in range(i + step, n if step > 0 else -1, step):
                    if j in edits:
                        break
                    if track["good"][j] and (not track["good"][i] or abs(i - j) >= 12):
                        points[j] = values[j]
                        break
        return dict(sorted(points.items()))

    angle = correct(track["angle"], bounded(track["angle"], anchors), True)
    distance = correct(track["distance"], bounded(track["distance"], distances))
    if not track["good"].any():
        angle = (
            np.interp(ticks, list(anchors), np.rad2deg(np.unwrap(np.deg2rad(list(anchors.values())))))
            if anchors
            else np.zeros(n)
        )
    frames = []
    for i in range(n):
        x, y, radius = float(cx[i]), float(cy[i]), float(r[i])
        if not (
            0 <= x < track["width"]
            and 0 <= y < track["height"]
            and 10 < radius <= max(track["width"], track["height"])
            and math.isfinite(angle[i])
        ):
            raise ValueError(f"Некорректная привязка на кадре {i}")
        a = math.radians(angle[i])
        marker = [x + distance[i] * math.sin(a), y - distance[i] * math.cos(a)]
        matrix = cv2.getRotationMatrix2D((x, y), float(angle[i]), RADIUS / radius)
        matrix[:, 2] += [CENTER - x, CENTER - y]
        source = (
            "manual"
            if i in anchors
            else "tracked"
            if track["good"][i]
            else "interpolated"
            if track["good"].any() or anchors
            else "missing"
        )
        quality = "estimated" if source == "tracked" else "manual" if source == "manual" else "review"
        if (
            not math.isfinite(distance[i])
            or distance[i] <= 0
            or distance[i] > 2 * max(track["width"], track["height"])
        ):
            raise ValueError(f"Некорректная метка на кадре {i}")
        if source == "missing" or keys.get(i, {}).get("excluded"):
            quality = "excluded"
        frames.append(
            {
                "index": i,
                "name": name_for(i),
                "seconds": round(track["seconds"][i], 4),
                "cx": x,
                "cy": y,
                "radius": radius,
                "width": track["width"],
                "height": track["height"],
                "rotation": float(angle[i]),
                "marker_source": source,
                "quality": quality,
                "boundary_source": "manual"
                if any(k in keys.get(i, {}) for k in ("cx", "cy", "radius"))
                else "circle estimate",
                "markers": [None, marker if source != "missing" else None],
                "matrix": matrix.tolist() if quality != "excluded" else None,
            }
        )
    return frames


def select_frames(frames, track, settings):
    """Keep the sharpest view per angular interval and every user key."""
    angle = np.array([f["rotation"] for f in frames])
    if np.ptp(angle) < 10:
        angle = np.arange(len(angle))
    groups = np.minimum(
        settings.video_frames - 1,
        ((angle - angle.min()) * settings.video_frames / max(1, np.ptp(angle))).astype(int),
    )
    keep = {0, len(frames) - 1}
    for g in np.unique(groups):
        indices = np.flatnonzero(groups == g)
        keep.add(
            max(
                indices,
                key=lambda i: (frames[i]["quality"] != "excluded", track["good"][i], track["focus"][i]),
            )
        )
    keep.update(f["index"] for f in frames if f["name"] in settings.overrides)
    return sorted(map(int, keep))
