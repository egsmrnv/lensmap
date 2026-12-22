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


def marker_sample(path, settings, secondary=False):
    """Read the clicked patch from the decoder, independent of display corrections."""
    name = settings.video_secondary_sample if secondary else settings.video_marker
    x, y = settings.overrides[name]["marker1" if secondary else "marker2"]
    for i, _, image, _ in decode(path):
        if name_for(i) != name:
            continue
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Образец метки вне кадра")
        x, y = int(x), int(y)
        scale = 540 / min(w, h)
        small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        center = rings(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        dx, dy = np.array([x, y]) * scale - center
        radius = math.hypot(dx, dy)
        if radius < 35:
            raise ValueError("Выберите метку на оправе, дальше от центра")
        angle = round(math.atan2(dy, dx) * BINS / (2 * math.pi)) % BINS
        target = np.median(image[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3], axis=(0, 1))
        return (i, angle), target, round(radius)
    raise ValueError("Кадр с образцом метки отсутствует в видео")


def sampled_profile(image, center, target, radius):
    """Trace colour or light/dark contrast in a narrow annulus around the chosen mark."""
    lo, hi = radius - min(54, radius // 5), radius + min(54, radius // 5) + 1
    polar = cv2.warpPolar(image, (hi, BINS), tuple(center), hi, cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS)[
        :, lo:
    ]
    theta = np.arange(BINS)[:, None] * 2 * np.pi / BINS
    x = center[0] + np.cos(theta) * np.arange(lo, hi)
    y = center[1] + np.sin(theta) * np.arange(lo, hi)
    valid = (x >= 1) & (y >= 1) & (x < image.shape[1] - 1) & (y < image.shape[0] - 1)
    rgb = polar.astype(np.float32)
    if np.ptp(target) >= 25:
        axis = target - target.mean()
        axis /= np.abs(axis).sum() / 2
        strength = np.maximum(rgb @ axis, 0) / np.sqrt(24 + rgb.max(axis=2))
    else:
        gray = rgb.mean(axis=2)

        def blur(values):
            return gaussian_filter1d(values.astype(np.float32), 12, axis=0, mode="wrap")

        background = blur(gray * valid) / np.maximum(blur(valid), 1e-4)
        contrast = (gray - background) * (1 if target.mean() >= 128 else -1)
        strength = (
            np.maximum(contrast, 0) / np.sqrt(24 + background) * np.exp(-abs(gray - target.mean()) / 70)
        )
    strength *= np.exp(-0.5 * ((np.arange(lo, hi) - radius) / max(6, radius * 0.10)) ** 2)
    strength[~valid] = 0
    profile = np.partition(strength, -3, axis=1)[:, -3:].mean(axis=1)
    return gaussian_filter1d(profile, 2, mode="wrap"), strength.argmax(axis=1) + lo


def follow(profiles, anchor=None):
    # Dynamic programming on a cylinder. A bright reflection cannot teleport
    # the path. Subtract the persistent response at each camera angle.
    signal = profiles - np.median(profiles, axis=0)
    score = np.clip(signal, 0, 4)
    if anchor is not None:
        i, column = anchor
        value = score[i, column]
        score[i] = -np.inf
        score[i, column] = value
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


def _trace(profiles, distances, local_profiles, sample, scale):
    ticks = np.arange(len(profiles))
    angles, good = follow(np.asarray(profiles), sample[0] if sample else None)
    if local_profiles:
        # Support alone is not a sighting of the chosen mark. Keep the angle
        # estimate but exclude these frames from motion confirmation.
        local = np.asarray(local_profiles)
        local -= np.median(local, axis=0)
        columns = np.rint(angles * 2).astype(int)
        nearby = (columns[:, None] + np.arange(-5, 6)) % BINS
        good &= np.take_along_axis(local, nearby, axis=1).max(axis=1) > 0.37
    observed = np.array(distances)[ticks, np.rint(angles * 2).astype(int) % BINS]
    # The same tape may appear reflected deep inside the glass.
    typical = sample[2] if sample else np.median(observed[good]) if good.any() else 245
    distance = median_filter(np.where(abs(observed - typical) < 22, observed, typical), 17)
    if good.any():
        distance = np.interp(ticks, ticks[good], distance[good])
    return dict(angle=angles + 90 - 360 * math.floor((angles[0] + 90) / 360),
                good=good, distance=distance / scale)


def combine_tracks(primary, secondary, offset):
    """Unwrap across zero and combine independent bearings in the primary reference."""
    a = primary["angle"]
    diff = (secondary["angle"] - offset - a + 180) % 360 - 180
    both = primary["good"] & secondary["good"]
    conflict = both & (np.abs(diff) > 12)
    valid = (primary["good"] | secondary["good"]) & ~conflict
    values = a + np.where(both, diff / 2, np.where(secondary["good"], diff, 0))
    idx = np.flatnonzero(valid)
    if idx.size:
        observed = np.degrees(np.unwrap(np.radians(values[idx])))
        values = np.interp(np.arange(len(a)), idx, observed + 360 * round((values[idx[0]] - observed[0]) / 360))
    return values, valid, np.where(both, abs(diff), np.nan)


def capture(path, settings, progress=None, previews=None):
    centers, times, focus, edges = {}, [], [], []
    channels = []
    for secondary in range(settings.video_marker_count):
        sample_name = settings.video_secondary_sample if secondary else settings.video_marker
        sample = marker_sample(path, settings, secondary) if sample_name else None
        color = settings.orange_color if secondary else settings.blue_color
        if sample:
            color = "#" + bytes(sample[1][::-1].astype(np.uint8)).hex() if np.ptp(sample[1]) >= 25 else None
        channels.append((sample, color, [], [], []))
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
        for sample, color, profiles, distances, local_profiles in channels:
            if sample:
                profile, distance = sampled_profile(small, center, sample[1], sample[2])
                if color:
                    # A reflected copy can support the angle, never its own detection.
                    local_profiles.append(profile.copy())
                    support, _ = marker_profile(small, center, color)
                    profile += 0.42 * support
            else:
                profile, distance = marker_profile(small, center, color)
            profiles.append(profile)
            distances.append(distance)
        times.append(t)
        x, y = np.rint(center).astype(int)
        roi = gray[y - 136 : y + 136, x - 136 : x + 136]
        focus.append(float(np.mean(np.minimum(np.abs(cv2.Laplacian(roi, cv2.CV_32F)), 25))))
    ticks = np.arange(len(times))
    xy = np.array([np.interp(ticks, list(centers), values) for values in zip(*centers.values())]).T
    tracks = []
    for sample, color, profiles, distances, local_profiles in channels:
        track = _trace(profiles, distances, local_profiles, sample, scale)
        track["rgb"] = sample[1][::-1].tolist() if sample else list(bytes.fromhex(color[1:]))
        tracks.append(track)
    angles, good = tracks[0]["angle"], tracks[0]["good"]
    disagreement = np.full(len(times), np.nan)
    if len(tracks) == 2:
        angles, good, disagreement = combine_tracks(*tracks, settings.video_secondary_angle)
    # Use the inner strong edge at the start of a bank of mechanical rings.
    energy = np.median(edges, axis=0)
    band = np.arange(145, 221)
    prior = 270 * settings.radius_ratio
    strength = energy[band - 1] * np.exp(-0.5 * ((band - prior) / 26) ** 2)
    radius = int(band[strength.argmax()]) if strength.max() > 4 else round(prior)
    return {
        "width": w,
        "height": h,
        "marker_rgb": tracks[0]["rgb"],
        "tracks": tracks,
        "disagreement": disagreement,
        "seconds": times,
        "xy": xy / scale,
        "angle": angles,
        "good": good,
        "distance": tracks[0]["distance"],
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
    tracks = track.get("tracks", [track])
    keys_used = [("marker2", 0), ("marker1", settings.video_secondary_angle)][:len(tracks)]
    for i, k in keys.items():
        bearings = []
        for field, offset in keys_used:
            if field not in k:
                continue
            x, y = k[field]
            if not (0 <= x < track["width"] and 0 <= y < track["height"]):
                raise ValueError(f"Метка за пределами кадра {i}")
            length = math.hypot(x - cx[i], y - cy[i])
            if length < 5:
                raise ValueError("Метка слишком близка к центру")
            if field == "marker2":
                distances[i] = length
            bearings.append(math.degrees(math.atan2(x - cx[i], cy[i] - y)) - offset)
        if bearings:
            delta = (bearings[-1] - bearings[0] + 180) % 360 - 180
            if abs(delta) > 12 and "rotation" not in k:
                raise ValueError(f"Кадр {i} · проверьте угол между двумя заданными метками")
            anchors[i] = bearings[0] + delta / 2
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
        markers, sources = [None, None], ["missing", "missing"]
        for j, (field, _) in enumerate(keys_used):
            slot = 1 - j  # Keep the established JSON slots: orange first, blue second.
            trace = tracks[j]
            if field in keys.get(i, {}):
                markers[slot] = keys[i][field]
                sources[slot] = "manual"
            elif trace["good"][i] or (j == 0 and source == "interpolated"):
                found = trace["good"][i]
                bearing = trace["angle"][i] if found and len(tracks) == 2 else angle[i]
                a = math.radians(bearing)
                length = trace["distance"][i] if j else distance[i]
                markers[slot] = [x + length * math.sin(a), y - length * math.cos(a)]
                sources[slot] = "tracked" if found else "interpolated"
        gap = track["disagreement"][i] if len(tracks) == 2 and i not in anchors else np.nan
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
                "markers": markers,
                "marker_sources": sources,
                "marker_disagreement": round(float(gap), 2) if np.isfinite(gap) else None,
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
