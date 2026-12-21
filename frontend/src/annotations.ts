import type { Defect, Frame, XY, Motion } from "./types";

export const motionLabels: Record<Motion, string> = {
  glass: "Вращаются со стеклом",
  sensor: "На месте в кадре",
  ambiguous: "Противоречивые",
  unknown: "Недостаточно данных",
  manual: "Ручные точки",
};

// The same inverse projection drives display, hit testing and the photo export.
export function photoMatrix(frame: Frame) {
  if (!frame.matrix) return undefined;
  const [[a, b, c], [d, e, f]] = frame.matrix;
  return new DOMMatrix([a, d, b, e, c, f]).inverse().scale(1.6);
}

export function originalTransform(frame: Frame) {
  const matrix = photoMatrix(frame);
  if (!matrix || !frame.width || !frame.height) return undefined;
  const k = 1000 / Math.max(frame.width, frame.height);
  return new DOMMatrix()
    .translate((1000 - frame.width * k) / 2, (1000 - frame.height * k) / 2)
    .scale(k)
    .multiply(matrix);
}

export function projectOnto(objects: Defect[], frameId: string) {
  return objects.map((o) => {
    const local = o.evidence.find((e) => e.frame === frameId);
    return local ? { ...o, geometry: local.geometry } : o;
  });
}

// A frame edit removes only its observation. Drop motion links pointing at
// removed observations, including links on other, stationary-image objects.
export function removeMarks(
  objects: Defect[],
  ids: Set<string>,
  frameId?: string,
): Defect[] {
  const keep = (id: string, frame: string) =>
    !ids.has(id) || (!!frameId && frameId !== frame);
  const next: Defect[] = [];
  for (const obj of objects) {
    const evidence = obj.evidence.filter((e) => keep(obj.id, e.frame));
    if (!evidence.length) continue;
    let changed = evidence.length !== obj.evidence.length;
    const remaining = evidence.map((e) => {
      if (!e.motion_links) return e;
      const links = e.motion_links.filter((link) => keep(link.id, link.frame));
      if (links.length === e.motion_links.length) return e;
      changed = true;
      return { ...e, motion_links: links };
    });
    if (!changed) {
      next.push(obj);
      continue;
    }
    const first = remaining[0];
    const spaces = new Set(
      remaining.flatMap((e) => e.motion_links?.map((link) => link.space) ?? []),
    );
    const base = first.confidence ?? obj.confidence;
    const updated: Defect = {
      ...obj,
      evidence: remaining,
      geometry: first.geometry,
      score: first.score,
      confidence:
        base !== null && obj.category === "Line"
          ? Math.min(
              0.96,
              Math.round((base + 0.06 * (remaining.length - 1)) * 1000) / 1000,
            )
          : base,
    };
    if (obj.category === "Point" || obj.motion)
      updated.motion =
        spaces.size > 1
          ? "ambiguous"
          : spaces.has("glass")
            ? "glass"
            : spaces.has("sensor")
              ? "sensor"
              : "unknown";
    next.push(updated);
  }
  return next;
}

function distance(p: XY, a: XY, b: XY) {
  const x = b[0] - a[0],
    y = b[1] - a[1];
  const t = Math.min(
    1,
    Math.max(0, ((p[0] - a[0]) * x + (p[1] - a[1]) * y) / (x * x + y * y || 1)),
  );
  return Math.hypot(p[0] - a[0] - t * x, p[1] - a[1] - t * y);
}

export function hitMarks(visible: Defect[], a: XY, b: XY, radius: number) {
  const ids = new Set<string>();
  // A tap picks just one mark, even if several fit inside the brush.
  if (a[0] === b[0] && a[1] === b[1]) {
    let nearest = Infinity;
    for (const obj of visible) {
      const { points, type } = obj.geometry;
      const d =
        type === "point"
          ? distance(a, points[0], points[0])
          : points
              .slice(1)
              .reduce(
                (min, end, i) => Math.min(min, distance(a, points[i], end)),
                Infinity,
              );
      if (d <= nearest && d <= Math.max(radius, obj.geometry.radius ?? 0)) {
        nearest = d;
        ids.clear();
        ids.add(obj.id);
      }
    }
    return ids;
  }
  const steps = Math.max(
    1,
    Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / radius),
  );
  for (const obj of visible) {
    const { points, type } = obj.geometry;
    if (type === "point") {
      if (
        distance(points[0], a, b) <= Math.max(radius, obj.geometry.radius ?? 0)
      )
        ids.add(obj.id);
      continue;
    }
    for (let i = 1; i < points.length; i++) {
      const start = points[i - 1],
        end = points[i];
      if (
        Math.min(start[0], end[0]) > Math.max(a[0], b[0]) + radius ||
        Math.max(start[0], end[0]) < Math.min(a[0], b[0]) - radius ||
        Math.min(start[1], end[1]) > Math.max(a[1], b[1]) + radius ||
        Math.max(start[1], end[1]) < Math.min(a[1], b[1]) - radius
      )
        continue;
      for (let n = 0; n <= steps; n++) {
        if (
          distance(
            [
              a[0] + ((b[0] - a[0]) * n) / steps,
              a[1] + ((b[1] - a[1]) * n) / steps,
            ],
            start,
            end,
          ) <= radius
        ) {
          ids.add(obj.id);
          break;
        }
      }
      if (ids.has(obj.id)) break;
    }
  }
  return ids;
}
