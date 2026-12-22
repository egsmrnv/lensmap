import { groupLines, markColor, photoMatrix, projectOnto } from "./annotations";
import { categories, type Result, type Defect } from "./types";
function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
export function updatedResult(
  result: Result,
  objects: Defect[],
  colors: Result["settings"]["colors"],
  reference?: string,
): Result {
  const counts = new Map<string, number>();
  for (const obj of objects)
    for (const e of obj.evidence)
      counts.set(e.frame, (counts.get(e.frame) ?? 0) + 1);
  return {
    ...result,
    reference_frame: reference,
    frames: result.frames.map((f) => ({
      ...f,
      candidate_count: counts.get(f.id) ?? 0,
    })),
    objects,
    settings: { ...result.settings, colors },
    counts: Object.fromEntries(
      categories.map((c) => [
        c,
        objects.filter((o) => o.category === c).length,
      ]),
    ) as Result["counts"],
  };
}
export function exportResult(result: Result, format: "json" | "svg" | "png") {
  if (format === "json") {
    download(
      new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }),
      "lensmap.json",
    );
    return;
  }
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  svg.setAttribute("viewBox", "0 0 1000 1000");
  svg.setAttribute("width", "1000");
  svg.setAttribute("height", "1000");
  for (const category of categories) {
    const group = document.createElementNS(svg.namespaceURI, "g");
    group.setAttribute("id", category.toLowerCase());
    group.setAttribute("stroke", result.settings.colors[category]);
    group.setAttribute("fill", "none");
    group.setAttribute("stroke-width", "1.5");
    group.setAttribute("stroke-linecap", "round");
    group.setAttribute("stroke-linejoin", "round");
    for (const object of groupLines(
      result.objects.filter((o) => o.category === category),
    )) {
      const g = object.geometry;
      const node = document.createElementNS(
        svg.namespaceURI,
        g.type === "point" ? "circle" : object.fragments ? "path" : "polyline",
      );
      node.setAttribute("id", object.id);
      if (object.optical_artifact)
        node.setAttribute("stroke", markColor(object, result.settings.colors));
      if (g.type === "point") {
        node.setAttribute("cx", String(g.points[0][0]));
        node.setAttribute("cy", String(g.points[0][1]));
        node.setAttribute("r", String(Math.max(1.5, g.radius ?? 2)));
        node.setAttribute("fill", result.settings.colors[category]);
        node.setAttribute("stroke", "none");
      } else if (object.fragments)
        node.setAttribute(
          "d",
          object.fragments
            .map(
              (part) =>
                "M" + part.geometry.points.map((p) => p.join(",")).join(" L"),
            )
            .join(" "),
        );
      else
        node.setAttribute("points", g.points.map((p) => p.join(",")).join(" "));
      group.append(node);
    }
    svg.append(group);
  }
  if (format === "svg") {
    download(
      new Blob([new XMLSerializer().serializeToString(svg)], {
        type: "image/svg+xml",
      }),
      "lensmap.svg",
    );
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 2000;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas unavailable");
  ctx.scale(2, 2);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = 1.5;
  for (const o of result.objects) {
    const g = o.geometry;
    ctx.strokeStyle = ctx.fillStyle = markColor(o, result.settings.colors);
    ctx.beginPath();
    if (g.type === "point") {
      ctx.arc(...g.points[0], Math.max(1.5, g.radius ?? 2), 0, Math.PI * 2);
      ctx.fill();
    } else {
      g.points.forEach(([x, y], i) =>
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y),
      );
      ctx.stroke();
    }
  }
  canvas.toBlob((blob) => {
    if (blob) download(blob, "lensmap.png");
  }, "image/png");
}

export async function exportPhoto(result: Result, src: string) {
  const frame = result.frames.find((f) => f.id === result.reference_frame);
  const matrix = frame && photoMatrix(frame);
  if (!matrix) throw new Error("Выберите эталонное фото");
  const image = new Image();
  image.src = src;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Не удалось подготовить фото");
  ctx.drawImage(image, 0, 0);
  ctx.setTransform(matrix);
  ctx.lineJoin = ctx.lineCap = "round";
  ctx.lineWidth = 1.4;
  for (const obj of projectOnto(result.objects, result.reference_frame!)) {
    const { type, points, radius } = obj.geometry;
    ctx.strokeStyle = markColor(obj, result.settings.colors);
    ctx.beginPath();
    if (type === "point")
      ctx.arc(...points[0], Math.max(2.2, radius ?? 2), 0, 2 * Math.PI);
    else
      points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
  }
  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob(resolve, "image/png"),
  );
  if (!blob) throw new Error("Не удалось сохранить фото");
  download(blob, "lensmap-overlay.png");
}
