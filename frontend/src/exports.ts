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
): Result {
  return {
    ...result,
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
    for (const object of result.objects.filter(
      (o) => o.category === category,
    )) {
      const g = object.geometry;
      const node = document.createElementNS(
        svg.namespaceURI,
        g.type === "point" ? "circle" : "polyline",
      );
      node.setAttribute("id", object.id);
      if (g.type === "point") {
        node.setAttribute("cx", String(g.points[0][0]));
        node.setAttribute("cy", String(g.points[0][1]));
        node.setAttribute("r", String(Math.max(1.5, g.radius ?? 2)));
        node.setAttribute("fill", result.settings.colors[category]);
        node.setAttribute("stroke", "none");
      } else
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
    ctx.strokeStyle = ctx.fillStyle = result.settings.colors[o.category];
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
