import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  categories,
  defaults,
  labels,
  stages,
  type Category,
  type Defect,
  type Frame,
  type Geometry,
  type Result,
  type Settings,
  type XY,
} from "./types";
import { exportResult, updatedResult } from "./exports";
import "./style.css";

type Sample = { name: string; count: number };
type Run = { id: string; name: string; time: number };
type Job = {
  state: string;
  done?: number;
  total?: number;
  filename?: string;
  error?: string;
  name?: string;
};
type Tool = "pan" | "point" | "polyline";
const percentage = (n: number | undefined) =>
  n === undefined ? "—" : Math.round(n * 100) + "%";
const asset = (id: string, path: string) =>
  "/api/runs/" + id + "/artifact/" + path;
const geometryIsInside = ([x, y]: XY) => Math.hypot(x - 500, y - 500) <= 480;
const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function api<T>(path: string, body?: FormData): Promise<T> {
  const response = await fetch(
    path,
    body ? { method: "POST", body } : undefined,
  );
  if (!response.ok) {
    const detail = await response
      .json()
      .catch(() => ({ detail: response.statusText }));
    throw new Error(
      typeof detail.detail === "string"
        ? detail.detail
        : JSON.stringify(detail.detail),
    );
  }
  return response.json();
}

function Shape({
  geometry,
  color,
  selected = false,
  interactive = false,
  onClick,
}: {
  geometry: Geometry;
  color: string;
  selected?: boolean;
  interactive?: boolean;
  onClick?: () => void;
}) {
  const props = {
    stroke: color,
    strokeWidth: selected ? 3.5 : 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <g
      onClick={
        interactive
          ? (e) => {
              e.stopPropagation();
              onClick?.();
            }
          : undefined
      }
      className={interactive ? "feature" : ""}
    >
      {geometry.type === "point" ? (
        <>
          <circle
            cx={geometry.points[0][0]}
            cy={geometry.points[0][1]}
            r={Math.max(2.2, geometry.radius ?? 2)}
            fill={color}
          />
          {selected && (
            <circle
              cx={geometry.points[0][0]}
              cy={geometry.points[0][1]}
              r={Math.max(7, (geometry.radius ?? 2) + 4)}
              stroke="#fff"
              fill="none"
              strokeWidth="1.5"
            />
          )}
          {interactive && (
            <circle
              cx={geometry.points[0][0]}
              cy={geometry.points[0][1]}
              r={Math.max(7, geometry.radius ?? 2)}
              fill="transparent"
            />
          )}
        </>
      ) : (
        <>
          {selected && (
            <polyline
              points={geometry.points.map((p) => p.join(",")).join(" ")}
              stroke="#fff"
              strokeWidth="6"
              fill="none"
              strokeLinecap="round"
            />
          )}
          <polyline
            points={geometry.points.map((p) => p.join(",")).join(" ")}
            fill="none"
            {...props}
          />
          {interactive && (
            <polyline
              points={geometry.points.map((p) => p.join(",")).join(" ")}
              stroke="transparent"
              strokeWidth="10"
              fill="none"
            />
          )}
        </>
      )}
    </g>
  );
}

function originalTransform(frame: Frame) {
  if (!frame.matrix || !frame.width || !frame.height) return undefined;
  const [[a, b, c], [d, e, f]] = frame.matrix;
  const det = a * e - b * d;
  const scale = 1000 / Math.max(frame.width, frame.height);
  const ox = (1000 - frame.width * scale) / 2,
    oy = (1000 - frame.height * scale) / 2;
  return `matrix(${(e / det) * 1.6 * scale} ${(-d / det) * 1.6 * scale} ${(-b / det) * 1.6 * scale} ${(a / det) * 1.6 * scale} ${((b * f - e * c) / det) * scale + ox} ${((d * c - a * f) / det) * scale + oy})`;
}

function App() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [jobId, setJobId] = useState("");
  const [title, setTitle] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [settings, setSettings] = useState<Settings>(defaults);
  const [objects, setObjects] = useState<Defect[]>([]);
  const [frameId, setFrameId] = useState("");
  const [stage, setStage] = useState("combined");
  const [selection, setSelection] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [visible, setVisible] = useState<Set<Category>>(new Set(categories));
  const [lineVisible, setLineVisible] = useState(true);
  const [pointVisible, setPointVisible] = useState(true);
  const [overlay, setOverlay] = useState(true);
  const [opacity, setOpacity] = useState(100);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<XY>([500, 500]);
  const [tool, setTool] = useState<Tool>("pan");
  const [manualCategory, setManualCategory] = useState<Category>("Scratch");
  const [draft, setDraft] = useState<XY[]>([]);
  const [onlyFrame, setOnlyFrame] = useState(false);
  const [query, setQuery] = useState("");
  const [exportFormat, setExportFormat] = useState<"svg" | "png" | "json">(
    "svg",
  );
  const [saved, setSaved] = useState(false);
  const canvas = useRef<SVGSVGElement>(null);
  const dragging = useRef<{ point: XY; center: XY; moved: boolean } | null>(
    null,
  );
  const fileInput = useRef<HTMLInputElement>(null);
  const frame = result?.frames.find((f) => f.id === frameId);
  const selected = objects.find((o) => o.id === selection);
  const count = useMemo(
    () =>
      Object.fromEntries(
        categories.map((c) => [
          c,
          objects.filter((o) => o.category === c).length,
        ]),
      ),
    [objects],
  );
  const filtered = useMemo(
    () =>
      objects.filter(
        (o) =>
          visible.has(o.category) &&
          (o.geometry.type === "point" ? pointVisible : lineVisible) &&
          (!onlyFrame || o.evidence.some((e) => e.frame === frameId)),
      ),
    [objects, visible, pointVisible, lineVisible, onlyFrame, frameId],
  );
  const list = filtered.filter(
    (o) =>
      !query ||
      [o.id, o.category, labels[o.category]].some((v) =>
        v.toLowerCase().includes(query.toLowerCase()),
      ),
  );
  const refresh = () =>
    api<Run[]>("/api/runs")
      .then(setRuns)
      .catch(() => {});
  useEffect(() => {
    api<Sample[]>("/api/samples")
      .then(setSamples)
      .catch((e) => setError(e.message));
    refresh();
  }, []);
  useEffect(() => {
    if (!result || !jobId) return;
    const timeout = setTimeout(() => {
      try {
        localStorage.setItem(
          "lensmap-edits:" + jobId,
          JSON.stringify({ objects, colors: settings.colors }),
        );
        setSaved(true);
      } catch {
        setSaved(false);
      }
    }, 300);
    return () => clearTimeout(timeout);
  }, [objects, jobId, result, settings.colors]);

  function load(id: string, r: Result, name: string) {
    setJobId(id);
    setTitle(name);
    setResult(r);
    setSaved(false);
    let edits: { objects: Defect[]; colors: Settings["colors"] } | undefined;
    try {
      const raw = localStorage.getItem("lensmap-edits:" + id);
      if (raw) edits = JSON.parse(raw);
    } catch {}
    setSettings({ ...r.settings, colors: edits?.colors ?? r.settings.colors });
    setObjects(edits?.objects ?? r.objects);
    setFrameId(r.frames.find((f) => f.matrix)?.id ?? r.frames[0]?.id ?? "");
    setStage("combined");
    setSelection("");
    setZoom(1);
    setPan([500, 500]);
    setDraft([]);
    setTool("pan");
    setOnlyFrame(false);
  }
  async function process(path: string, form: FormData) {
    setBusy(true);
    setError("");
    setJob({ state: "queued" });
    form.append(
      "settings",
      JSON.stringify(
        path.includes("/reanalyze") ? settings : { ...settings, overrides: {} },
      ),
    );
    try {
      const { id } = await api<{ id: string }>(path, form);
      for (;;) {
        const state = await api<Job>("/api/runs/" + id);
        setJob(state);
        if (state.state === "failed")
          throw new Error(state.error ?? "Ошибка анализа");
        if (state.state === "complete") {
          load(
            id,
            await api<Result>("/api/runs/" + id + "/result"),
            state.name ?? "Серия",
          );
          refresh();
          break;
        }
        await delay(650);
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      setJob(null);
    }
  }
  async function openRun(run: Run) {
    setError("");
    try {
      load(
        run.id,
        await api<Result>("/api/runs/" + run.id + "/result"),
        run.name,
      );
    } catch (e) {
      setError((e as Error).message);
    }
  }
  function update<K extends keyof Settings>(key: K, value: Settings[K]) {
    setSettings((s) => ({ ...s, [key]: value }));
  }
  function upload(files: FileList | null) {
    if (!files?.length) return;
    const form = new FormData();
    Array.from(files).forEach((f) => form.append("files", f));
    process("/api/upload", form);
    if (fileInput.current) fileInput.current.value = "";
  }
  function chooseFrame(f: Frame, nextStage = "aligned") {
    setFrameId(f.id);
    setStage(f.images[nextStage] ? nextStage : "original");
    setZoom(1);
    setPan([500, 500]);
    setDraft([]);
    setTool("pan");
  }
  const imagePath =
    stage === "map"
      ? undefined
      : stage === "reference"
        ? result?.images.reference
        : stage === "combined"
          ? result?.images.combined
          : stage === "coverage"
            ? result?.images.coverage
            : stage === "usable_coverage"
              ? result?.images.usable
              : frame?.images[stage];
  const original = stage === "original" || stage === "boundary";
  const canOverlay =
    stage === "map" ||
    stage === "combined" ||
    stage === "aligned" ||
    (original && !!frame?.matrix);
  const canDraw =
    stage === "map" || stage === "combined" || stage === "aligned";
  const actualZoom = 1000 / zoom;
  const viewBox = `${pan[0] - actualZoom / 2} ${pan[1] - actualZoom / 2} ${actualZoom} ${actualZoom}`;
  function locate(e: React.PointerEvent | React.MouseEvent): XY {
    const matrix = canvas.current?.getScreenCTM();
    if (!matrix) return [0, 0];
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(
      matrix.inverse(),
    );
    return [p.x, p.y];
  }
  function addManual(points: XY[], kind: Geometry["type"]) {
    if (!frame?.matrix || !points.length) {
      setError("Выберите совмещённый кадр, подтверждающий особенность.");
      return;
    }
    const geometry: Geometry = {
      type: kind,
      points: points.map(([x, y]) => [
        Math.round(x * 10) / 10,
        Math.round(y * 10) / 10,
      ]),
      ...(kind === "point" ? { radius: 2.5 } : {}),
    };
    const item: Defect = {
      id: "M-" + crypto.randomUUID(),
      category: manualCategory,
      geometry,
      confidence: null,
      score: null,
      source: "manual",
      evidence: [{ frame: frame.id, geometry, score: null }],
    };
    setObjects((prev) => [...prev, item]);
    setSelection(item.id);
    setVisible((prev) => new Set([...prev, manualCategory]));
    if (kind === "point") setPointVisible(true);
    else setLineVisible(true);
    setDraft([]);
    setTool("pan");
  }
  function handleClick(e: React.MouseEvent<SVGSVGElement>) {
    if (dragging.current?.moved) return;
    if (tool === "pan") {
      setSelection("");
      return;
    }
    if (!canDraw) return;
    const p = locate(e);
    if (!geometryIsInside(p)) return;
    if (tool === "point") addManual([p], "point");
    else setDraft((d) => [...d, p]);
  }
  function handleDown(e: React.PointerEvent<SVGSVGElement>) {
    if (tool !== "pan" || (e.target as Element).closest(".feature")) return;
    dragging.current = {
      point: [e.clientX, e.clientY],
      center: pan,
      moved: false,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  }
  function handleMove(e: React.PointerEvent<SVGSVGElement>) {
    if (!dragging.current) return;
    const d = dragging.current;
    const dx = e.clientX - d.point[0],
      dy = e.clientY - d.point[1];
    if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
    const matrix = canvas.current?.getScreenCTM();
    if (matrix && d.moved)
      setPan([d.center[0] - dx / matrix.a, d.center[1] - dy / matrix.d]);
  }
  function handleUp() {
    setTimeout(() => {
      dragging.current = null;
    }, 0);
  }
  function setOverride(
    key: "cx" | "cy" | "radius" | "rotation" | "excluded",
    value: number | boolean,
  ) {
    if (!frame) return;
    update("overrides", {
      ...settings.overrides,
      [frame.name]: { ...settings.overrides[frame.name], [key]: value },
    });
  }
  const dirty =
    result &&
    JSON.stringify({ ...settings, colors: result.settings.colors }) !==
      JSON.stringify(result.settings);
  const qualityLabels: Record<string, string> = {
    estimated: "Оценка",
    review: "Проверить",
    manual: "Вручную",
    excluded: "Исключён",
  };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="lens-icon">
            <i />
          </span>
          <div>
            <strong>LensMap</strong>
            <small>OPTICAL SURFACE INSPECTION</small>
          </div>
        </div>
        <div className="project-name">
          <span className="muted">Серия</span>
          <b>{title || "Новая инспекция"}</b>
          {result && <span className="tag">{result.frames.length} кадров</span>}
        </div>
        <div className="header-actions">
          {result && (
            <div className="header-export">
              <select
                aria-label="Формат экспорта"
                value={exportFormat}
                onChange={(e) =>
                  setExportFormat(e.target.value as "svg" | "png" | "json")
                }
              >
                <option value="svg">SVG</option>
                <option value="png">PNG</option>
                <option value="json">JSON</option>
              </select>
              <button
                onClick={() =>
                  exportResult(
                    updatedResult(result, objects, settings.colors),
                    exportFormat,
                  )
                }
              >
                Экспорт ↓
              </button>
            </div>
          )}
          <span className="local">
            <i /> Локально
          </span>
          <button
            disabled={busy}
            className="primary"
            onClick={() => fileInput.current?.click()}
          >
            ＋ Загрузить фото
          </button>
          <input
            ref={fileInput}
            type="file"
            multiple
            accept=".heic,.heif,.hif,.jpg,.jpeg,.png"
            hidden
            onChange={(e) => upload(e.target.files)}
          />
        </div>
      </header>
      {error && (
        <div className="error" role="alert">
          {error}
          <button onClick={() => setError("")}>×</button>
        </div>
      )}
      {busy && (
        <div className="progress">
          <span>
            {job?.state === "queued"
              ? "Подготовка серии…"
              : `Анализ ${job?.filename ?? ""} · ${(job?.done ?? 0) + 1}/${job?.total ?? "—"}`}
          </span>
          <progress max={job?.total ?? 1} value={job?.done ?? 0} />
        </div>
      )}
      <main className="workspace">
        <aside className="left pane">
          <div className="pane-head">
            <span>ИСТОЧНИКИ</span>
            <span>{result?.frames.length ?? 0}</span>
          </div>
          <details open={!result}>
            <summary>Эталонные серии</summary>
            <div className="sample-list">
              {samples.map((s) => (
                <button
                  disabled={busy}
                  key={s.name}
                  onClick={() => {
                    const f = new FormData();
                    f.append("name", s.name);
                    process("/api/sample", f);
                  }}
                >
                  <span>{s.name}</span>
                  <small>{s.count} фото →</small>
                </button>
              ))}
            </div>
          </details>
          {runs.length > 0 && (
            <details>
              <summary>История анализа</summary>
              <div className="sample-list">
                {runs.map((r) => (
                  <button key={r.id} disabled={busy} onClick={() => openRun(r)}>
                    <span>{r.name}</span>
                    <small>
                      {new Date(r.time * 1000).toLocaleTimeString("ru-RU", {
                        hour: "2-digit",
                        minute: "2-digit",
                      })}{" "}
                      →
                    </small>
                  </button>
                ))}
              </div>
            </details>
          )}
          <div className="pane-head frames-title">
            <span>КАДРЫ</span>
            <span>
              {result?.frames.filter((f) => f.matrix).length ?? 0} совмещено
            </span>
          </div>
          <div className="frames">
            {result?.frames.map((f, i) => (
              <button
                className={"frame " + (f.id === frameId ? "active" : "")}
                key={f.id}
                onClick={() => chooseFrame(f)}
              >
                {f.images.original ? (
                  <img src={asset(jobId, f.images.original)} alt="" />
                ) : (
                  <div className="missing-thumbnail">!</div>
                )}
                <div>
                  <b>
                    {String(i + 1).padStart(2, "0")} · {f.name}
                  </b>
                  <small
                    className={
                      f.quality === "review"
                        ? "warn"
                        : f.quality === "excluded"
                          ? "danger"
                          : ""
                    }
                  >
                    {qualityLabels[f.quality]} · {percentage(f.usable_fraction)}
                  </small>
                </div>
              </button>
            )) ?? (
              <p className="empty-copy">
                Загрузите фотографии или выберите серию из проекта.
              </p>
            )}
          </div>
          {frame && (
            <details className="geometry-panel">
              <summary>Геометрия кадра</summary>
              <p className="muted small">
                Проверьте контур и маркеры перед совмещением. Значения в
                пикселях оригинала.
              </p>
              <button onClick={() => chooseFrame(frame, "boundary")}>
                Показать границу
              </button>
              <div className="input-grid">
                {(["cx", "cy", "radius", "rotation"] as const).map((k) => (
                  <label key={k}>
                    {
                      {
                        cx: "Центр X",
                        cy: "Центр Y",
                        radius: "Радиус",
                        rotation: "Поворот, °",
                      }[k]
                    }
                    <input
                      type="number"
                      value={
                        settings.overrides[frame.name]?.[k] ??
                        (frame[k] == null
                          ? ""
                          : Math.round(frame[k]! * 10) / 10)
                      }
                      onChange={(e) => setOverride(k, Number(e.target.value))}
                    />
                  </label>
                ))}
              </div>
              <label className="check">
                <input
                  type="checkbox"
                  checked={settings.overrides[frame.name]?.excluded ?? false}
                  onChange={(e) => setOverride("excluded", e.target.checked)}
                />{" "}
                Исключить кадр
              </label>
              <button
                className="subtle"
                onClick={() => {
                  const next = { ...settings.overrides };
                  delete next[frame.name];
                  update("overrides", next);
                }}
              >
                Сбросить коррекцию
              </button>
              <p className="small muted">
                {frame.boundary_source} · расхождение меток{" "}
                {frame.marker_disagreement == null
                  ? "—"
                  : Math.round(frame.marker_disagreement) + "°"}
              </p>
              {frame.error && <p className="danger">{frame.error}</p>}
            </details>
          )}
        </aside>
        <section className="center">
          <div className="viewbar">
            <div className="tabs">
              {["combined", "aligned", "original", "map"].map((s) => (
                <button
                  key={s}
                  className={stage === s ? "active" : ""}
                  disabled={
                    !result ||
                    ((s === "aligned" || s === "original") && !frame?.images[s])
                  }
                  onClick={() => {
                    setStage(s);
                    setDraft([]);
                    setTool("pan");
                  }}
                >
                  {stages[s]}
                </button>
              ))}
            </div>
            <select
              aria-label="Промежуточные результаты"
              value={
                ["combined", "aligned", "original", "map"].includes(stage)
                  ? ""
                  : stage
              }
              onChange={(e) => {
                setStage(e.target.value || "combined");
                setTool("pan");
                setDraft([]);
              }}
              disabled={!result}
            >
              <option value="">Диагностика</option>
              {[
                "boundary",
                "edges",
                "normalized",
                "glare",
                "usable",
                "lines",
                "points",
                "broad",
                "line_candidates",
                "candidates",
                "coverage",
                "usable_coverage",
                "reference",
              ]
                .filter(
                  (k) =>
                    frame?.images[k] ||
                    k.includes("coverage") ||
                    (k === "reference" && result?.images.reference),
                )
                .map((k) => (
                  <option key={k} value={k}>
                    {stages[k]}
                  </option>
                ))}
            </select>
          </div>
          <div className="toolbar">
            <div className="tool-group">
              <button
                title="Перемещение / выбор"
                className={tool === "pan" ? "active" : ""}
                onClick={() => {
                  setTool("pan");
                  setDraft([]);
                }}
              >
                ↖ Выбор
              </button>
              <button
                disabled={!result || !canDraw || !frame?.matrix}
                className={tool === "polyline" ? "active" : ""}
                onClick={() => {
                  setStage("aligned");
                  setTool("polyline");
                  setManualCategory("Scratch");
                  setDraft([]);
                }}
              >
                ╱ Линия
              </button>
              <button
                disabled={!result || !canDraw || !frame?.matrix}
                className={tool === "point" ? "active" : ""}
                onClick={() => {
                  setStage("aligned");
                  setTool("point");
                  setManualCategory("Point");
                  setDraft([]);
                }}
              >
                • Точка
              </button>
            </div>
            <div className="tool-group">
              <button onClick={() => setZoom((z) => Math.max(1, z / 1.25))}>
                −
              </button>
              <button
                onClick={() => {
                  setZoom(1);
                  setPan([500, 500]);
                }}
              >
                {Math.round(zoom * 100)}%
              </button>
              <button onClick={() => setZoom((z) => Math.min(16, z * 1.25))}>
                ＋
              </button>
            </div>
            <label className="check">
              <input
                type="checkbox"
                checked={overlay}
                onChange={(e) => setOverlay(e.target.checked)}
              />{" "}
              Карта
            </label>
          </div>
          <div
            className={"canvas-area " + (tool !== "pan" ? "drawing" : "")}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              if (!busy) upload(e.dataTransfer.files);
            }}
          >
            {!result ? (
              <div className="landing">
                <span className="empty-lens">
                  <i />
                </span>
                <h1>Исследуйте поверхность</h1>
                <p>
                  Добавьте фотографии одного объектива
                  <br />
                  или выберите готовую серию слева.
                </p>
                <button
                  className="primary"
                  onClick={() => fileInput.current?.click()}
                  disabled={busy}
                >
                  Загрузить серию
                </button>
                <small>HEIF / HIF · JPEG · PNG</small>
              </div>
            ) : (
              <svg
                ref={canvas}
                className="lens-view"
                viewBox={viewBox}
                onClick={handleClick}
                onPointerDown={handleDown}
                onPointerMove={handleMove}
                onPointerUp={handleUp}
                onPointerCancel={() => {
                  dragging.current = null;
                }}
                onWheel={(e) =>
                  setZoom((z) =>
                    Math.max(1, Math.min(16, z * (e.deltaY < 0 ? 1.12 : 0.89))),
                  )
                }
              >
                <rect x="0" y="0" width="1000" height="1000" fill="#080b0e" />
                {imagePath && (
                  <image
                    href={asset(jobId, imagePath)}
                    width="1000"
                    height="1000"
                    preserveAspectRatio="xMidYMid meet"
                  />
                )}
                {!original && canOverlay && (
                  <circle
                    cx="500"
                    cy="500"
                    r="480"
                    stroke="#647184"
                    opacity=".55"
                    strokeWidth="1.4"
                    fill="none"
                  />
                )}
                {canOverlay && overlay && (
                  <g
                    opacity={opacity / 100}
                    transform={
                      original && frame ? originalTransform(frame) : undefined
                    }
                  >
                    {filtered.map((o) => (
                      <Shape
                        key={o.id}
                        geometry={
                          (["aligned", "original", "boundary"].includes(
                            stage,
                          ) && frameId
                            ? o.evidence.find((e) => e.frame === frameId)
                                ?.geometry
                            : undefined) ?? o.geometry
                        }
                        color={settings.colors[o.category]}
                        selected={selection === o.id}
                        interactive={tool === "pan"}
                        onClick={() => setSelection(o.id)}
                      />
                    ))}
                  </g>
                )}
                {draft.length > 0 && (
                  <g>
                    <polyline
                      points={draft.map((p) => p.join(",")).join(" ")}
                      stroke={settings.colors[manualCategory]}
                      strokeWidth="2"
                      fill="none"
                    />
                    {draft.map(([x, y], i) => (
                      <circle
                        key={i}
                        cx={x}
                        cy={y}
                        r="3.5"
                        fill={settings.colors[manualCategory]}
                      />
                    ))}
                  </g>
                )}
              </svg>
            )}
            {result && (
              <div className="canvas-caption">
                <span>
                  {stages[stage] ?? stage}
                  {frame &&
                  ![
                    "combined",
                    "map",
                    "coverage",
                    "usable_coverage",
                    "reference",
                  ].includes(stage)
                    ? " · " + frame.name
                    : ""}
                </span>
                <span>1000 × 1000 · R480</span>
              </div>
            )}
            {tool !== "pan" && (
              <div className="draw-panel">
                <select
                  value={manualCategory}
                  onChange={(e) =>
                    setManualCategory(e.target.value as Category)
                  }
                >
                  {categories.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
                <span>
                  {tool === "point"
                    ? "Клик по точке"
                    : "Кликните по линии последовательно"}
                </span>
                {tool === "polyline" && (
                  <button
                    className="primary"
                    disabled={draft.length < 2}
                    onClick={() => addManual(draft, "polyline")}
                  >
                    Готово
                  </button>
                )}
                <button
                  onClick={() => {
                    setTool("pan");
                    setDraft([]);
                  }}
                >
                  Отмена
                </button>
              </div>
            )}
          </div>
          <div className="statusbar">
            <span>
              {result
                ? filtered.length + " видимых объектов"
                : "Карта дефектов"}
            </span>
            <span
              className={
                result && result.usable_area_fraction < 0.65 ? "warn" : ""
              }
            >
              {result
                ? "Доступная область: " +
                  percentage(result.usable_area_fraction)
                : "Обработка на устройстве"}
            </span>
            <span>{result && saved ? "Изменения сохранены локально" : ""}</span>
          </div>
        </section>
        <aside className="right pane">
          <div className="pane-head">
            <span>КАНДИДАТЫ / ОБЪЕКТЫ</span>
            <strong className="total">{objects.length}</strong>
          </div>
          <div className="category-list">
            {categories.map((c) => (
              <div className="category-row" key={c}>
                <input
                  aria-label={"Цвет " + labels[c]}
                  type="color"
                  value={settings.colors[c]}
                  onChange={(e) =>
                    update("colors", {
                      ...settings.colors,
                      [c]: e.target.value,
                    })
                  }
                />
                <label>
                  <input
                    type="checkbox"
                    checked={visible.has(c)}
                    onChange={() =>
                      setVisible((prev) => {
                        const next = new Set(prev);
                        next.has(c) ? next.delete(c) : next.add(c);
                        return next;
                      })
                    }
                  />
                  <span>
                    {labels[c]}
                    <small>{c}</small>
                  </span>
                </label>
                <b>{count[c] ?? 0}</b>
              </div>
            ))}
          </div>
          <div className="filter-row">
            <label className="check">
              <input
                type="checkbox"
                checked={lineVisible}
                onChange={(e) => setLineVisible(e.target.checked)}
              />{" "}
              Линии
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={pointVisible}
                onChange={(e) => setPointVisible(e.target.checked)}
              />{" "}
              Точки
            </label>
          </div>
          <label className="check filter-row">
            <input
              type="checkbox"
              checked={onlyFrame}
              onChange={(e) => setOnlyFrame(e.target.checked)}
            />{" "}
            Только объекты текущего кадра
          </label>
          <label className="slider">
            <span>
              Прозрачность наложения <b>{opacity}%</b>
            </span>
            <input
              type="range"
              min="10"
              max="100"
              value={opacity}
              onChange={(e) => setOpacity(+e.target.value)}
            />
          </label>
          {result && (
            <div className="quality-note">
              Автоматические кандидаты требуют проверки.{" "}
              {result.usable_area_fraction < 0.65
                ? "Значительная часть поверхности недоступна для анализа."
                : "Оцените правильность границ и меток."}
            </div>
          )}
          <div className="pane-head section-head">
            <span>ПАРАМЕТРЫ АНАЛИЗА</span>
            {dirty && <span className="warn">Изменены</span>}
          </div>
          <label className="slider">
            <span>
              Порог линий <b>{settings.line_threshold.toFixed(1)}</b>
            </span>
            <input
              type="range"
              min="1"
              max="18"
              step=".5"
              value={settings.line_threshold}
              onChange={(e) => update("line_threshold", +e.target.value)}
            />
            <small>Ниже — выше чувствительность</small>
          </label>
          <label className="slider">
            <span>
              Порог точек <b>{settings.point_threshold.toFixed(1)}</b>
            </span>
            <input
              type="range"
              min="1"
              max="18"
              step=".5"
              value={settings.point_threshold}
              onChange={(e) => update("point_threshold", +e.target.value)}
            />
          </label>
          <details>
            <summary>Метки, границы и блики</summary>
            <div className="marker-settings">
              {(["orange", "blue"] as const).map((k) => (
                <div className="marker-row" key={k}>
                  <input
                    type="color"
                    aria-label={k + " marker"}
                    value={settings[`${k}_color`]}
                    onChange={(e) => update(`${k}_color`, e.target.value)}
                  />
                  <span>{k === "orange" ? "Метка 1" : "Метка 2"}</span>
                  <input
                    type="number"
                    aria-label={k + " angle"}
                    value={settings[`${k}_angle`]}
                    onChange={(e) => update(`${k}_angle`, +e.target.value)}
                  />
                  °
                </div>
              ))}
            </div>
            {(
              [
                ["marker_hue_tolerance", "Допуск оттенка", 5, 70, 1],
                ["radius_ratio", "Радиус стекла / меток", 0.35, 0.98, 0.01],
                ["glare_threshold", "Порог бликов", 100, 255, 1],
                ["min_signal", "Минимальное освещение", 0, 40, 1],
              ] as const
            ).map(([key, label, min, max, step]) => (
              <label className="slider" key={key}>
                <span>
                  {label}
                  <b>{settings[key]}</b>
                </span>
                <input
                  type="range"
                  min={min}
                  max={max}
                  step={step}
                  value={settings[key]}
                  onChange={(e) => update(key, +e.target.value)}
                />
              </label>
            ))}
          </details>
          <button
            className="analyze primary"
            disabled={!jobId || busy}
            onClick={() =>
              process("/api/runs/" + jobId + "/reanalyze", new FormData())
            }
          >
            ↻ Пересчитать анализ
          </button>
          <div className="pane-head section-head">
            <span>ПРОВЕРКА ОБЪЕКТОВ</span>
            <span>{list.length}</span>
          </div>
          {selected ? (
            <div className="inspector">
              <div className="selected-head">
                <strong>{selected.id}</strong>
                <button onClick={() => setSelection("")}>×</button>
              </div>
              <div className="detail-value">
                <span>Уверенность</span>
                <b>
                  {selected.confidence == null
                    ? "Ручной"
                    : percentage(selected.confidence)}
                </b>
              </div>
              <label className="edit-label">
                Категория
                <select
                  value={selected.category}
                  onChange={(e) =>
                    setObjects((prev) =>
                      prev.map((o) =>
                        o.id === selected.id
                          ? { ...o, category: e.target.value as Category }
                          : o,
                      ),
                    )
                  }
                >
                  {categories.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
              </label>
              <p className="muted small">Подтверждающие кадры</p>
              {selected.evidence.map((e) => (
                <button
                  className="evidence"
                  key={e.frame}
                  onClick={() => {
                    const f = result?.frames.find((f) => f.id === e.frame);
                    if (f) chooseFrame(f);
                  }}
                >
                  {result?.frames.find((f) => f.id === e.frame)?.name ??
                    e.frame}{" "}
                  <span>→</span>
                </button>
              ))}
              <button
                className="danger delete"
                onClick={() => {
                  setObjects((prev) =>
                    prev.filter((o) => o.id !== selected.id),
                  );
                  setSelection("");
                }}
              >
                Удалить объект
              </button>
            </div>
          ) : (
            <p className="empty-copy">
              Выберите особенность на карте или в списке.
            </p>
          )}
          <input
            className="search"
            placeholder="Найти объект"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="object-list">
            {list.map((o) => (
              <button
                key={o.id}
                className={selection === o.id ? "active" : ""}
                onClick={() => setSelection(o.id)}
              >
                <i style={{ background: settings.colors[o.category] }} />
                <span>{o.id}</span>
                <small>
                  {o.confidence == null ? "Руч." : percentage(o.confidence)}
                </small>
              </button>
            ))}
          </div>
          <div className="export">
            <div className="pane-head">
              <span>ЭКСПОРТ КАРТЫ</span>
            </div>
            <div className="export-buttons">
              {(["svg", "png", "json"] as const).map((f) => (
                <button
                  disabled={!result}
                  key={f}
                  onClick={() =>
                    result &&
                    exportResult(
                      updatedResult(result, objects, settings.colors),
                      f,
                    )
                  }
                >
                  {f.toUpperCase()} ↓
                </button>
              ))}
            </div>
            <small>PNG 2000 × 2000 · прозрачный фон</small>
          </div>
        </aside>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
