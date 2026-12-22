import { Timeline, Sources, atIndex } from "./VideoReview";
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
import {
  originalTransform,
  projectOnto,
  groupLines,
  filterLines,
  markColor,
  splitLines,
  removeMarks,
  hitMarks,
  motionLabels,
} from "./annotations";
import type { Motion } from "./types";
import { exportResult, exportPhoto, updatedResult } from "./exports";
import { usePreview } from "./usePreview";
import { PhotoLayer } from "./PhotoLayer";
import "./style.css";

type Sample = { name: string; count: number };
type Job = {
  state: string;
  done?: number;
  total?: number;
  filename?: string;
  error?: string;
  name?: string;
};
type PickTool = "center" | "radius" | "marker1" | "marker2" | "sample";
type Tool = PickTool | "erase" | "pan" | "point" | "polyline";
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

const Shape = React.memo(function Shape({
  id,
  geometry,
  magnified,
  color,
  selected = false,
  interactive = false,
  onClick,
}: {
  geometry: Geometry;
  magnified: boolean;
  color: string;
  selected?: boolean;
  interactive?: boolean;
  id: string;
  onClick: (id: string) => void;
}) {
  const props = {
    stroke: color,
    strokeWidth: selected ? 3.5 : 1.8,
    vectorEffect: "non-scaling-stroke",
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };
  return (
    <g
      onClick={
        interactive
          ? (e) => {
              e.stopPropagation();
              onClick(id);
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
            fill={magnified ? "none" : color}
            stroke={magnified ? color : "none"}
            strokeWidth="1.5"
            vectorEffect="non-scaling-stroke"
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
              vectorEffect="non-scaling-stroke"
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
});

function sourceLabel(frame: Frame) {
  const names: Record<string, string> = {
    "circle estimate": "Окружность",
    "ellipse estimate": "Эллипс",
    "marker ratio estimate": "По радиусу меток",
    manual: "Граница вручную",
  };
  return names[frame.boundary_source ?? ""] ?? "Нет границы";
}
function App() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [jobId, setJobId] = useState("");
  const [title, setTitle] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [settings, setSettings] = useState<Settings>(defaults);
  const [objects, setObjects] = useState<Defect[]>([]);
  const [frameId, setFrameId] = useState("");
  const [stage, setStage] = useState("summary");
  const [referenceId, setReferenceId] = useState("");
  const [motion, setMotion] = useState<Motion | "all" | "movingOrUnknown">(
    "all",
  );
  const [showLocal, setShowLocal] = useState(true);
  const [showTransferred, setShowTransferred] = useState(true);
  const [shift, setShift] = useState(false);
  const history = useRef<Defect[][]>([]);
  const stroke = useRef<{ last: XY; changed: boolean } | null>(null);
  const pencil = useRef<{ start: XY; points: XY[] } | null>(null);
  const skipClick = useRef(false);
  const [selection, setSelection] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [visible, setVisible] = useState<Set<Category>>(new Set(categories));
  const [overlay, setOverlay] = useState(true);
  const [opacity, setOpacity] = useState(100);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<XY>([500, 500]);
  const [tool, setTool] = useState<Tool>("pan");
  const [manualCategory, setManualCategory] = useState<Category>("Line");
  const [draft, setDraft] = useState<XY[]>([]);
  const [guides, setGuides] = useState(true);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [query, setQuery] = useState("");
  const [exportFormat, setExportFormat] = useState<
    "svg" | "png" | "json" | "photo"
  >("svg");

  const canvas = useRef<SVGSVGElement>(null);
  const dragging = useRef<{ point: XY; center: XY; moved: boolean } | null>(
    null,
  );
  const fileInput = useRef<HTMLInputElement>(null);
  const video = result?.video;
  const span = useMemo(() => {
    if (!video) return 0;
    let low = Infinity,
      high = -Infinity;
    for (const frame of video.trajectory) {
      const a = frame.rotation ?? 0;
      low = Math.min(low, a);
      high = Math.max(high, a);
    }
    return high - low;
  }, [video]);
  const intensity = (value: number) =>
    video
      ? "+" + (value * 2).toLocaleString("ru-RU", { maximumFractionDigits: 2 })
      : value.toLocaleString("ru-RU") + " б.";
  function withoutSample() {
    const next = { ...settings.overrides };
    const name = settings.video_marker;
    if (name && next[name]) {
      const key = { ...next[name] };
      delete key.marker2;
      if (Object.keys(key).length) next[name] = key;
      else delete next[name];
    }
    return next;
  }
  const [showOptics, setShowOptics] = useState(false);
  const [showSpots, setShowSpots] = useState(false);
  const [onlyMoving, setOnlyMoving] = useState(true);
  const [eraseType, setEraseType] = useState<Category | "all">("all");
  const frame =
    result?.frames.find((f) => f.id === frameId) ??
    (result && video ? atIndex(result, Number(frameId.slice(6))) : undefined);
  function seek(index: number) {
    if (!result || !video) return;
    const next = atIndex(result, index);
    if (next) {
      setGuides(true);
      setSelection("");
      chooseFrame(next, "original");
    }
  }
  function lookAt(f: Frame, x: number, y: number) {
    chooseFrame(f, "aligned");
    setPan([x, y]);
    setZoom(5);
  }
  const reference = result?.frames.find(
    (f) => f.id === referenceId && f.matrix,
  );
  const perFrame = ![
    "summary",
    "map",
    "combined",
    "coverage",
    "usable_coverage",
    "reference",
  ].includes(stage);
  const coverage = perFrame
    ? frame?.usable_fraction
    : result?.usable_area_fraction;
  const motionMap = useMemo(
    () =>
      video && onlyMoving
        ? objects.filter((o) => o.motion === "glass" || o.source === "manual")
        : objects,
    [objects, video, onlyMoving],
  );
  const spotCount = motionMap.filter(
    (o) => o.line_pattern && !o.keep_line,
  ).length;
  const opticalCount = motionMap.filter(
    (o) => o.optical_artifact && !o.keep_line,
  ).length;
  const videoMap = useMemo(
    () => filterLines(motionMap, showSpots, showOptics),
    [showSpots, showOptics, motionMap],
  );
  const displayed = perFrame ? objects : videoMap;
  const frameCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const obj of displayed)
      for (const e of obj.evidence)
        counts[e.frame] = (counts[e.frame] ?? 0) + 1;
    return counts;
  }, [displayed]);
  const needReview =
    result?.frames.filter((f) => f.matrix && f.quality === "review").length ??
    0;
  function filterMotion(value: typeof motion) {
    setMotion(motion === value ? "all" : value);
    setVisible((v) => new Set([...v, "Point" as const]));
    setOverlay(true);
  }
  const [before, setBefore] = useState(false);
  const applied = result?.settings;
  const thresholdChanged =
    !!applied &&
    (
      [
        "line_threshold",
        "line_low_ratio",
        "point_threshold",
        "filter_point_noise",
      ] as const
    ).some((k) => settings[k] !== applied[k]);
  const geometryChanged =
    !!applied &&
    JSON.stringify({
      ...settings,
      colors: applied.colors,
      line_threshold: applied.line_threshold,
      line_low_ratio: applied.line_low_ratio,
      point_threshold: applied.point_threshold,
      filter_point_noise: applied.filter_point_noise,
    }) !== JSON.stringify(applied);
  const dirty = thresholdChanged || geometryChanged;
  const previewEnabled =
    thresholdChanged &&
    !geometryChanged &&
    !!frame?.matrix &&
    ["original", "aligned"].includes(stage) &&
    !busy;
  const preview = usePreview(jobId, frameId, settings, previewEnabled);
  const previewObjects = before ? undefined : preview?.objects;
  const showingPreview = !!previewObjects;
  const appliedObjects = useMemo(
    () =>
      perFrame
        ? objects.flatMap((o) => {
            const evidence = o.evidence.find((e) => e.frame === frameId);
            return evidence ? [{ ...o, geometry: evidence.geometry }] : [];
          })
        : stage === "summary"
          ? projectOnto(videoMap, frameId)
          : videoMap,
    [perFrame, objects, frameId, stage, videoMap],
  );
  const raw = previewObjects ?? appliedObjects;
  const scoped = useMemo(
    () => (perFrame ? raw : groupLines(raw)),
    [perFrame, raw],
  );
  const selected = scoped.find((o) => o.id === selection);
  const observation = selected?.evidence.find((e) => e.frame === frameId);
  const pointArea = observation?.area_px;
  const support = observation?.native_support;
  const count = { Line: 0, Point: 0 };
  let lineObservations = 0;
  for (const o of scoped) {
    count[o.category]++;
    if (o.category === "Line") lineObservations += o.evidence.length;
  }
  const motionCounts = {
    glass: 0,
    sensor: 0,
    unknown: 0,
    ambiguous: 0,
    manual: 0,
  };
  for (const obj of scoped)
    if (obj.category === "Point") motionCounts[obj.motion ?? "unknown"]++;
  const visibleParts = useMemo(
    () =>
      raw.filter(
        (o) =>
          visible.has(o.category) &&
          (stage !== "summary" ||
            (o.evidence.some((e) => e.frame === referenceId)
              ? showLocal
              : showTransferred)) &&
          (showingPreview ||
            o.category !== "Point" ||
            (video && onlyMoving && !perFrame) ||
            motion === "all" ||
            (motion === "movingOrUnknown" && o.motion !== "sensor") ||
            (o.motion ?? "unknown") === motion),
      ),
    [
      raw,
      visible,
      stage,
      referenceId,
      showLocal,
      showTransferred,
      showingPreview,
      motion,
      video,
      perFrame,
      onlyMoving,
    ],
  );
  const filtered = useMemo(
    () => (perFrame ? visibleParts : groupLines(visibleParts)),
    [perFrame, visibleParts],
  );
  const list = filtered.filter(
    (o) =>
      !query ||
      [
        o.id,
        o.category,
        labels[o.category],
        ...(o.fragments ?? []).map((part) => part.id),
      ].some((v) => v.toLowerCase().includes(query.toLowerCase())),
  );
  useEffect(() => {
    api<Sample[]>("/api/samples")
      .then(setSamples)
      .catch((e) => setError(e.message));
  }, []);
  const edited = result && objects !== result.objects;
  function saveUndo() {
    history.current.push(objects);
    if (history.current.length > 40) history.current.shift();
  }
  function undo() {
    if (draft.length) {
      setDraft((d) => d.slice(0, -1));
      return;
    }
    const previous = history.current.pop();
    if (previous) {
      setObjects(previous);
      setSelection("");
    }
  }
  function erase(ids: Set<string>, local: boolean, record = true) {
    if (!ids.size) return;
    if (record) saveUndo();
    const targets = new Set(ids);
    if (!perFrame)
      for (const part of objects)
        if (part.line_group && ids.has(part.line_group)) targets.add(part.id);
    setObjects((prev) =>
      removeMarks(prev, targets, local ? frameId : undefined),
    );
    setSelection("");
  }
  function downloadResult(format: "svg" | "png" | "json" | "photo") {
    if (!result) return;
    const data = updatedResult(
      result,
      format === "json" ? objects : videoMap,
      settings.colors,
      reference?.id,
    );
    if (format === "photo") {
      if (reference)
        exportPhoto(data, asset(jobId, reference.images.original)).catch((e) =>
          setError(e.message),
        );
    } else exportResult(data, format);
  }
  function discard(id: string) {
    if (id) fetch("/api/runs/" + id, { method: "DELETE" }).catch(() => {});
  }
  function load(id: string, r: Result, name: string, keepFrame: boolean) {
    setJobId(id);
    setOnlyMoving(true);
    setShowSpots(false);
    setShowOptics(false);
    setEraseType("all");
    setTitle(name);
    setResult(r);
    setSettings(r.settings);
    setObjects(r.objects);
    history.current = [];
    setShowLocal(true);
    setShowTransferred(true);
    if (!r.frames.some((f) => f.matrix) && exportFormat === "photo")
      setExportFormat("svg");
    setMotion("all");
    const anchor =
      (keepFrame && r.frames.find((f) => f.id === referenceId && f.matrix)) ||
      r.frames.find((f) => f.matrix && f.quality !== "review") ||
      r.frames.find((f) => f.matrix);
    setReferenceId(anchor?.id ?? "");
    const current =
      r.frames.find(
        (f) => keepFrame && f.id === frameId && f.images.original,
      ) ??
      r.frames.find((f) => f.matrix) ??
      r.frames[0];
    setFrameId(current.id);
    setBefore(false);
    if (
      keepFrame &&
      (stage === "original" || (stage === "aligned" && current.matrix))
    ) {
      setSelection("");
      setDraft([]);
      setTool("pan");
      return;
    }
    setStage(anchor ? "summary" : "original");
    if (anchor) setFrameId(anchor.id);
    setVisible(new Set(categories));
    setQuery("");
    setOverlay(true);
    setGuides(true);
    setBrightness(100);
    setContrast(100);
    setSelection("");
    setZoom(1);
    setPan([500, 500]);
    setDraft([]);
    setTool("pan");
  }
  async function process(path: string, form: FormData) {
    if (
      edited &&
      !confirm("Ручные правки будут сброшены. Продолжить без экспорта?")
    )
      return;
    setBusy(true);
    setError("");
    setJob({ state: "queued" });
    form.append(
      "settings",
      JSON.stringify(
        path.includes("/reanalyze")
          ? settings
          : { ...settings, overrides: {}, video_marker: "" },
      ),
    );
    try {
      const { id } = await api<{ id: string }>(path, form);
      for (;;) {
        const state = await api<Job>("/api/runs/" + id);
        setJob(state);
        if (state.state === "failed") discard(id);
        if (state.state === "failed")
          throw new Error(state.error ?? "Ошибка анализа");
        if (state.state === "complete") {
          load(
            id,
            await api<Result>("/api/runs/" + id + "/result"),
            state.name ?? "Серия",
            path.includes("/reanalyze"),
          );
          discard(jobId);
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
  function update<K extends keyof Settings>(key: K, value: Settings[K]) {
    setSettings((s) => ({ ...s, [key]: value }));
  }
  function setThresholds(changes: Partial<Settings>) {
    setTool("pan");
    setDraft([]);
    setSettings((s) => ({ ...s, ...changes }));
    setBefore(false);
    setSelection("");
    setOverlay(true);
    if (
      result &&
      frame?.matrix &&
      stage !== "original" &&
      stage !== "aligned"
    ) {
      chooseFrame(frame, "aligned");
    }
    if (
      changes.point_threshold !== undefined ||
      changes.filter_point_noise !== undefined
    )
      setVisible((v) => new Set([...v, "Point" as const]));
    if (
      changes.line_threshold !== undefined ||
      changes.line_low_ratio !== undefined
    )
      setVisible((v) => new Set([...v, "Line" as const]));
  }
  function upload(files: FileList | null) {
    if (!files?.length) return;
    const form = new FormData();
    Array.from(files).forEach((f) => form.append("files", f));
    process("/api/upload", form);
    if (fileInput.current) fileInput.current.value = "";
  }
  function showReference(f: Frame) {
    if (!f.matrix) return;
    setReferenceId(f.id);
    setShowLocal(true);
    setShowTransferred(true);
    if (f.id === frameId) changeView("summary");
    else {
      setStage("summary");
      setFrameId(f.id);
      setZoom(1);
      setPan([500, 500]);
    }
    setBefore(false);
    setTool("pan");
    setDraft([]);
    setOverlay(true);
  }
  function chooseFrame(f: Frame, nextStage = perFrame ? stage : "original") {
    setFrameId(f.id);
    setBefore(false);
    const target = f.images[nextStage] ? nextStage : "original";
    if (f.id === frameId) changeView(target);
    else setStage(target);
    if (f.id !== frameId && stage !== target) {
      setZoom(1);
      setPan([500, 500]);
    }
    setDraft([]);
    setTool("pan");
  }
  useEffect(() => {
    function step(e: KeyboardEvent) {
      if (
        !result ||
        (e.target as Element)?.closest("input,select,textarea") ||
        !["ArrowLeft", "ArrowRight"].includes(e.key)
      )
        return;
      if (video && perFrame && frame?.index != null) {
        e.preventDefault();
        seek(frame.index + (e.key === "ArrowRight" ? 1 : -1));
        return;
      }
      const next =
        result.frames[
          result.frames.findIndex((f) => f.id === frameId) +
            (e.key === "ArrowRight" ? 1 : -1)
        ];
      if (next) {
        e.preventDefault();
        chooseFrame(next);
      }
    }
    window.addEventListener("keydown", step);
    return () => window.removeEventListener("keydown", step);
  });
  const imagePath =
    stage === "summary"
      ? reference?.images.original
      : stage === "map"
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
  const original =
    stage === "summary" || stage === "original" || stage === "boundary";
  function changeView(next: string) {
    const toPhoto = ["summary", "original", "boundary", "edges"].includes(next);
    const fromPhoto = original || stage === "edges";
    if (toPhoto !== fromPhoto) {
      const matrix = frame && originalTransform(frame);
      if (matrix && zoom > 1) {
        const transform = toPhoto ? matrix : matrix.inverse();
        const center = new DOMPoint(...pan).matrixTransform(transform);
        setPan([center.x, center.y]);
        setZoom(
          Math.max(
            1,
            Math.min(16, zoom / Math.hypot(transform.a, transform.b)),
          ),
        );
      } else {
        setPan([500, 500]);
        setZoom(1);
      }
    }
    setStage(next);
  }
  const canOverlay =
    stage === "map" ||
    stage === "combined" ||
    stage === "aligned" ||
    (original && !!frame?.matrix);
  const canDraw =
    canOverlay && !previewEnabled && stage !== "boundary" && !!frame?.matrix;
  const picking =
    tool === "center" ||
    tool === "radius" ||
    tool === "marker1" ||
    tool === "marker2" ||
    tool === "sample";
  const erasing = (shift || tool === "erase") && canDraw && overlay;
  useEffect(() => {
    function keyDown(e: KeyboardEvent) {
      if (e.key === "Shift") setShift(true);
      if (
        busy ||
        (e.target as Element)?.closest(
          'input:not([type="range"]):not([type="checkbox"]),select,textarea',
        )
      )
        return;
      if (canDraw && !e.ctrlKey && !e.metaKey && !e.altKey) {
        const key = e.code;
        if (["KeyL", "KeyP", "KeyE"].includes(key)) {
          e.preventDefault();
          setDraft([]);
          setOverlay(true);
          setTool(
            key === "KeyL" ? "polyline" : key === "KeyP" ? "point" : "erase",
          );
          if (key !== "KeyE")
            setManualCategory(key === "KeyL" ? "Line" : "Point");
        }
        if (erasing && ["Digit0", "Digit1", "Digit2"].includes(key)) {
          setEraseType(
            key === "Digit1" ? "Line" : key === "Digit2" ? "Point" : "all",
          );
        }
      }
      if (e.key === "Escape") {
        setTool("pan");
        setDraft([]);
        pencil.current = null;
      }
      if (
        (e.ctrlKey || e.metaKey) &&
        e.key.toLowerCase() === "z" &&
        !previewEnabled
      ) {
        e.preventDefault();
        undo();
      }
      if (e.key === "Enter" && tool === "polyline" && draft.length > 1) {
        e.preventDefault();
        addManual(draft, "polyline");
      }
    }
    function up(e: KeyboardEvent) {
      if (e.key === "Shift") setShift(false);
    }
    function reset() {
      setShift(false);
      stroke.current = null;
      dragging.current = null;
      pencil.current = null;
    }
    window.addEventListener("keydown", keyDown);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", reset);
    return () => {
      window.removeEventListener("keydown", keyDown);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", reset);
    };
  });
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
  function mapPoint(e: React.PointerEvent | React.MouseEvent): XY {
    const p = locate(e);
    const matrix = original && frame ? originalTransform(frame) : undefined;
    if (!matrix) return p;
    const q = new DOMPoint(...p).matrixTransform(matrix.inverse());
    return [q.x, q.y];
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
      ...(kind === "point" ? { motion: "manual" as const } : {}),
      geometry,
      confidence: null,
      score: null,
      source: "manual",
      evidence: [{ frame: frame.id, geometry, score: null }],
    };
    saveUndo();
    setMotion("all");
    setShowLocal(true);
    setObjects((prev) => [...prev, item]);
    setSelection(item.id);
    setVisible((prev) => new Set([...prev, manualCategory]));
    setOverlay(true);
    setDraft([]);
  }
  const override = frame && settings.overrides[frame.name];
  const cx = override?.cx ?? frame?.cx ?? 0,
    cy = override?.cy ?? frame?.cy ?? 0;
  const scale = 1000 / Math.max(frame?.width || 1, frame?.height || 1);
  const ox = (1000 - (frame?.width || 0) * scale) / 2,
    oy = (1000 - (frame?.height || 0) * scale) / 2;
  const ellipse =
    override?.cx == null && override?.cy == null && override?.radius == null
      ? frame?.ellipse
      : null;
  const markers = [
    override?.marker1 ?? frame?.markers?.[0],
    override?.marker2 ?? frame?.markers?.[1],
  ];
  function handleClick(e: React.MouseEvent<SVGSVGElement>) {
    if (
      skipClick.current ||
      dragging.current?.moved ||
      e.shiftKey ||
      tool === "erase"
    )
      return;
    if (video && result && stage === "usable_coverage") {
      const [x, y] = locate(e).map((q) => q * 1.6);
      const tile = video.tiles
        .filter((t) => x >= t.x && x < t.x + 250 && y >= t.y && y < t.y + 250)
        .sort((a, b) => b.score - a.score)[0];
      const target = tile && result.frames.find((f) => f.id === tile.frame);
      if (target) lookAt(target, x / 1.6, y / 1.6);
      return;
    }
    if (tool === "pan") {
      setSelection("");
      return;
    }
    if (picking && frame?.width && frame.height && stage === "original") {
      const [px, py] = locate(e);
      const x = Math.round((px - ox) / scale),
        y = Math.round((py - oy) / scale);
      if (x < 0 || y < 0 || x >= frame.width || y >= frame.height) return;
      const radius = Math.hypot(x - cx, y - cy);
      if (
        tool === "radius" &&
        (radius <= 10 || radius > Math.max(frame.width, frame.height))
      )
        return;
      if (video && tool === "sample") {
        const key = { ...override, marker2: [x, y] as XY };
        delete key.rotation;
        setSettings({
          ...settings,
          video_marker: frame.name,
          overrides: { ...withoutSample(), [frame.name]: key },
        });
        setTool("pan");
        return;
      }
      const change =
        tool === "center"
          ? { cx: x, cy: y }
          : tool === "radius"
            ? { radius }
            : { [tool]: [x, y] };
      const key = { ...override, ...change };
      if (video && tool === "marker2") delete key.rotation;
      update("overrides", {
        ...settings.overrides,
        [frame.name]: key,
      });
      setTool("pan");
      return;
    }
    if (!canDraw) return;
    const p = mapPoint(e);
    if (!geometryIsInside(p)) return;
    if (tool === "point") addManual([p], "point");
    else setDraft((d) => [...d, p]);
  }
  function sweep(e: React.PointerEvent<SVGSVGElement>) {
    const p = mapPoint(e);
    const s = stroke.current;
    if (!s) return;
    const projection = original && frame ? originalTransform(frame) : undefined;
    const k = projection ? Math.hypot(projection.a, projection.b) : 1;
    const radius = 7 / ((canvas.current?.getScreenCTM()?.a ?? 1) * k);
    const hits = hitMarks(
      eraseType === "all"
        ? visibleParts
        : visibleParts.filter((o) => o.category === eraseType),
      s.last,
      p,
      radius,
    );
    if (hits.size) {
      if (!perFrame)
        for (const part of visibleParts)
          if (part.line_group && hits.has(part.id)) hits.add(part.line_group);
      erase(hits, perFrame, !s.changed);
      s.changed = true;
    }
    s.last = p;
  }
  function handleDown(e: React.PointerEvent<SVGSVGElement>) {
    if (!e.isPrimary || e.button !== 0) return;
    skipClick.current = false;
    if ((erasing || e.shiftKey) && canDraw && overlay) {
      skipClick.current = true;
      stroke.current = { last: mapPoint(e), changed: false };
      e.currentTarget.setPointerCapture(e.pointerId);
      sweep(e);
      return;
    }
    if (tool === "polyline" && canDraw) {
      const p = mapPoint(e);
      if (geometryIsInside(p)) {
        pencil.current = {
          start: [e.clientX, e.clientY],
          points: [...draft, p],
        };
        e.currentTarget.setPointerCapture(e.pointerId);
      }
      return;
    }
    if (tool !== "pan" || (e.target as Element).closest(".feature")) return;
    dragging.current = {
      point: [e.clientX, e.clientY],
      center: pan,
      moved: false,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  }
  function handleMove(e: React.PointerEvent<SVGSVGElement>) {
    if (stroke.current) {
      const point = mapPoint(e);
      if (
        point[0] !== stroke.current.last[0] ||
        point[1] !== stroke.current.last[1]
      )
        sweep(e);
      return;
    }
    if (pencil.current) {
      const p = mapPoint(e),
        { start, points } = pencil.current;
      if (!geometryIsInside(p)) return;
      if (Math.hypot(e.clientX - start[0], e.clientY - start[1]) >= 3) {
        skipClick.current = true;
        pencil.current = {
          start: [e.clientX, e.clientY],
          points: [...points, p],
        };
        setDraft(pencil.current.points);
      }
      return;
    }
    if (!dragging.current) return;
    const d = dragging.current;
    const dx = e.clientX - d.point[0],
      dy = e.clientY - d.point[1];
    if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
    const matrix = canvas.current?.getScreenCTM();
    if (matrix && d.moved)
      setPan([d.center[0] - dx / matrix.a, d.center[1] - dy / matrix.d]);
  }
  function handleUp(e: React.PointerEvent<SVGSVGElement>) {
    if (stroke.current) {
      const point = mapPoint(e);
      if (
        point[0] !== stroke.current.last[0] ||
        point[1] !== stroke.current.last[1]
      )
        sweep(e);
      stroke.current = null;
      return;
    }
    if (pencil.current) {
      const { points } = pencil.current;
      pencil.current = null;
      if (skipClick.current && points.length > 1) addManual(points, "polyline");
      return;
    }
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
  const qualityLabels: Record<string, string> = {
    estimated: "Автосовмещение",
    review: "Уточните метки и край",
    manual: "Геометрия исправлена",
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
                  setExportFormat(
                    e.target.value as "svg" | "png" | "json" | "photo",
                  )
                }
              >
                <option value="svg">SVG</option>
                <option value="png">PNG</option>
                {reference && <option value="photo">Фото + карта</option>}
                <option value="json">JSON</option>
              </select>
              <button onClick={() => downloadResult(exportFormat)}>
                Экспорт ↓
              </button>
            </div>
          )}
          <button
            disabled={busy}
            className="primary"
            onClick={() => fileInput.current?.click()}
          >
            ＋ Новая серия
          </button>
          <input
            ref={fileInput}
            type="file"
            multiple
            accept=".mov,.mp4,.m4v,.heic,.heif,.hif,.jpg,.jpeg,.png"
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
      <main className="workspace" inert={busy}>
        <aside className="left pane">
          <div className="pane-head">
            <span>ИСТОЧНИКИ</span>
            <span>{result?.frames.length ?? 0}</span>
          </div>
          {samples.length > 0 && (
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
          )}
          {result && reference && (
            <div className="reference-controls">
              <label>
                Эталонное фото
                <select
                  aria-label="Эталонное фото"
                  value={reference.id}
                  onChange={(e) => {
                    const next = result.frames.find(
                      (f) => f.id === e.target.value,
                    );
                    if (next) showReference(next);
                  }}
                >
                  {result.frames
                    .filter((f) => f.matrix)
                    .map((f) => (
                      <option key={f.id} value={f.id}>
                        {f.name}
                      </option>
                    ))}
                </select>
              </label>
            </div>
          )}
          <div className="pane-head frames-title">
            <span>КАДРЫ ← →</span>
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
                  <img
                    loading="lazy"
                    src={asset(jobId, f.images.thumbnail ?? f.images.original)}
                    alt=""
                  />
                ) : (
                  <div className="missing-thumbnail">!</div>
                )}
                <div>
                  <b>
                    {video
                      ? `№${f.index} · ${f.seconds?.toFixed(2)} с · ${f.rotation?.toFixed(1)}°`
                      : `${String(i + 1).padStart(2, "0")} · ${f.name}`}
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
                    {f.id === referenceId && "★ "}
                    {video && f.quality === "review"
                      ? "Угол восстановлен"
                      : qualityLabels[f.quality]}
                  </small>
                  <small>
                    {showingPreview && f.id === frameId
                      ? "Проба · " + scoped.length
                      : "Отметок · " + (frameCounts[f.id] ?? 0)}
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
              <button
                onClick={() => {
                  setGuides(true);
                  chooseFrame(frame, video ? "original" : "boundary");
                }}
              >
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
                  setSettings({
                    ...settings,
                    overrides: next,
                    video_marker:
                      settings.video_marker === frame.name
                        ? ""
                        : settings.video_marker,
                  });
                }}
              >
                Сбросить коррекцию
              </button>
              {!video && (
                <p className="small muted">
                  {sourceLabel(frame)} · расхождение меток{" "}
                  {frame.marker_disagreement == null
                    ? "—"
                    : Math.round(frame.marker_disagreement) + "°"}
                </p>
              )}
              {frame.error && <p className="danger">{frame.error}</p>}
            </details>
          )}
        </aside>
        <section className="center">
          <div className="viewbar">
            <div className="tabs">
              {["summary", "map", "original", "aligned"].map((s) => (
                <button
                  key={s}
                  className={
                    (stage === s ? "active " : "") +
                    (s === "original" ? "frame-tab" : "")
                  }
                  disabled={
                    !result ||
                    (s === "summary" && !reference) ||
                    ((s === "aligned" || s === "original") && !frame?.images[s])
                  }
                  onClick={() => {
                    if (s === "summary" && reference) {
                      showReference(reference);
                      return;
                    }
                    changeView(s);
                    if (s === "map") {
                      setOverlay(true);
                      if (!frame?.matrix && reference) setFrameId(reference.id);
                    }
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
                ["summary", "map", "original", "aligned"].includes(stage)
                  ? ""
                  : stage
              }
              onChange={(e) => {
                changeView(e.target.value || "original");
                setTool("pan");
                setDraft([]);
              }}
              disabled={!result}
            >
              <option value="">Диагностика</option>
              {[
                "combined",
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
                    (k !== "usable" &&
                      result?.images[k === "usable_coverage" ? "usable" : k]),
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
                aria-keyshortcuts="L"
                title="Линия · L"
                disabled={!canDraw}
                className={tool === "polyline" ? "active" : ""}
                onClick={() => {
                  setOverlay(true);
                  setTool("polyline");
                  setManualCategory("Line");
                  setDraft([]);
                }}
              >
                ╱ Линия
              </button>
              <button
                aria-keyshortcuts="P"
                title="Точка · P"
                disabled={!canDraw}
                className={tool === "point" ? "active" : ""}
                onClick={() => {
                  setOverlay(true);
                  setTool("point");
                  setManualCategory("Point");
                  setDraft([]);
                }}
              >
                • Точка
              </button>
              <button
                title="Ластик · E или удерживайте Shift"
                disabled={!canDraw}
                className={erasing ? "active" : ""}
                onClick={() => {
                  setTool(tool === "erase" ? "pan" : "erase");
                  setDraft([]);
                  setOverlay(true);
                }}
              >
                Ластик
              </button>
              <button
                title="Отменить правку · ⌘Z / Ctrl+Z"
                aria-label="Отменить правку"
                disabled={
                  previewEnabled || (!history.current.length && !draft.length)
                }
                onClick={undo}
              >
                ↶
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
              Разметка
            </label>
          </div>
          {erasing && (
            <div className="edit-hint">
              <span>Стирать</span>
              <div className="tool-group">
                {(["all", "Line", "Point"] as const).map((v, i) => (
                  <button
                    key={v}
                    className={eraseType === v ? "active" : ""}
                    onClick={() => setEraseType(v)}
                  >
                    {i} · {v === "all" ? "Всё" : labels[v]}
                  </button>
                ))}
              </div>
            </div>
          )}
          {result && canDraw && (
            <div className="edit-hint">
              <span>
                {erasing
                  ? perFrame
                    ? "Ластик · только этот кадр"
                    : "Ластик · удалить из всей серии"
                  : picking
                    ? "Укажите положение на фото"
                    : tool === "polyline"
                      ? "Проведите линию или отметьте вершины · Enter завершает"
                      : tool === "point"
                        ? "Клик добавляет точку · Esc для выхода"
                        : perFrame
                          ? "Shift + клик или протяжка · стереть на кадре"
                          : "Shift + клик или протяжка · стереть из серии"}
              </span>
              {perFrame && frame?.matrix && (
                <button onClick={() => showReference(frame)}>
                  {frameId === referenceId
                    ? "К итогу на фото"
                    : "Сделать эталоном"}
                </button>
              )}
              {!perFrame && reference && (
                <span>
                  {stage === "summary"
                    ? "★ " + reference.name + " · вся серия"
                    : "Ручная разметка · " + (frame?.name ?? "")}
                </span>
              )}
            </div>
          )}
          {result && imagePath && (
            <div className="adjust">
              <label>
                Яркость <output>{brightness}%</output>
                <input
                  aria-label="Яркость"
                  type="range"
                  min="50"
                  max="400"
                  value={brightness}
                  onChange={(e) => setBrightness(+e.target.value)}
                />
              </label>
              <label>
                Контраст <output>{contrast}%</output>
                <input
                  aria-label="Контраст"
                  type="range"
                  min="50"
                  max="250"
                  value={contrast}
                  onChange={(e) => setContrast(+e.target.value)}
                />
              </label>
              <button
                onClick={() => {
                  setBrightness(100);
                  setContrast(100);
                }}
              >
                Сброс
              </button>
            </div>
          )}
          {stage === "original" && frame?.width && (
            <div className="adjust">
              <label>
                <input
                  type="checkbox"
                  checked={guides}
                  onChange={(e) => setGuides(e.target.checked)}
                />
                {sourceLabel(frame)}
              </label>
              {(["center", "radius", "marker1", "marker2"] as const).map(
                (key, i) =>
                  video && key === "marker1" ? null : (
                    <button
                      key={key}
                      className={tool === key ? "active" : ""}
                      onClick={() => {
                        setGuides(true);
                        setTool(tool === key ? "pan" : key);
                        setDraft([]);
                      }}
                    >
                      {i >= 2 && (
                        <i
                          style={{
                            background:
                              i === 2
                                ? settings.orange_color
                                : settings.blue_color,
                          }}
                        />
                      )}
                      {video && i === 3
                        ? settings.video_marker === frame.name
                          ? "Сместить образец"
                          : "Поправить здесь"
                        : ["Центр", "Край", "Метка 1", "Метка 2"][i]}
                      {i >= 2 && !markers[i - 2] ? " ?" : ""}
                    </button>
                  ),
              )}
              {video && (
                <>
                  <button
                    className={tool === "sample" ? "active" : ""}
                    onClick={() => {
                      setGuides(true);
                      setTool(tool === "sample" ? "pan" : "sample");
                      setDraft([]);
                    }}
                  >
                    Метка для всего видео
                  </button>
                  {settings.video_marker && (
                    <button
                      title="Убрать образец и вернуться к поиску по цвету"
                      onClick={() =>
                        setSettings({
                          ...settings,
                          overrides: withoutSample(),
                          video_marker: "",
                        })
                      }
                    >
                      Убрать образец №{Number(settings.video_marker.slice(6))} ×
                    </button>
                  )}
                </>
              )}
              {geometryChanged && (
                <button
                  className="primary"
                  disabled={busy}
                  onClick={() =>
                    process("/api/runs/" + jobId + "/reanalyze", new FormData())
                  }
                >
                  Пересчитать серию
                </button>
              )}
              <small>
                {tool === "sample"
                  ? "Щёлкните внутри метки на оправе, затем пересчитайте видео"
                  : video && tool === "marker2"
                    ? settings.video_marker === frame.name
                      ? "Сдвиг изменит образец для всего видео"
                      : "Укажите ту же метку для поправки угла рядом с этим кадром"
                    : picking
                      ? "Укажите положение на снимке"
                      : dirty
                        ? showingPreview
                          ? "Предпросмотр кадра"
                          : "Исходная разметка"
                        : "Для исправления выберите инструмент"}
              </small>
            </div>
          )}
          {video && frame && (
            <Timeline
              video={video}
              frame={frame}
              settings={settings}
              seek={seek}
            />
          )}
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
                <h1>Новая серия</h1>
                <p>
                  Добавьте видео вращения или фотографии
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
                <small>MOV / MP4 / M4V · HEIF / HIF · JPEG · PNG</small>
              </div>
            ) : (
              <div className="viewport">
                {imagePath && (
                  <PhotoLayer
                    key={jobId + imagePath}
                    src={asset(jobId, imagePath)}
                    pan={pan}
                    zoom={zoom}
                    brightness={brightness}
                    contrast={contrast}
                  />
                )}
                <svg
                  ref={canvas}
                  className={
                    "lens-view " +
                    (erasing
                      ? "eraser"
                      : picking
                        ? "targeting"
                        : tool === "point" || tool === "polyline"
                          ? "pencil"
                          : "")
                  }
                  viewBox={viewBox}
                  onClick={handleClick}
                  onPointerDown={handleDown}
                  onPointerMove={handleMove}
                  onPointerUp={handleUp}
                  onPointerCancel={() => {
                    stroke.current = null;
                    pencil.current = null;
                    skipClick.current = true;
                    dragging.current = null;
                  }}
                  onWheel={(e) =>
                    setZoom((z) =>
                      Math.max(
                        1,
                        Math.min(16, z * (e.deltaY < 0 ? 1.12 : 0.89)),
                      ),
                    )
                  }
                >
                  {stage === "original" && guides && frame?.width && (
                    <g
                      pointerEvents="none"
                      transform={`translate(${ox} ${oy}) scale(${scale})`}
                      fill="none"
                      stroke="#74e8ba"
                      strokeWidth={1.5 / scale / zoom}
                    >
                      <ellipse
                        cx={cx}
                        cy={cy}
                        rx={
                          ellipse?.axes[0] ?? override?.radius ?? frame.radius
                        }
                        ry={
                          ellipse?.axes[1] ?? override?.radius ?? frame.radius
                        }
                        transform={`rotate(${ellipse?.angle ?? 0} ${cx} ${cy})`}
                      />
                      <path
                        d={`M${cx - 9 / scale / zoom} ${cy}h${18 / scale / zoom} M${cx} ${cy - 9 / scale / zoom}v${18 / scale / zoom}`}
                      />
                      {markers.map(
                        (m, i) =>
                          m && (
                            <g
                              key={i}
                              stroke={
                                i === 0
                                  ? settings.orange_color
                                  : settings.blue_color
                              }
                            >
                              <circle
                                cx={m[0]}
                                cy={m[1]}
                                r={18 / scale}
                                strokeWidth={3 / scale}
                              />
                              <text
                                x={m[0]}
                                y={m[1] + 6 / scale}
                                textAnchor="middle"
                                fill="white"
                                stroke="black"
                                paintOrder="stroke"
                                fontSize={18 / scale}
                              >
                                {video ? "М" : i + 1}
                              </text>
                            </g>
                          ),
                      )}
                    </g>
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
                        original && frame
                          ? originalTransform(frame)?.toString()
                          : undefined
                      }
                    >
                      {filtered.map((o) => (
                        <g key={o.id}>
                          {(o.fragments ?? [o]).map((part) => (
                            <Shape
                              key={part.id}
                              magnified={zoom >= 3}
                              geometry={part.geometry}
                              color={markColor(o, settings.colors)}
                              selected={selection === o.id}
                              interactive={tool === "pan" && !erasing}
                              id={o.id}
                              onClick={setSelection}
                            />
                          ))}
                        </g>
                      ))}
                    </g>
                  )}
                  {draft.length > 0 && (
                    <g
                      pointerEvents="none"
                      transform={
                        original && frame
                          ? originalTransform(frame)?.toString()
                          : undefined
                      }
                    >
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
              </div>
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
                <span>
                  {original && frame?.width
                    ? frame.width + " × " + frame.height
                    : "1000 × 1000 · R480"}
                </span>
              </div>
            )}
            {(tool === "point" || tool === "polyline") && (
              <div className="draw-panel">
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
                ? (canOverlay && overlay ? filtered.length : 0) + " на оверлее"
                : "Карта дефектов"}
            </span>
            <span className={coverage != null && coverage < 0.65 ? "warn" : ""}>
              {result
                ? frame?.quality === "proxy" && perFrame
                  ? "Превью"
                  : (video && !perFrame ? "Покрытие · " : "Зона анализа · ") +
                    percentage(coverage) +
                    " стекла"
                : "Ожидание серии"}
            </span>
            <span>
              {previewEnabled
                ? showingPreview
                  ? "Предпросмотр"
                  : "До изменений"
                : edited
                  ? "Правки до экспорта"
                  : ""}
            </span>
          </div>
        </section>
        <aside className="right pane">
          <div className="pane-head">
            <span>
              {showingPreview
                ? "ПРЕДПРОСМОТР"
                : perFrame
                  ? "ОТМЕТКИ КАДРА"
                  : "ИТОГ СЕРИИ"}
            </span>
            <strong className="total">{scoped.length}</strong>
          </div>
          {video && result && (
            <>
              <div className="video-report">
                <button
                  className={stage === "usable_coverage" ? "active" : ""}
                  onClick={() => {
                    changeView("usable_coverage");
                    setZoom(1);
                    setPan([500, 500]);
                    setTool("pan");
                    setDraft([]);
                    setSelection("");
                  }}
                >
                  Покрытие <b>{(video.metrics.coverage * 100).toFixed(2)}%</b>{" "}
                  ↗
                </button>
                <p>
                  {video.selected} из {video.decoded} кадров в анализе ·{" "}
                  {video.tracking.tracked ?? 0} с автотрекингом
                </p>
                {!perFrame && count.Line > 0 && (
                  <p>
                    Линий на карте — {count.Line}. Наблюдений этих линий —{" "}
                    {lineObservations}. Нажмите на линию, чтобы сравнить кадры.
                    {scoped.some((o) => o.fragments) &&
                      " Знак × указывает число объединённых отрезков."}
                  </p>
                )}
                {stage === "usable_coverage" ? (
                  <p>
                    Чем светлее бирюзовый, тем больше ракурсов. Жёлтый — мало
                    данных. Красный — нет обзора. Нажмите на участок, чтобы
                    открыть лучший доступный кадр.
                  </p>
                ) : (
                  <p>
                    Precision и Recall пока неизвестны. Нужна независимая
                    разметка царапин.
                  </p>
                )}
                <a
                  href={asset(jobId, "reference.html")}
                  target="_blank"
                  rel="noopener"
                >
                  Разметить без подсказок ↗
                </a>
                {!perFrame && (
                  <label>
                    <input
                      type="checkbox"
                      checked={onlyMoving}
                      onChange={(e) => {
                        setOnlyMoving(e.target.checked);
                        setSelection("");
                      }}
                    />{" "}
                    Только вращающиеся и ручные
                  </label>
                )}
                {!perFrame && opticalCount > 0 && (
                  <label>
                    <input
                      type="checkbox"
                      checked={showOptics}
                      onChange={(e) => {
                        setShowOptics(e.target.checked);
                        setSelection("");
                      }}
                    />{" "}
                    Показать кольца и отражения · {opticalCount}
                  </label>
                )}
                {showOptics && !perFrame && opticalCount > 0 && (
                  <p>
                    Сиреневым отмечены вероятные контуры и отражения. Выберите
                    линию для проверки. Пока флажок включён, эти линии попадут в
                    экспорт изображений.
                  </p>
                )}
                {!perFrame && spotCount > 0 && (
                  <label>
                    <input
                      type="checkbox"
                      checked={showSpots}
                      onChange={(e) => {
                        setShowSpots(e.target.checked);
                        setSelection("");
                      }}
                    />
                    Показать как линии пятна и цепочки · {spotCount}
                  </label>
                )}
                <p>
                  {frame?.quality === "proxy" && perFrame
                    ? "Для анализа кадра задайте метку, центр или край и пересчитайте серию."
                    : perFrame
                      ? "Кандидаты текущего кадра."
                      : "Фильтры действуют на итог и экспорт изображений. В JSON сохраняются исходные отрезки и связи между ними."}
                </p>
              </div>
              {selected && !showingPreview && (
                <>
                  {selected.fragments && (
                    <div className="explain">
                      <b>Объединено отрезков · {selected.fragments.length}</b>
                      <p>
                        Направления и положение совпали при повороте. Промежутки
                        оставлены пустыми.
                      </p>
                      <button
                        onClick={() => {
                          saveUndo();
                          setObjects((prev) =>
                            splitLines(prev, new Set([selected.id])),
                          );
                        }}
                      >
                        Разъединить отрезки
                      </button>
                    </div>
                  )}
                  {(selected.line_pattern || selected.optical_artifact) && (
                    <div className="explain">
                      {selected.optical_artifact ? (
                        <>
                          {
                            {
                              edge: "Похоже на край кольца. По одну сторону линии светлее, и граница продолжается за обоими концами.",
                              band: "Короткий слабый штрих идёт вдоль светлого кольца. По обе стороны от штриха повторяется тот же рисунок полос.",
                              reflection:
                                "Рядом со штрихом видны несколько пятен цвета метки на одной оси. Это может быть её отражение.",
                            }[selected.optical_artifact]
                          }{" "}
                          Признак виден в{" "}
                          {
                            selected.evidence.filter(
                              (e) =>
                                e.optics?.reason === selected.optical_artifact,
                            ).length
                          }{" "}
                          из {selected.evidence.length} наблюдений.
                        </>
                      ) : selected.line_pattern === "chain" ? (
                        "Вдоль линии видны отдельные пики с провалами яркости."
                      ) : (
                        "Короткий широкий след с перепадом яркости похож на пятно."
                      )}{" "}
                      {selected.keep_line
                        ? "Оставлено вручную."
                        : "По умолчанию скрыто на карте."}
                      {selected.motion === "glass" && (
                        <button
                          className="analyze"
                          onClick={() => {
                            saveUndo();
                            setObjects((prev) =>
                              prev.map((o) =>
                                o.id === selected.id
                                  ? { ...o, keep_line: !o.keep_line }
                                  : o,
                              ),
                            );
                            if (
                              selected.keep_line &&
                              !(selected.optical_artifact
                                ? showOptics
                                : showSpots) &&
                              !perFrame
                            )
                              setSelection("");
                          }}
                        >
                          {selected.keep_line
                            ? "Снова применять фильтр"
                            : "Оставить эту линию на карте"}
                        </button>
                      )}
                    </div>
                  )}
                  <Sources
                    object={selected}
                    frames={result.frames}
                    url={(path) => asset(jobId, path)}
                    open={lookAt}
                  />
                </>
              )}
            </>
          )}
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
                  <span>{labels[c]}</span>
                </label>
                <b>{count[c] ?? 0}</b>
              </div>
            ))}
          </div>
          {stage === "summary" && reference && (
            <div className="source-layers">
              <label>
                <input
                  type="checkbox"
                  checked={showLocal}
                  onChange={(e) => {
                    setShowLocal(e.target.checked);
                    setOverlay(true);
                  }}
                />
                Есть на эталоне <b>{frameCounts[reference.id] ?? 0}</b>
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={showTransferred}
                  onChange={(e) => {
                    setShowTransferred(e.target.checked);
                    setOverlay(true);
                  }}
                />
                Только с других кадров{" "}
                <b>{displayed.length - (frameCounts[reference.id] ?? 0)}</b>
              </label>
            </div>
          )}
          {result && !showingPreview && (!video || perFrame || !onlyMoving) && (
            <div className="motion-panel">
              <div>Точки по движению</div>
              <button
                className={motion === "all" ? "active" : ""}
                onClick={() => filterMotion("all")}
              >
                Все точки <b>{count.Point}</b>
              </button>
              <button
                className={motion === "movingOrUnknown" ? "active" : ""}
                onClick={() => filterMotion("movingOrUnknown")}
              >
                Скрыть неподвижные <b>{count.Point - motionCounts.sensor}</b>
              </button>
              {(Object.keys(motionLabels) as Motion[]).map((key) => (
                <button
                  key={key}
                  className={motion === key ? "active" : ""}
                  onClick={() => filterMotion(key)}
                >
                  {motionLabels[key]} <b>{motionCounts[key]}</b>
                </button>
              ))}
              <small>
                Совпадение после поворота говорит в пользу точки на стекле.
                Фильтр не удаляет отметки и не меняет экспорт.
              </small>
            </div>
          )}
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
          {result && !video && (
            <div className="explain">
              {perFrame ? (
                frame?.matrix ? (
                  <>
                    Зона анализа · <b>{percentage(coverage)}</b> стекла.{" "}
                    {applied?.min_signal
                      ? "Включено отсечение теней."
                      : "Чёрный фон включён."}{" "}
                    <button
                      onClick={() => {
                        if (frame)
                          chooseFrame(
                            frame,
                            stage === "usable" ? "original" : "usable",
                          );
                      }}
                    >
                      {stage === "usable"
                        ? "Вернуться к фото"
                        : "Показать маску"}
                    </button>
                  </>
                ) : (
                  "Кадр исключён. Проверьте метки и границу стекла."
                )
              ) : (
                <>
                  В зону анализа хотя бы одного кадра вошло{" "}
                  {percentage(coverage)} стекла.
                  {needReview > 0 && (
                    <div className="warn">
                      Стоит уточнить метки и край на {needReview} из{" "}
                      {result.frames.length} фото. От этого зависит совпадение
                      точек.
                    </div>
                  )}
                </>
              )}
              <div>
                {stage === "usable"
                  ? "Белое — зона анализа, чёрное — пропуски."
                  : stage === "aligned"
                    ? "Один кадр с поворотом и масштабом по меткам."
                    : perFrame
                      ? "Список отметок справочный. Проверять каждую не требуется."
                      : "Здесь объединены наблюдения со всех кадров."}
              </div>
            </div>
          )}
          {perFrame && frame?.exposure && (
            <details className="exposure-info">
              <summary>Экспозиция кадра</summary>
              <div className="detail-value">
                Чёрные пиксели{" "}
                <b>{(100 * frame.exposure.black_fraction).toFixed(1)}%</b>
              </div>
              <div className="detail-value">
                Света у предела{" "}
                <b>{(100 * frame.exposure.near_clip_fraction).toFixed(2)}%</b>
              </div>
              <div className="detail-value">
                Маска бликов{" "}
                <b>{(100 * frame.exposure.glare_fraction).toFixed(1)}%</b>
              </div>
              <p>
                В пределах стекла на выровненном снимке до коррекции просмотра.
                Чёрное — все каналы 0. Света — хотя бы один канал от 250 из 255.
                Блики могут перекрываться со светами.
              </p>
              <p>
                Чёрный фон допустим. Увеличьте слабую линию и убедитесь, что она
                видна рядом с бликом.
              </p>
            </details>
          )}
          <div className="pane-head section-head">
            <span>ЧУВСТВИТЕЛЬНОСТЬ</span>
            <button
              onClick={() =>
                setThresholds({
                  line_threshold: defaults.line_threshold,
                  line_low_ratio: defaults.line_low_ratio,
                  point_threshold: defaults.point_threshold,
                  filter_point_noise: defaults.filter_point_noise,
                })
              }
            >
              По умолчанию
            </button>
          </div>
          {video && (
            <label className="slider">
              <span>
                Отбор кадров{" "}
                <b>
                  Частей · {settings.video_frames}
                  {span >= 10
                    ? " · ≈" +
                      (span / settings.video_frames)
                        .toFixed(1)
                        .replace(".", ",") +
                      "°"
                    : " по времени"}
                </b>
              </span>
              <input
                aria-label="На сколько частей разделить поворот"
                type="range"
                min="4"
                max="120"
                value={settings.video_frames}
                onChange={(e) => update("video_frames", +e.target.value)}
              />
              <small>
                {span >= 10
                  ? "Делим поворот " +
                    span.toFixed(1).replace(".", ",") +
                    "° на равные части."
                  : "Поворот меньше 10°. Делим запись по номерам кадров."}{" "}
                Из каждой непустой части берём один кадр с приоритетом видимой
                метки и резкости. Добавляем первый, последний и ручные ключи.
                Больше частей — дольше расчёт.
              </small>
              <small>
                Сейчас в расчёте {video.selected} из {video.decoded} кадров.
              </small>
            </label>
          )}
          <p className="muted small">
            {video
              ? "Яркость измеряем от 0 (чёрный) до 255 (белый). Плюс показывает, насколько деталь светлее фона."
              : "Баллы учитывают контраст и шум вокруг детали. Размер измеряем отдельно."}{" "}
            Сдвиг вправо включает более слабые детали и больше шума.
          </p>
          <label className="slider">
            <span>
              Начало линии <b>{intensity(settings.line_threshold)}</b>
            </span>
            <input
              aria-valuetext={intensity(settings.line_threshold)}
              aria-label="Начало линии"
              type="range"
              min="1"
              max="18"
              step=".5"
              value={19 - settings.line_threshold}
              onChange={(e) =>
                setThresholds({ line_threshold: 19 - Number(e.target.value) })
              }
            />
            <small>
              {video
                ? "Если с обеих сторон яркость 60, хотя бы в одном месте линия должна быть от " +
                  (60 + settings.line_threshold * 2) +
                  ". Сравниваем со сторонами примерно в 3 пикселях."
                : "Если линия видна, но нигде не отмечена, уменьшите минимум баллов для начала поиска."}
            </small>
          </label>
          <label className="slider">
            <span>
              Продолжение линии{" "}
              <b>
                {intensity(settings.line_threshold * settings.line_low_ratio)}
              </b>
            </span>
            <input
              aria-label="Продолжение линии"
              aria-valuetext={intensity(
                settings.line_threshold * settings.line_low_ratio,
              )}
              type="range"
              min="0"
              max="50"
              step="5"
              value={Math.round((1 - settings.line_low_ratio) * 100)}
              onChange={(e) =>
                setThresholds({
                  line_low_ratio: (100 - Number(e.target.value)) / 100,
                })
              }
            />
            <small>
              {settings.line_low_ratio === 1
                ? "Для всей линии действует один минимум."
                : "Для соседних пикселей допускаем на " +
                  Math.round(100 * (1 - settings.line_low_ratio)) +
                  "% меньше контраста" +
                  (video
                    ? ". При фоне 60 ищем от " +
                      (
                        60 +
                        2 * settings.line_threshold * settings.line_low_ratio
                      ).toLocaleString("ru-RU")
                    : "") +
                  "."}{" "}
              Разрыв под бликом не заполняем.
            </small>
          </label>
          <label className="slider">
            <span>
              Яркость точки <b>{intensity(settings.point_threshold)}</b>
            </span>
            <input
              aria-valuetext={intensity(settings.point_threshold)}
              aria-label="Яркость точки"
              type="range"
              min="1"
              max="18"
              step=".5"
              value={19 - settings.point_threshold}
              onChange={(e) =>
                setThresholds({ point_threshold: 19 - Number(e.target.value) })
              }
            />
            <small>
              {video
                ? "При среднем фоне 60 ищем пики от " +
                  (60 + settings.point_threshold * 2) +
                  ". Проверяем максимум в окне 9 × 9 пикселей. Размер точки может быть меньше окна."
                : "Сдвиньте вправо, если пропущены тусклые пятнышки. Влево, если слишком много шума."}
            </small>
          </label>
          <label className="check noise-filter">
            <input
              type="checkbox"
              checked={settings.filter_point_noise}
              onChange={(e) =>
                setThresholds({ filter_point_noise: e.target.checked })
              }
            />
            Подавлять шум в точках
          </label>
          <p className="muted small">
            Проверяем соседние пиксели исходника и разброс яркости вокруг точки.
            Отключите для сравнения.
          </p>
          {dirty && (
            <div className="preview-note" role="status">
              {previewEnabled
                ? (preview?.error ??
                  (preview?.objects ? (
                    <>
                      <div>
                        Отметки на кадре · {appliedObjects.length} →{" "}
                        {preview.objects.length}
                      </div>
                      <div className="tool-group">
                        <button
                          className={before ? "active" : ""}
                          onClick={() => setBefore(true)}
                        >
                          Было
                        </button>
                        <button
                          className={!before ? "active" : ""}
                          onClick={() => setBefore(false)}
                        >
                          Стало
                        </button>
                      </div>
                      <small>
                        Пробный расчёт без ручных правок. Экспорт пока содержит
                        прежнюю серию.
                      </small>
                    </>
                  ) : (
                    "Считаю выбранный кадр…"
                  )))
                : geometryChanged
                  ? "Для новых настроек нужен пересчёт серии."
                  : "Для предпросмотра откройте кадр с метками."}
              <button
                className="analyze primary"
                disabled={busy}
                onClick={() =>
                  process("/api/runs/" + jobId + "/reanalyze", new FormData())
                }
              >
                Применить ко всей серии
              </button>
              <button
                className="analyze"
                onClick={() => {
                  if (applied)
                    setSettings({ ...applied, colors: settings.colors });
                  setBefore(false);
                  setSelection("");
                }}
              >
                Отменить настройки
              </button>
            </div>
          )}
          {video ? (
            <details>
              <summary>Как считаются линии и точки</summary>
              <p>
                Линия должна быть ярче фона с обеих сторон. Ищем отрезки длиной
                от 18 пикселей на сетке 1600 × 1600. Точки — локальные
                максимумы. Для обеих категорий проверяем движение между
                ракурсами.
              </p>
            </details>
          ) : (
            <details>
              <summary>Как считаются линии и точки</summary>
              <p>
                Чем ниже минимум баллов, тем больше слабых деталей и шума
                проходит отбор. Результат может разбиться на фрагменты или
                слиться.
              </p>
              <p>
                На выровненном изображении 1600 × 1600 измеряется площадь
                связанных пикселей. Для точек это 2–100 пикселей, для широких
                пятен 35–500 при пороге ×1,35. Вытянутые пятна и точки рядом с
                линиями отбрасываются.
              </p>
              <p>
                Выберите точку на снимке, чтобы узнать её площадь. Число отметок
                не равно числу повреждений.
              </p>
            </details>
          )}
          <details>
            <summary>Метки, границы и блики</summary>
            <p className="muted small">
              {video
                ? "По умолчанию ищем выбранный цвет в полосе вокруг стекла. Сравниваем кадры, ослабляем неподвижный цвет и следим за плавным поворотом. Форма может быть любой. Проверьте, что крестик идёт по оправе, а не по отражению."
                : "Задайте цвета для серии. Если оттенок изменился на одном кадре, укажите метку прямо на снимке."}
            </p>
            {video && (
              <p>
                На вкладке «Кадр» нажмите «Метка для всего видео» и щёлкните
                внутри точки или ленты. Берём цвет и расстояние до центра. Для
                серых меток ищем светлое или тёмное пятно. «Поправить здесь»
                уточняет угол в соседних кадрах. Затем пересчитайте серию.
              </p>
            )}
            {video && settings.video_marker ? (
              <p>
                Образец с кадра {Number(settings.video_marker.slice(6))}. Чтобы
                вернуться к поиску по цвету, уберите образец на вкладке «Кадр».
              </p>
            ) : (
              <div className="marker-settings">
                {(["orange", "blue"] as const).map((k) =>
                  video && k === "orange" ? null : (
                    <div className="marker-row" key={k}>
                      <input
                        type="color"
                        aria-label={
                          video
                            ? "Цвет метки на оправе"
                            : k === "orange"
                              ? "Цвет метки 1"
                              : "Цвет метки 2"
                        }
                        value={settings[`${k}_color`]}
                        onChange={(e) => update(`${k}_color`, e.target.value)}
                      />
                      <span>
                        {video
                          ? "Цвет метки на оправе"
                          : k === "orange"
                            ? "Метка 1"
                            : "Метка 2"}
                      </span>
                      {!video && (
                        <>
                          <input
                            type="number"
                            aria-label={
                              k === "orange" ? "Угол метки 1" : "Угол метки 2"
                            }
                            value={settings[`${k}_angle`]}
                            onChange={(e) =>
                              update(`${k}_angle`, +e.target.value)
                            }
                          />
                          °
                        </>
                      )}
                    </div>
                  ),
                )}
              </div>
            )}
            {(
              [
                ["marker_hue_tolerance", "Допуск оттенка", 5, 70, 1],
                ["radius_ratio", "Радиус стекла / меток", 0.35, 0.98, 0.01],
                ["glare_threshold", "Порог бликов", 100, 255, 1],
                ["min_signal", "Отсечение теней", 0, 40, 1],
              ] as const
            ).map(([key, label, min, max, step]) =>
              video && key === "marker_hue_tolerance" ? null : (
                <label className="slider" key={key}>
                  <span>
                    {video && key === "radius_ratio"
                      ? "Ожидаемый радиус стекла"
                      : label}
                    <b>
                      {key === "min_signal" && !settings[key]
                        ? "Выкл."
                        : video && key === "radius_ratio"
                          ? percentage(settings[key])
                          : settings[key]}
                    </b>
                  </span>
                  <input
                    type="range"
                    min={min}
                    max={max}
                    step={step}
                    value={settings[key]}
                    onChange={(e) => update(key, +e.target.value)}
                  />
                  {video && (
                    <small>
                      {key === "radius_ratio"
                        ? "Доля половины короткой стороны кадра. Для точной границы нажмите «Край» на фото."
                        : key === "glare_threshold"
                          ? "Пропускаем участки со средним фоном от этого уровня из 255 и небольшой отступ вокруг."
                          : "Пропускаем фон темнее этого уровня из 255. Ноль сохраняет поиск на чёрном."}
                    </small>
                  )}
                </label>
              ),
            )}
            <p>
              При боковом свете оставьте отсечение теней выключенным. Даже
              слабые точки и линии на чёрном фоне попадут в область поиска.
            </p>
          </details>
          <div className="pane-head section-head">
            <span>СПИСОК ОТМЕТОК</span>
            <span>{list.length}</span>
          </div>
          {selected ? (
            <div className="inspector">
              <div className="selected-head">
                <strong>{selected.id}</strong>
                <button onClick={() => setSelection("")}>×</button>
              </div>
              <div className="detail-value">
                <span>
                  {selected.fragments
                    ? "Оценка ведущего отрезка"
                    : "Уверенность"}
                </span>
                <b>
                  {selected.confidence == null
                    ? "Ручной"
                    : percentage(selected.confidence)}
                </b>
              </div>
              {selected.category === "Point" && !showingPreview && (
                <div className="explain">
                  <b>{motionLabels[selected.motion ?? "unknown"]}</b>
                  <div>
                    {selected.motion === "glass"
                      ? "Положение совпало после совмещения по меткам."
                      : selected.motion === "sensor"
                        ? "Осталась на месте в исходных фото. Возможен шум камеры или неподвижный блик."
                        : selected.motion === "ambiguous"
                          ? "Есть совпадения и на стекле, и в координатах камеры."
                          : selected.source === "manual"
                            ? "Добавлено вручную."
                            : "Для вывода нужны наблюдения при разных углах."}
                  </div>
                </div>
              )}
              {selected.evidence.flatMap((e, index) =>
                (e.motion_links ?? []).map((link) => {
                  const target = result?.frames.find(
                    (f) => f.id === link.frame,
                  );
                  if (
                    !target ||
                    (link.space === "glass" &&
                      link.frame < e.frame &&
                      !perFrame) ||
                    (perFrame && e.frame !== frameId)
                  )
                    return null;
                  return (
                    <button
                      key={index + e.frame + link.frame + link.space + link.id}
                      className="evidence"
                      onClick={() => {
                        setMotion("all");
                        chooseFrame(target, "original");
                        setSelection(link.id);
                      }}
                    >
                      {link.space === "glass" ? "Стекло" : "Камера"} ·{" "}
                      {link.angle}° · {target.name} →
                    </button>
                  );
                }),
              )}
              {perFrame && pointArea != null && (
                <div className="detail-value">
                  <span>Площадь на кадре</span>
                  <b>{pointArea} пикс.²</b>
                </div>
              )}
              {perFrame && support && (
                <div className="exposure-info">
                  <div className="detail-value">
                    Отклонение от фона <b>{support.contrast}</b>
                  </div>
                  <div className="detail-value">
                    <span>Соседний пиксель</span> <b>{support.neighbor}</b>
                  </div>
                  <div className="detail-value">
                    Разброс фона <b>{support.noise}</b>
                  </div>
                  <p className="small muted">
                    {support.supported
                      ? "Прошла фильтр шума"
                      : "Не прошла фильтр шума"}{" "}
                    · уровни яркости исходника
                  </p>
                </div>
              )}
              <p className="muted small">Наблюдения по кадрам</p>
              {selected.evidence.map((e, index) => (
                <button
                  className="evidence"
                  key={index + e.frame}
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
              {perFrame && (
                <button
                  className="delete"
                  disabled={previewEnabled}
                  onClick={() => erase(new Set([selected.id]), true)}
                >
                  Убрать с этого кадра
                </button>
              )}
              <button
                className="danger delete"
                disabled={previewEnabled}
                onClick={() => erase(new Set([selected.id]), false)}
              >
                Удалить из всей серии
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
                <span>
                  {o.id}
                  {o.fragments ? " ×" + o.fragments.length : ""}
                </span>
                <small>
                  {o.line_pattern || o.optical_artifact
                    ? o.keep_line
                      ? "Оставлено"
                      : o.optical_artifact
                        ? o.optical_artifact === "reflection"
                          ? "Отражение?"
                          : "Кольцо?"
                        : o.line_pattern === "chain"
                          ? "Цепочка"
                          : "Пятно"
                    : o.fragments
                      ? "Группа"
                      : o.confidence == null
                        ? "Руч."
                        : percentage(o.confidence)}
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
                  onClick={() => downloadResult(f)}
                >
                  {f.toUpperCase()} ↓
                </button>
              ))}
            </div>
            {reference && (
              <button
                className="analyze"
                onClick={() => downloadResult("photo")}
              >
                Эталонное фото с картой ↓
              </button>
            )}
            {video && (
              <a
                className="settings-download"
                href={asset(jobId, "settings.json")}
                download="settings.json"
              >
                Настройки и ключи расчёта ↓
              </a>
            )}
            <small>PNG 2000 × 2000 · прозрачный фон</small>
          </div>
        </aside>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
