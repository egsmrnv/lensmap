import type { Defect, Frame, Result, Settings } from "./types";

export type VideoData = {
  file: string;
  marker_colors?: number[][];
  decoded: number;
  selected: number;
  tracking: Record<string, number>;
  metrics: {
    coverage: number;
    precision: number | null;
    recall: number | null;
  };
  trajectory: (Required<
    Pick<
      Frame,
      | "index"
      | "seconds"
      | "cx"
      | "cy"
      | "radius"
      | "rotation"
      | "markers"
      | "marker_disagreement"
      | "marker_source"
    >
  > &
    Pick<Frame, "marker_sources">)[];
  tiles: { x: number; y: number; frame: string; score: number }[];
};

export function atIndex(result: Result, index: number): Frame | undefined {
  const source = result.video?.trajectory[index];
  if (!source) return;
  const suffix = String(index).padStart(6, "0");
  return (
    result.frames.find((f) => f.index === index) ?? {
      ...source,
      id: "frame-" + suffix,
      name: "video-" + suffix,
      quality: "proxy",
      boundary_source: "circle estimate",
      candidate_count: 0,
      width: result.frames[0].width,
      height: result.frames[0].height,
      images: { original: "previews/video-" + suffix + ".jpg" },
    }
  );
}

const status = {
  manual: "Метка задана вручную",
  tracked: "Угол определён",
  interpolated: "Угол восстановлен",
  missing: "Метка потеряна",
};

export function Timeline({
  video,
  frame,
  settings,
  seek,
}: {
  video: VideoData;
  frame: Frame;
  settings: Settings;
  seek: (index: number) => void;
}) {
  const index = frame.index ?? 0;
  const keyIndices = Object.keys(settings.overrides)
    .filter((k) => /^video-\d+$/.test(k))
    .map((k) => Number(k.slice(6)))
    .sort((a, b) => a - b);
  const gaps = video.trajectory.filter(
    (t, i) =>
      ["missing", "interpolated"].includes(t.marker_source) &&
      (!i || t.marker_source !== video.trajectory[i - 1].marker_source),
  );
  return (
    <section className="timeline">
      <div>
        <strong>
          Кадр {index} / {video.decoded - 1}
        </strong>
        <span>
          {frame.seconds?.toFixed(2)} с · {frame.rotation?.toFixed(1)}°
        </span>
        <span
          className={
            frame.quality === "review" || frame.marker_source === "interpolated"
              ? "warn"
              : ""
          }
        >
          {settings.overrides[frame.name]?.marker2 ||
          (settings.video_marker_count === 2 &&
            settings.overrides[frame.name]?.marker1)
            ? "Метка задана вручную"
            : frame.marker_source && status[frame.marker_source]}
        </span>
        {frame.quality === "proxy" && (
          <span>Превью · правка добавит кадр в анализ</span>
        )}
      </div>
      <div className="track">
        <button
          disabled={index === 0}
          onClick={() => seek(index - 1)}
          aria-label="Предыдущий кадр видео"
        >
          ‹
        </button>
        <div>
          <svg
            viewBox={`0 0 ${video.decoded} 8`}
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <rect width="100%" height="8" fill="#28777e" />
            {video.trajectory.map((t) =>
              ["missing", "interpolated"].includes(t.marker_source) ? (
                <rect
                  key={t.index}
                  x={t.index}
                  y="0"
                  width="1.2"
                  height="8"
                  fill="#f5b74b"
                />
              ) : null,
            )}
            {keyIndices.map((i) => (
              <rect key={i} x={i} width="3" height="8" fill="white" />
            ))}
          </svg>
          <input
            aria-label="Кадр видео"
            type="range"
            min="0"
            max={video.decoded - 1}
            value={index}
            onChange={(e) => seek(+e.target.value)}
          />
        </div>
        <button
          disabled={index === video.decoded - 1}
          onClick={() => seek(index + 1)}
          aria-label="Следующий кадр видео"
        >
          ›
        </button>
      </div>
      {(gaps.length > 0 || keyIndices.length > 0) && (
        <div>
          {gaps.length > 0 && (
            <button
              className="warn"
              onClick={() =>
                seek((gaps.find((t) => t.index > index) ?? gaps[0]).index)
              }
            >
              К потере метки ·{" "}
              {video.tracking.interpolated ?? video.tracking.missing} кадров
            </button>
          )}
          {keyIndices.map((i) => (
            <button key={i} onClick={() => seek(i)}>
              ◆ {i}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

export function Sources({
  object,
  frames,
  url,
  open,
}: {
  object: Defect;
  frames: Frame[];
  url: (path: string) => string;
  open: (f: Frame, x: number, y: number) => void;
}) {
  return (
    <div className="source-detail">
      <strong>
        {object.category === "Line" ? "Линия" : "Точка"} · наблюдений{" "}
        {object.evidence.length}
      </strong>
      <p>
        {object.source === "manual"
          ? "Ручная отметка"
          : object.motion === "glass"
            ? "Совпадает при вращении"
            : object.motion === "sensor"
              ? "Остаётся на месте в кадре"
              : object.motion === "ambiguous"
                ? "Движение неоднозначно"
                : "Мало данных для проверки движения"}
      </p>
      <div>
        {object.evidence.map((e, index) => {
          const f = frames.find((f) => f.id === e.frame);
          if (!f?.images.aligned) return null;
          const part = object.fragments?.findIndex((p) =>
            p.evidence.includes(e),
          );
          const pts = e.geometry.points;
          const [a, b] = [pts[0], pts[pts.length - 1]];
          const x = (a[0] + b[0]) / 2,
            y = (a[1] + b[1]) / 2,
            side = Math.max(
              object.optical_artifact ? 150 : 64,
              1.4 * Math.hypot(a[0] - b[0], a[1] - b[1]),
            );
          return (
            <button
              key={index + f.id}
              title={
                part === undefined
                  ? f.name
                  : f.name + " · " + object.fragments![part].id
              }
              onClick={() => open(f, x, y)}
            >
              <svg viewBox={`${x - side / 2} ${y - side / 2} ${side} ${side}`}>
                <image
                  href={url(f.images.aligned)}
                  width="1000"
                  height="1000"
                />
              </svg>
              {part !== undefined && (
                <>
                  Отрезок {part + 1}
                  <br />
                </>
              )}
              №{f.index} · {f.seconds?.toFixed(1)} с
              {object.optical_artifact && (
                <>
                  <br />
                  {e.optics?.reason === object.optical_artifact
                    ? "Есть признак"
                    : "Без подтверждения"}
                </>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
