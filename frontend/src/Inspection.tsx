import { useEffect, useRef, useState } from "react";
import type { Frame, Override, Settings, XY } from "./types";

const paths = {
  settings:
    "M10 2h4l.65 2.48 2.1 1.2 2.48-.65 2 3.46-1.83 1.84v3.34l1.83 1.84-2 3.46-2.48-.65-2.1 1.2L14 22h-4l-.65-2.48-2.1-1.2-2.48.65-2-3.46 1.83-1.84v-3.34L2.77 8.49l2-3.46 2.48.65 2.1-1.2Z M15.5 12a3.5 3.5 0 1 0-7 0 3.5 3.5 0 1 0 7 0",
  target: "M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 0-16 0 8 8 0 1 0 16 0",
  photo:
    "M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2ZM3 17l6-6 5 5 3-3 4 4M17 8a1.5 1.5 0 1 0-3 0 1.5 1.5 0 1 0 3 0",
  play: "M6 4l13 8-13 8z",
  pan: "M5 2l15 13-8 .2L7 21zM12 15l5 7",
  line: "M4 20 20 4",
  point: "M16 12a4 4 0 1 0-8 0 4 4 0 1 0 8 0",
  erase:
    "M3 13l10-10q1-1 2 0l6 6q1 1 0 2L11 21H8l-5-5q-1-1 0-3M7 9l8 8M11 21h10",
  close: "M5 5l14 14M5 19 19 5",
  minus: "M4 11a7 7 0 1 0 14 0 7 7 0 1 0-14 0M16 16l5 5M8 11h6",
  plus: "M4 11a7 7 0 1 0 14 0 7 7 0 1 0-14 0M16 16l5 5M8 11h6M11 8v6",
};
export function Icon({ name }: { name: keyof typeof paths }) {
  return (
    <svg
      aria-hidden="true"
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill={name === "play" || name === "point" ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
    </svg>
  );
}

export type MarkerTool = "marker1" | "marker2" | "sample" | "sampleSecondary";
type MarkerProps = {
  frame?: Frame;
  video: boolean;
  settings: Settings;
  markers: (XY | null | undefined)[];
  tool: string;
  pick: (key: MarkerTool) => void;
  change: (patch: Partial<Settings>) => void;
  colors?: number[][];
  clearSample: (secondary: boolean) => void;
};
export function MarkerPanel({
  frame,
  video,
  settings,
  markers,
  tool,
  pick,
  change,
  colors,
  clearSample,
}: MarkerProps) {
  const count = video
    ? settings.video_marker_count
    : settings.photo_marker_count;
  const key = frame && settings.overrides[frame.name];
  const slots = video ? [1, 0] : [0, 1];
  const gap = frame?.marker_disagreement;
  const pair =
    markers[0] &&
    markers[1] &&
    frame &&
    frame.cx != null &&
    frame.cy != null &&
    (key?.marker1 || frame.marker_sources?.[0] === "tracked") &&
    (key?.marker2 || frame.marker_sources?.[1] === "tracked");
  function angle([x, y]: XY) {
    return (
      (Math.atan2(x - (key?.cx ?? frame!.cx!), (key?.cy ?? frame!.cy!) - y) *
        180) /
      Math.PI
    );
  }
  return (
    <section className="markers-panel">
      <div className="pane-head">
        <span>МЕТКИ</span>
        {frame && <small>{video ? "Кадр №" + frame.index : frame.name}</small>}
      </div>
      <div className="marker-count">
        <span>Для совмещения</span>
        <div role="group" aria-label="Количество меток">
          {[1, 2].map((n) => (
            <button
              key={n}
              aria-pressed={n === count}
              className={n === count ? "active" : ""}
              onClick={() =>
                change(
                  video ? { video_marker_count: n } : { photo_marker_count: n },
                )
              }
            >
              {n}
            </button>
          ))}
        </div>
      </div>
      {slots.slice(0, count).map((slot, i) => {
        const field = slot === 0 ? "marker1" : "marker2";
        const hue = slot === 0 ? "orange_color" : "blue_color";
        const target = slot === 0 ? "orange_angle" : "blue_angle";
        const sample = i === 0 ? "sample" : "sampleSecondary";
        const origin =
          video &&
          (i === 0 ? settings.video_marker : settings.video_secondary_sample);
        const pt = markers[slot];
        const state = key?.[field]
          ? "manual"
          : video
            ? frame?.marker_sources?.[slot]
            : pt
              ? "tracked"
              : "missing";
        const outside =
          pt &&
          frame?.width &&
          frame.height &&
          (pt[0] < 0 ||
            pt[1] < 0 ||
            pt[0] >= frame.width ||
            pt[1] >= frame.height);
        const text = !frame
          ? "По цвету"
          : outside
            ? "За краем кадра"
            : state === "manual"
              ? "Задана вручную"
              : state === "tracked"
                ? "Найдена"
                : state === "interpolated"
                  ? "Прогноз"
                  : "Не найдена";
        const rgb = colors?.[i];
        return (
          <div key={field} className="marker-item">
            <div className="marker-info">
              {origin ? (
                <i
                  style={{
                    background: rgb
                      ? "rgb(" + rgb.join(",") + ")"
                      : settings[hue],
                  }}
                />
              ) : (
                <input
                  type="color"
                  aria-label={"Цвет метки " + (i + 1)}
                  value={settings[hue]}
                  onChange={(e) => change({ [hue]: e.target.value })}
                />
              )}
              <strong>Метка {i + 1}</strong>
              <span
                className={
                  frame
                    ? "detected " +
                      (outside ? "interpolated" : (state ?? "missing"))
                    : ""
                }
              >
                {text}
              </span>
            </div>
            {pt && !outside && (
              <small className="xy">
                X {Math.round(pt[0])} · Y {Math.round(pt[1])} px
              </small>
            )}
            {outside && (
              <small className="xy">
                Направление оценено, проверьте оправу.
              </small>
            )}
            {!video && (
              <label>
                Угол, °{" "}
                <input
                  type="number"
                  value={settings[target]}
                  onChange={(e) => change({ [target]: +e.target.value })}
                />
              </label>
            )}
            {frame?.width && (
              <div className="mark-actions">
                <button
                  className={tool === field ? "active" : ""}
                  onClick={() => pick(field)}
                  title="Исправить положение на этом кадре"
                >
                  <Icon name="target" />
                  {origin === frame.name ? "Сместить образец" : "Указать"}
                </button>
                {video && (
                  <button
                    className={tool === sample ? "active" : ""}
                    onClick={() => pick(sample)}
                    title="Взять образец для всего видео"
                  >
                    <Icon name="photo" />
                    Образец
                  </button>
                )}
              </div>
            )}
            {origin && (
              <button
                className="clear-sample"
                onClick={() => clearSample(i === 1)}
              >
                Убрать образец №{Number(origin.slice(6))} ×
              </button>
            )}
          </div>
        );
      })}
      {video && count === 2 && (
        <>
          <label>
            Угол от 1 к 2, °{" "}
            <input
              type="number"
              min="0"
              max="360"
              step="any"
              value={settings.video_secondary_angle}
              onChange={(e) =>
                change({
                  video_secondary_angle: Math.min(
                    360,
                    Math.max(0, +e.target.value),
                  ),
                })
              }
            />
          </label>
          {pair && (
            <button
              className="analyze"
              onClick={() =>
                change({
                  video_secondary_angle:
                    Math.round(
                      ((angle(markers[0]!) - angle(markers[1]!) + 360) % 360) *
                        10,
                    ) / 10,
                })
              }
            >
              Измерить по двум меткам
            </button>
          )}
          <p>
            По часовой стрелке от первой метки. Для противоположных меток
            укажите 180°. Используйте разные цвета.
          </p>
          {gap != null && (
            <p className={gap > 12 ? "warn" : ""}>
              Расхождение в расчёте · {gap.toFixed(1)}°
              {gap > 12 ? " · проверьте привязку" : ""}
            </p>
          )}
        </>
      )}
      <details>
        <summary>Как работают метки</summary>
        <p>
          {video
            ? "«Указать» исправляет положение на выбранном кадре. «Образец» задаёт цвет и расстояние до центра для всего ролика. Щёлкните по метке на оправе. Прогноз означает, что метку не удалось прочитать."
            : "Цвет и угол задаются для всей фотосерии. «Указать» заменяет положение метки на одном снимке."}
        </p>
      </details>
    </section>
  );
}

const fields = {
  cx: "Центр X, px",
  cy: "Центр Y, px",
  radius: "Радиус, px",
  rotation: "Поворот, °",
};
export function FrameDialog({
  frame,
  initial,
  onSave,
  onClose,
}: {
  frame: Frame;
  initial?: Override;
  onSave: (value: Override) => void;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState<Override>(initial ?? {});
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      aria-labelledby="frame-title"
      onCancel={onClose}
      onClick={(e) => {
        if (e.target === dialog.current) onClose();
      }}
    >
      <form
        onSubmit={(e) => {
          e.preventDefault();
          onSave(draft);
        }}
      >
        <header>
          <h2 id="frame-title">Геометрия кадра</h2>
          <button type="button" aria-label="Закрыть" onClick={onClose}>
            <Icon name="close" />
          </button>
        </header>
        <p>
          {frame.index == null
            ? frame.name
            : "№" + frame.index + " · " + frame.seconds?.toFixed(2) + " с"}{" "}
          · {frame.width} × {frame.height} px
        </p>
        <div className="input-grid">
          {(Object.keys(fields) as (keyof typeof fields)[]).map((k) => (
            <label key={k}>
              {fields[k]}
              <input
                type="number"
                step="any"
                min={k === "radius" ? 10.01 : k === "rotation" ? undefined : 0}
                max={
                  k === "rotation"
                    ? undefined
                    : k === "radius"
                      ? Math.max(frame.width!, frame.height!)
                      : (k === "cx" ? frame.width! : frame.height!) - 0.01
                }
                defaultValue={
                  draft[k] ??
                  (frame[k] == null ? "" : Number(frame[k]!.toFixed(2)))
                }
                onChange={(e) => {
                  const next = { ...draft };
                  if (e.target.value === "") delete next[k];
                  else next[k] = e.target.valueAsNumber;
                  setDraft(next);
                }}
              />
            </label>
          ))}
        </div>
        <label className="check">
          <input
            type="checkbox"
            checked={draft.excluded ?? false}
            onChange={(e) => setDraft({ ...draft, excluded: e.target.checked })}
          />
          Исключить кадр
        </label>
        <p>
          Координаты указаны в пикселях оригинала. Для выбора мышью используйте
          «Центр» и «Край» на снимке.{" "}
          {frame.index != null
            ? "При пересчёте положение центра, радиус и угол влияют и на соседние кадры. Исключение действует только на этот кадр."
            : "Правки применяются к снимку после пересчёта."}
        </p>
        {frame.error && <p className="danger">{frame.error}</p>}
        <footer>
          <button type="button" onClick={() => onSave({})}>
            Сбросить коррекцию
          </button>
          <button type="button" onClick={onClose}>
            Отмена
          </button>
          <button className="primary" type="submit">
            Сохранить
          </button>
        </footer>
      </form>
    </dialog>
  );
}
