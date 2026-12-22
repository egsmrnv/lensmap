export const categories = ["Line", "Point"] as const;
export type Category = (typeof categories)[number];
export type XY = [number, number];
export type Geometry = {
  type: "polyline" | "point";
  points: XY[];
  radius?: number;
};
export type Motion = "glass" | "sensor" | "ambiguous" | "unknown" | "manual";
export type LinePattern = "chain" | "spot";
export type OpticalArtifact = "edge" | "band" | "reflection";
export type Evidence = {
  optics?: { reason: OpticalArtifact | null };
  line_profile?: {
    pattern: LinePattern | "ridge";
    aspect: number;
    valleys: number;
  };
  confidence?: number;
  motion_links?: {
    id: string;
    frame: string;
    space: "glass" | "sensor";
    angle: number;
    distance: number;
  }[];
  frame: string;
  area_px?: number;
  native_support?: {
    contrast: number;
    noise: number;
    neighbor: number;
    supported: boolean;
  } | null;
  geometry: Geometry;
  score: number | null;
};
export type Defect = {
  optical_artifact?: OpticalArtifact;
  line_pattern?: LinePattern;
  keep_line?: boolean;
  line_group?: string;
  // View only. Stored objects remain individually editable.
  fragments?: Defect[];
  motion?: Motion;
  id: string;
  category: Category;
  geometry: Geometry;
  confidence: number | null;
  score: number | null;
  evidence: Evidence[];
  source: "automatic" | "manual";
};
export type Override = {
  cx?: number;
  cy?: number;
  radius?: number;
  rotation?: number;
  marker1?: XY;
  marker2?: XY;
  excluded?: boolean;
};
export type Settings = {
  line_low_ratio: number;
  line_threshold: number;
  point_threshold: number;
  orange_color: string;
  blue_color: string;
  orange_angle: number;
  blue_angle: number;
  marker_hue_tolerance: number;
  radius_ratio: number;
  glare_threshold: number;
  min_signal: number;
  video_frames: number;
  video_marker: string;
  video_marker_count: number;
  photo_marker_count: number;
  video_secondary_angle: number;
  video_secondary_sample: string;
  filter_point_noise: boolean;
  colors: Record<Category, string>;
  overrides: Record<string, Override>;
};
export const defaults: Settings = {
  line_low_ratio: 0.8,
  line_threshold: 5,
  point_threshold: 6,
  orange_color: "#e84032",
  blue_color: "#329cb9",
  orange_angle: 0,
  blue_angle: 180,
  marker_hue_tolerance: 30,
  radius_ratio: 0.72,
  glare_threshold: 205,
  min_signal: 0,
  video_frames: 40,
  video_marker: "",
  video_marker_count: 1,
  photo_marker_count: 2,
  video_secondary_angle: 180,
  video_secondary_sample: "",
  filter_point_noise: true,
  overrides: {},
  colors: {
    Line: "#ffb545",
    Point: "#22d3ee",
  },
};
export type Frame = {
  index?: number;
  seconds?: number;
  marker_source?: "manual" | "tracked" | "interpolated" | "missing";
  id: string;
  name: string;
  images: Record<string, string>;
  quality: string;
  error?: string;
  cx?: number;
  cy?: number;
  radius?: number;
  rotation?: number | null;
  width?: number;
  height?: number;
  matrix?: number[][] | null;
  ellipse?: { axes: XY; angle: number } | null;
  markers?: (XY | null)[];
  marker_sources?: ("tracked" | "manual" | "interpolated" | "missing")[];
  marker_disagreement?: number | null;
  candidate_count: number;
  usable_fraction?: number;
  exposure?: {
    black_fraction: number;
    near_clip_fraction: number;
    glare_fraction: number;
  };
  boundary_source?: string;
  perspective?: string;
};
export type Result = {
  video?: import("./VideoReview").VideoData;
  version: number;
  reference_frame?: string;
  coordinate_system: { viewBox: number[]; center: number[]; radius: number };
  frames: Frame[];
  objects: Defect[];
  images: Record<string, string>;
  settings: Settings;
  counts: Record<Category, number>;
  usable_area_fraction: number;
  warnings: string[];
};
export const labels: Record<Category, string> = {
  Line: "Линии",
  Point: "Точки",
};
export const stages: Record<string, string> = {
  summary: "Итог на фото",
  original: "Кадр",
  boundary: "Граница и метки",
  edges: "Границы",
  aligned: "Выровненный",
  normalized: "Нормализация",
  glare: "Маска бликов",
  usable: "Зона анализа кадра",
  lines: "Отклик линий",
  points: "Отклик точек",
  broad: "Широкие особенности",
  line_candidates: "Связные линии",
  candidates: "Кандидаты кадра",
  combined: "Сводный",
  coverage: "Покрытие кадров",
  usable_coverage: "Зона анализа серии",
  map: "Карта",
  reference: "Сравнение · карта из проекта",
};
