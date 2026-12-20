export const categories = [
  "Scratch",
  "Micro-scratch",
  "Point",
  "Contamination",
  "Uncertain",
] as const;
export type Category = (typeof categories)[number];
export type XY = [number, number];
export type Geometry = {
  type: "polyline" | "point";
  points: XY[];
  radius?: number;
};
export type Evidence = {
  frame: string;
  geometry: Geometry;
  score: number | null;
};
export type Defect = {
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
  excluded?: boolean;
};
export type Settings = {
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
  colors: Record<Category, string>;
  overrides: Record<string, Override>;
};
export const defaults: Settings = {
  line_threshold: 5,
  point_threshold: 6,
  orange_color: "#e84032",
  blue_color: "#329cb9",
  orange_angle: 0,
  blue_angle: 180,
  marker_hue_tolerance: 30,
  radius_ratio: 0.72,
  glare_threshold: 205,
  min_signal: 2,
  overrides: {},
  colors: {
    Scratch: "#ef4444",
    "Micro-scratch": "#f59e0b",
    Point: "#22d3ee",
    Contamination: "#a855f7",
    Uncertain: "#9ca3af",
  },
};
export type Frame = {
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
  markers?: (XY | null)[];
  marker_disagreement?: number | null;
  candidate_count: number;
  usable_fraction?: number;
  boundary_source?: string;
  perspective?: string;
};
export type Result = {
  version: number;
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
  Scratch: "Царапины",
  "Micro-scratch": "Микроцарапины",
  Point: "Точки",
  Contamination: "Загрязнения",
  Uncertain: "Неоднозначные",
};
export const stages: Record<string, string> = {
  original: "Оригинал",
  boundary: "Граница и метки",
  edges: "Границы",
  aligned: "Совмещённый",
  normalized: "Нормализация",
  glare: "Маска бликов",
  usable: "Доступная область",
  lines: "Отклик линий",
  points: "Отклик точек",
  broad: "Широкие особенности",
  line_candidates: "Порог линий",
  candidates: "Кандидаты кадра",
  combined: "Объединённый",
  coverage: "Покрытие кадров",
  usable_coverage: "Доступное покрытие",
  map: "Карта",
  reference: "Эталонная карта",
};
