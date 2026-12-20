import { useLayoutEffect, useRef, useState } from "react";
import type { XY } from "./types";

type Props = {
  src: string;
  pan: XY;
  zoom: number;
  brightness: number;
  contrast: number;
};

// Apply display adjustments only to the visible raster, never to the SVG evidence.
export function PhotoLayer({ src, pan, zoom, brightness, contrast }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [photo, setPhoto] = useState<HTMLImageElement>();
  const [failed, setFailed] = useState(false);
  useLayoutEffect(() => {
    const image = new Image();
    image.onload = () => setPhoto(image);
    image.onerror = () => setFailed(true);
    image.src = src;
    return () => {
      image.onload = null;
      image.onerror = null;
    };
  }, [src]);
  useLayoutEffect(() => {
    const canvas = ref.current;
    if (!canvas || !photo) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const draw = () => {
      const ratio = window.devicePixelRatio || 1;
      const w = Math.round(canvas.clientWidth * ratio);
      const h = Math.round(canvas.clientHeight * ratio);
      if (!w || !h) return;
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      ctx.clearRect(0, 0, w, h);
      // Same xMidYMid meet projection as the SVG viewBox, including letterboxing.
      const side = Math.min(w, h) * zoom;
      const scale = side / Math.max(photo.naturalWidth, photo.naturalHeight);
      const dw = photo.naturalWidth * scale,
        dh = photo.naturalHeight * scale;
      ctx.drawImage(
        photo,
        (w - dw) / 2 + ((500 - pan[0]) * side) / 1000,
        (h - dh) / 2 + ((500 - pan[1]) * side) / 1000,
        dw,
        dh,
      );
      if (brightness === 100 && contrast === 100) return;
      // Lift shadows with gamma. A low pivot keeps dark-field detail visible.
      const lut = Uint8ClampedArray.from({ length: 256 }, (_, v) => {
        const light = 255 * Math.pow(v / 255, 100 / brightness);
        return ((light - 64) * contrast) / 100 + 64;
      });
      const pixels = ctx.getImageData(0, 0, w, h);
      const data = pixels.data;
      for (let i = 0; i < data.length; i += 4) {
        data[i] = lut[data[i]];
        data[i + 1] = lut[data[i + 1]];
        data[i + 2] = lut[data[i + 2]];
      }
      ctx.putImageData(pixels, 0, 0);
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    draw();
    return () => observer.disconnect();
  }, [photo, pan, zoom, brightness, contrast]);
  return failed ? (
    <span role="alert">Не удалось загрузить снимок</span>
  ) : (
    <canvas ref={ref} className="photo-layer" aria-hidden="true" />
  );
}
