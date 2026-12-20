import { useEffect, useState } from "react";
import type { Defect, Settings } from "./types";

type Preview = { key: string; objects?: Defect[]; error?: string };

export function usePreview(
  jobId: string,
  frameId: string,
  settings: Settings,
  enabled: boolean,
) {
  const payload = JSON.stringify(settings);
  const key = enabled ? JSON.stringify([jobId, frameId, payload]) : "";
  const [response, setResponse] = useState<Preview>();
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      const body = new FormData();
      body.set("frame_id", frameId);
      body.set("settings", payload);
      try {
        const res = await fetch("/api/runs/" + jobId + "/preview", {
          method: "POST",
          body,
          signal: controller.signal,
        });
        if (!res.ok)
          throw new Error(
            res.status === 404
              ? "Сервер не поддерживает предпросмотр. Откройте новую версию."
              : "Ошибка предпросмотра. Пересчитайте серию.",
          );
        const { objects } = await res.json();
        if (!controller.signal.aborted) setResponse({ key, objects });
      } catch (error) {
        if (!controller.signal.aborted)
          setResponse({ key, error: (error as Error).message });
      }
    }, 350);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [key, jobId, frameId, payload]);
  return enabled && response?.key === key ? response : undefined;
}
