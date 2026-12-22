"""Single-process HTTP interface for local processing and artifacts."""
import json
import os
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .detection import detect, merge
from .pipeline import EXTENSIONS, inspect
from .settings import Settings
from .tracking import VIDEO_EXTENSIONS
from .video import inspect_video, features

ROOT = Path(__file__).resolve().parent.parent
_session = tempfile.TemporaryDirectory(prefix="lensmap-")
RUNS = Path(_session.name)
app = FastAPI(title="LensMap")
executor = ThreadPoolExecutor(max_workers=1)
lock = Lock()
jobs = {}


def samples():
    folder = Path(os.getenv("LENSMAP_VIDEO_DIR") or ROOT / "samples/video")
    if not folder.is_dir():
        return {}
    return {
        p.name: p for p in sorted(folder.iterdir())
        if not p.name.startswith(".") and not p.is_symlink() and p.is_file()
        and p.suffix.lower() in VIDEO_EXTENSIONS
    }


def parse_settings(raw):
    try:
        return Settings(**json.loads(raw))
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def run_path(job_id):
    if not (len(job_id) == 32 and all(c in "0123456789abcdef" for c in job_id)):
        raise HTTPException(404, "Unknown inspection")
    path = RUNS / job_id
    if not path.is_dir():
        raise HTTPException(404, "Unknown inspection")
    return path


def create_job(paths, settings, title, reference=None):
    job_id = uuid.uuid4().hex
    directory = RUNS / job_id
    input_dir = directory / "input"
    input_dir.mkdir(parents=True)
    for path in paths:
        shutil.copy2(path, input_dir / path.name)
    (directory / "title.txt").write_text(title, encoding="utf-8")
    if reference and reference.is_file():
        shutil.copy2(reference, directory / "reference.png")
    with lock:
        jobs[job_id] = {"state": "queued", "done": 0, "total": len(paths), "name": title}

    def update(index, total, filename):
        with lock:
            jobs[job_id].update(state="running", done=index, total=total, filename=filename)

    def work():
        try:
            inputs = sorted(input_dir.iterdir())
            if inputs[0].suffix.lower() in VIDEO_EXTENSIONS:
                result = inspect_video(inputs[0], directory / "artifacts", settings, update)
            else:
                result = inspect(inputs, directory / "artifacts", settings, update)
            if (directory / "reference.png").is_file():
                from .export import save_exports
                shutil.copy2(directory / "reference.png", directory / "artifacts" / "reference.png")
                result["images"]["reference"] = "reference.png"
                save_exports(result, directory / "artifacts")
            with lock:
                jobs[job_id].update(state="complete", done=jobs[job_id]["total"])
        except Exception as exc:
            with lock:
                jobs[job_id].update(state="failed", error=str(exc))

    executor.submit(work)
    return {"id": job_id}


@app.get("/api/samples")
def get_samples():
    titles = {"sigmaart-14": "Sigma Art 14 mm", "sigmaart-24": "Sigma Art 24 mm",
              "sonyg2-1635": "Sony G II 16–35 mm"}
    return [{"name": name, "title": titles.get(path.stem.lower(), path.stem),
             "format": path.suffix[1:].upper()} for name, path in samples().items()]


@app.delete("/api/runs/{job_id}")
def discard(job_id: str):
    directory = run_path(job_id)
    with lock:
        if jobs.get(job_id, {}).get("state") not in ("complete", "failed"):
            raise HTTPException(409, "Inspection in progress")
        jobs.pop(job_id)
    shutil.rmtree(directory)
    return {"discarded": True}


@app.post("/api/sample")
def analyze_sample(name: str = Form(...), settings: str = Form("{}")):
    video = samples().get(name)
    if not video:
        raise HTTPException(404, "Видео отсутствует в каталоге эталонных серий")
    return create_job([video], parse_settings(settings), name)


@app.post("/api/upload")
def upload(files: list[UploadFile], settings: str = Form("{}")):
    parsed = parse_settings(settings)
    if not files:
        raise HTTPException(422, "Select at least one photograph")
    with tempfile.TemporaryDirectory() as temp:
        paths = []
        for file in files:
            name = Path(file.filename or "").name
            suffix = Path(name).suffix.lower()
            if suffix in VIDEO_EXTENSIONS and len(files) != 1:
                raise HTTPException(422, "Выберите один ролик или серию фотографий")
            if suffix not in EXTENSIONS | VIDEO_EXTENSIONS or name in {p.name for p in paths}:
                raise HTTPException(422, f"Unsupported or duplicated filename: {name}")
            path = Path(temp) / name
            with path.open("wb") as target:
                shutil.copyfileobj(file.file, target)
            paths.append(path)
        return create_job(paths, parsed, paths[0].stem if len(paths) == 1 else f"{paths[0].stem} · {len(paths)} фото")


@app.post("/api/runs/{job_id}/preview")
def preview(job_id: str, frame_id: str = Form(...), settings: str = Form(...)):
    """Re-evaluate thresholds on one registered frame without replacing the run."""
    directory = run_path(job_id) / "artifacts"
    result = json.loads((directory / "analysis.json").read_text(encoding="utf-8"))
    frame = next((f for f in result["frames"] if f["id"] == frame_id), None)
    if not frame or not frame.get("matrix"):
        raise HTTPException(422, "Для предпросмотра нужен совмещённый кадр")
    parsed = parse_settings(settings)
    allowed = {"line_threshold", "line_low_ratio", "point_threshold", "filter_point_noise", "colors"}
    if any(value != result["settings"][key] for key, value in parsed.to_dict().items() if key not in allowed):
        raise HTTPException(422, "Для новой геометрии или освещения пересчитайте серию")
    images = frame["images"]
    if "video" in result:
        source = cv2.cvtColor(cv2.imread(str(directory / images["original"])), cv2.COLOR_BGR2RGB)
        return {"objects": merge(features(source, frame, parsed, result["video"].get("marker_rgb"))[0])}
    rgb = cv2.cvtColor(cv2.imread(str(directory / images["aligned"])), cv2.COLOR_BGR2RGB)
    # Thresholds do not change the usable mask. Reuse it to exclude uncovered edges.
    coverage = cv2.imread(str(directory / images["usable"]), cv2.IMREAD_GRAYSCALE) > 0
    source = cv2.cvtColor(cv2.imread(str(directory / images["original"])), cv2.COLOR_BGR2RGB)
    candidates, _, _ = detect(rgb, coverage, parsed, frame_id, frame["quality"],
                              source=source, matrix=frame["matrix"])
    return {"objects": merge(candidates)}


@app.post("/api/runs/{job_id}/reanalyze")
def reanalyze(job_id: str, settings: str = Form(...)):
    directory = run_path(job_id)
    return create_job(list((directory / "input").iterdir()), parse_settings(settings), (directory / "title.txt").read_text(), directory / "reference.png")


@app.get("/api/runs/{job_id}")
def status(job_id: str):
    path = run_path(job_id)
    with lock:
        if job_id in jobs:
            return jobs[job_id].copy()
    if (path / "artifacts" / "analysis.json").is_file():
        return {"state": "complete", "name": (path / "title.txt").read_text()}
    return {"state": "failed", "error": "Analysis was interrupted"}


@app.get("/api/runs/{job_id}/result")
def result(job_id: str):
    path = run_path(job_id) / "artifacts" / "analysis.json"
    if not path.is_file():
        raise HTTPException(404, "Analysis not complete")
    return FileResponse(path, media_type="application/json")


@app.get("/api/runs/{job_id}/artifact/{relative:path}")
def artifact(job_id: str, relative: str):
    base = run_path(job_id) / "artifacts"
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise HTTPException(404, "Artifact missing")
    return FileResponse(path)


DIST = ROOT / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
