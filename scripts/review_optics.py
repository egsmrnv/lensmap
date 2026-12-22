"""Visual regression report for three MOV runs. The detector never reads these controls."""

import argparse
import base64
import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np

from lensmap.line_review import line_groups, map_candidates
from lensmap.settings import Settings

# Visible linear traces, not an exhaustive truth set or proof of surface damage.
CONTROLS = {
    "sigmaart-14": [],
    "sigmaart-24": [
        "D-76a4c0b4e8e451", "D-6963d916441c15", "D-5b714458b40c64",
        "D-0d0ddd7b19825a", "D-f63061fa74b49c", "D-6f1d752373962d",
    ],
    "sonyg2-1635": [
        "D-2d803b23ff8563", "D-4ce4616f33883e", "D-4f7e4a40f8d5cf",
        "D-1c8243056d32ad", "D-1340ca42d4b94c",
    ],
}
LABELS = {
    "edge": "Граница кольца",
    "band": "Слабый штрих на светлом кольце",
    "reflection": "Вероятное отражение метки",
}
HEADER = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>LensMap · Проверка оптических контуров</title>
<style>
body{background:#101519;color:#cad7dd;font:16px/1.5 system-ui;max-width:1280px;margin:auto;padding:2vw}
header{position:sticky;top:0;background:#101519fa;padding:1em 0;border-bottom:1px solid #395361}
a,h2{color:#85e4d7}a,label{margin-right:1em}h2,article{scroll-margin-top:8em}
section{border-top:1px solid #345;padding:14px 0}div{display:flex;flex-wrap:wrap;gap:8px}
figure{margin:0;width:min(44vw,245px)}figcaption,small{font-size:14px;color:#b2c6d4}
svg{display:block;width:100%}line{stroke:#df98ff;stroke-width:1.8}
.control line{stroke:#ffb545}body.clean line,body.hidden .control,body.kept .removed{display:none}
</style><h1>LensMap · Проверка оптических контуров</h1>
<p>Сиреневый штрих скрыт фильтром. Оранжевым отмечены контрольные следы для сравнения версий.
Это выборка видимых линий, происхождение которых требует проверки. Номер кадра открывает оригинал рядом с отчётом.</p>
<header><label><input type="checkbox" checked onchange="document.body.classList.toggle('clean',!this.checked)">Линии</label>
<select aria-label="Выбор участков" onchange="document.body.className=(document.querySelector('input').checked?'':'clean ')+this.value">
<option value="hidden">Только скрытые</option><option value="kept">Контрольные</option><option value="">Все</option></select>
<script>document.body.className="hidden"</script>"""


def verify(data, old):
    # Older one-marker baselines do not record the per-marker status.
    if Settings(**data["settings"]) != Settings(**old["settings"]):
        raise ValueError("Изменились настройки")
    for frame, previous in zip(data["frames"], old["frames"], strict=True):
        current = frame.copy()
        if "marker_sources" not in previous:
            current.pop("marker_sources", None)
        if "marker_disagreement" not in previous and current.get("marker_disagreement") is None:
            current.pop("marker_disagreement", None)
        if current != previous:
            raise ValueError(f"Изменилась привязка кадра {frame['id']}")
    for key in ("counts", "usable_area_fraction"):
        if data[key] != old[key]:
            raise ValueError(f"Изменилось поле {key}")
    for new, before in zip(data["objects"], old["objects"], strict=True):
        obj = new.copy()
        obj.pop("optical_artifact", None)
        obj["evidence"] = [e.copy() for e in new["evidence"]]
        for e in obj["evidence"]:
            e.pop("optics", None)
        if obj != before:
            raise ValueError(f"Изменился исходный объект {obj['id']}")


def crop(image, frame, name, item, reason):
    points = np.array(item["geometry"]["points"]) * 1.6
    center = points.mean(axis=0)
    scale = 300 / max(240, np.ptp(points, axis=0).max() + 160)
    matrix = np.array(frame["matrix"]) * scale
    matrix[:, 2] += 150 - center * scale
    tile = cv2.warpAffine(image, matrix, (300, 300), flags=cv2.INTER_CUBIC)
    src = base64.b64encode(cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 96])[1]).decode()
    (x, y), (u, v) = (points - center) * scale + 150
    url = escape(name + "/" + frame["images"]["original"])
    note = ""
    if reason:
        note = " · есть признак" if item.get("optics", {}).get("reason") == reason else " · без подтверждения"
    return f"""<figure><svg viewBox="0 0 300 300"><image width="300" height="300" href="data:image/jpeg;base64,{src}"/>
    <line x1="{x}" y1="{y}" x2="{u}" y2="{v}"/></svg>
    <figcaption><a target="_blank" href="{url}">№{frame['index']}</a>{frame['rotation']:.1f}°{note}</figcaption></figure>"""


def report(directory, name, baseline):
    root = directory / name
    data = json.loads((root / "analysis.json").read_text())
    if "marker_rgb" not in data["video"]:
        raise ValueError(f"{name} · нужен расчёт с проверкой оптических контуров")
    if baseline:
        verify(data, json.loads((baseline / name / "analysis.json").read_text()))
    controls = set(CONTROLS[name])
    if name == "sigmaart-14":
        with (Path(__file__).resolve().parents[1] / "docs/sigma14-review.csv").open(encoding="utf8") as stream:
            controls = {r["id"] for r in csv.DictReader(stream) if r["label"] == "След" or r["number"] in ("1","2","3")}
    lines = [o for o in data["objects"] if o["category"] == "Line" and o["motion"] == "glass"]
    lines.sort(key=lambda o: np.linalg.norm(np.mean(o["geometry"]["points"], axis=0) - 500))
    visible = map_candidates(lines, automatic_only=True)
    missing = controls - {o["id"] for o in visible}
    if missing:
        raise ValueError(f"{name} · отсутствуют контрольные отрезки {sorted(missing)}")
    removed = [o for o in lines if o.get("optical_artifact")]
    checks = [o for o in lines if o["id"] in controls]
    count = len(line_groups(visible))
    title = (f"{name} · {count + len(removed)} → {count} линий · скрыто {len(removed)}"
             f" · сохранены контрольные отрезки {len(checks)}/{len(controls)}")
    print(title)
    content = [f'<article id="{name}"><h2>{title}</h2>']
    jobs, images = defaultdict(list), defaultdict(list)
    for obj in removed + checks:
        for evidence in obj["evidence"]:
            jobs[evidence["frame"]].append((obj, evidence))
    for frame in data["frames"]:
        if frame["id"] not in jobs:
            continue
        image = cv2.imread(str(root / frame["images"]["original"]))
        for obj, evidence in jobs[frame["id"]]:
            images[obj["id"]].append(crop(image, frame, name, evidence, obj.get("optical_artifact")))
    for obj in removed + checks:
        kind = "removed" if obj in removed else "control"
        label = LABELS.get(obj.get("optical_artifact"), "Контрольный отрезок")
        key = escape(obj["id"])
        content.append(f"""<section class="{kind}"><b>№{lines.index(obj)+1} · {label}</b>
        <small>{key} · наблюдений {len(images[obj['id']])}</small>
        <div>{"".join(images[obj['id']])}</div></section>""")
    return "".join(content) + "</article>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    parts = [HEADER, *(f' <a href="#{n}">{n}</a>' for n in CONTROLS), "</header>"]
    parts.extend(report(args.directory, n, args.baseline) for n in CONTROLS)
    (args.directory / "review.html").write_text("".join(parts) + "</html>", encoding="utf8")
