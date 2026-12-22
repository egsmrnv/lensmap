"""Rebuild the visual audit of the original Sigma 14 run. Never used by the detector."""

import argparse
import base64
import csv
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np

LABELS = {
    "След": "Виден отдельный линейный след. Происхождение и глубина неизвестны.",
    "Повтор": "Похож на повтор той же детали со сдвигом при совмещении.",
    "Фрагмент": "Вероятное продолжение или часть более длинного следа.",
    "Контур": "Рядом с дугой оправы или внутреннего кольца, повторяет часть контура.",
    "Засветка": "Вероятное отражение или полоса света. Тонкая граница на фоне засветки.",
    "Пятно": "Утолщение или ряд светлых точек. Непрерывную царапину различить трудно.",
    "Спорно": "Данных для выбора между короткой линией, пятном и отражением мало.",
}

HEADER = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sigma Art 14 · Разбор линий</title>
<style>
body{background:#101519;color:#cedae0;font:16px/1.5 system-ui;margin:auto;max-width:1240px;padding:2vw}
h1,h2{color:white;margin:0}small,figcaption{color:#adbfc9}header{background:#101519f5;position:sticky;top:0;padding:12px 0}
section{border-top:1px solid #345;padding:20px 0;scroll-margin-top:210px}
aside{color:#90e5df;background:#162a2e;padding:10px 16px;border-radius:6px;margin:6px 0}
section[data-decision=hidden] aside{color:#ffcb8f;background:#2e241b}
@media(max-width:680px){header{position:static}section{scroll-margin-top:10px}}
section:target{background:#192c35}button{background:#23313c;color:white;border:1px solid #455965;padding:7px 10px;border-radius:6px;margin:2px;cursor:pointer}
button.active,a{color:#7ce5da}button.active{border-color:#7ce5da}div{display:flex;flex-wrap:wrap;gap:8px}figure{width:min(44vw,225px);margin:0}
svg{width:100%;display:block}line{stroke:#ffb545;stroke-width:1.4}body.clean line,body.clean text{display:none}article{max-width:950px;margin:20px auto}article svg{width:48%}article line{stroke-width:2.2}article text{font-size:15px;fill:white;paint-order:stroke;stroke:black;stroke-width:3px}
</style>
<h1>Sigma Art 14 · Разбор 131 линии</h1>
<p>519 наблюдений в 42 кадрах. Предварительная оценка по внешнему виду. Для независимой разметки откройте чистые кадры в reference.html до просмотра этого разбора.</p>
<p>Номера идут от центра к краю карты. Для связанных записей выбран общий участок. Все фрагменты повёрнуты по метке. Номер под снимком открывает оригинал рядом с отчётом.</p>
<header><button class="active" onclick="filterRows(this,'')">Все · 131</button>"""
FOOTER = """<script>
function filterRows(btn,k){
document.querySelector('article').hidden=!!k
document.querySelectorAll('section').forEach(s=>s.hidden=!!k&&k!==s.dataset.label&&k!==s.dataset.decision)
document.querySelectorAll('button').forEach(b=>b.classList.toggle('active',b===btn))
}
document.querySelectorAll('a[href^="#"]').forEach(a=>a.onclick=()=>filterRows(document.querySelector('button'),''))
</script></html>"""


def example(image, frame, observations):
    """Show both neighbouring diagonals at the same scale, without bridging gaps."""
    matrix = np.array(frame["matrix"]) * 2
    matrix[:, 2] -= [2 * 600, 2 * 820]
    crop = cv2.warpAffine(image, matrix, (550, 440), flags=cv2.INTER_CUBIC)
    src = base64.b64encode(cv2.imencode(".png", crop)[1]).decode()
    svg = f'<svg viewBox="0 0 550 440"><image width="550" height="440" href="data:image/png;base64,{src}"/>'
    marks = []
    for n, _, points in observations:
        if n not in ["2", "3", "7", "10"]:
            continue
        (x, y), (u, v) = (points - [600, 820]) * 2
        marks.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}"/><text x="{(x + u) / 2 + 10}" y="{(y + v) / 2 + 18}">{n}</text>'
        )
    return f"""<article><h2>Кадр 28 · две диагонали</h2><p>Слева чистое изображение. Справа №2, 3 и 7 лежат вдоль одного следа, №10 проходит рядом. Сравните с №1 в конце оборота.</p>
    <div>{svg}</svg>{svg}{"".join(marks)}</svg></div></article>"""


def build(root):
    data = json.loads((root / "analysis.json").read_text())
    with (Path(__file__).resolve().parents[1] / "docs/sigma14-review.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    objects = {o["id"]: o for o in data["objects"] if o["category"] == "Line" and o["motion"] == "glass"}
    if (
        set(objects) != {row["id"] for row in rows}
        or sum(len(o["evidence"]) for o in objects.values()) != 519
    ):
        raise ValueError("Нужен контрольный расчёт Sigma 14 с исходными ID и наблюдениями")
    groups = defaultdict(list)
    shots = defaultdict(list)
    cards = defaultdict(list)
    decisions = {}
    notes = {}
    members = defaultdict(list)
    for row in rows:
        obj = objects[row["id"]]
        if obj.get("line_group"):
            members[obj["line_group"]].append(row["number"])
    for row in rows:
        number = row["number"]
        obj = objects[row["id"]]
        if "line_profile" in obj["evidence"][0]:
            if "optical_artifact" in obj:
                decisions[number] = "hidden"
                kind = obj["optical_artifact"]
                reason = {"edge":"Граница кольца", "band":"Полоса кольца", "reflection":"Отражение метки"}[kind]
                n = sum(e.get("optics", {}).get("reason") == kind for e in obj["evidence"])
                notes[number] = f"Скрыто на карте · {reason}. Признак виден в {n} из {len(obj['evidence'])} наблюдений."
            elif "line_pattern" in obj:
                decisions[number] = "hidden"
                n = sum(e["line_profile"]["pattern"] != "ridge" for e in obj["evidence"])
                reason = "Цепочка точек" if obj["line_pattern"]=="chain" else "Короткое широкое пятно"
                notes[number] = f"Скрыто на карте · {reason}. За исключение из линий — {n} из {len(obj['evidence'])} наблюдений."
            elif "line_group" in obj:
                decisions[number] = "grouped"
                parts = members[obj["line_group"]]
                links = " · ".join(f'<a href="#n{i}">№{i}</a>' for i in parts)
                notes[number] = f"Одна линия на карте · {links}. Промежутки не закрашены."
            else:
                decisions[number] = "kept"
                notes[number] = "На карте отдельной линией"
        group = row["related"] or row["number"]
        for e in objects[row["id"]]["evidence"]:
            points = np.array(e["geometry"]["points"]) * 1.6
            groups[group].extend(points)
            shots[e["frame"]].append((row["number"], group, points))
    comparison = ""
    for f in data["frames"]:
        original = f["images"]["original"]
        image = cv2.imread(str(root / original))
        if f["index"] == 28:
            comparison = example(image, f, shots[f["id"]])
        for number, group, points in shots[f["id"]]:
            bounds = np.asarray(groups[group])
            center = (bounds.min(0) + bounds.max(0)) / 2
            scale = 300 / max(145, 1.6 * np.ptp(bounds, axis=0).max())
            matrix = np.array(f["matrix"]) * scale
            matrix[:, 2] += 150 - center * scale
            crop = cv2.warpAffine(image, matrix, (300, 300), flags=cv2.INTER_CUBIC)
            src = base64.b64encode(cv2.imencode(".jpg", crop, [1, 95])[1]).decode()
            (x, y), (u, v) = (points - center) * scale + 150
            cards[
                number
            ].append(f"""<figure><svg viewBox="0 0 300 300"><image width="300" height="300" href="data:image/jpeg;base64,{src}"/><line x1="{x}" y1="{y}" x2="{u}" y2="{v}"/></svg>
            <figcaption><a target="_blank" href="{escape(original)}">Кадр {f["index"]}</a> · {f["seconds"]:.2f} с · {f["rotation"]:.1f}°</figcaption></figure>""")
    counts = Counter(r["label"] for r in rows)
    content = [HEADER]
    if decisions:
        totals = Counter(decisions.values())
        content.append(f"""<span>Итог · {totals["kept"]+len(members)} линий</span>""")
        for key, title in [("hidden","Скрытые отрезки"),("grouped","Объединённые отрезки"),("kept","Оставлены отдельно")]:
            content.append(f"""<button onclick="filterRows(this,'{key}')">{title} · {totals[key]}</button>""")
        content.append("<br><small>Предыдущая оценка по снимкам</small> ")
    for label in LABELS:
        content.append(f"""<button onclick="filterRows(this,'{label}')">{label} · {counts[label]}</button>""")
    content.append(
        """<label><input type="checkbox" checked onchange="document.body.classList.toggle('clean',!this.checked)"> Линии</label></header>"""
    )
    content.append(comparison)
    for row in rows:
        n, label = row["number"], row["label"]
        links = [r["number"] for r in rows if r["related"] == n] or (
            [row["related"]] if row["related"] else []
        )
        related = " ".join(f'<a href="#n{i}">№{i}</a>' for i in links)
        note = f"<aside>{notes[n]}</aside>" if n in notes else ""
        content.append(f"""<section data-label="{label}" data-decision="{decisions.get(n,'')}" id="n{n}"><h2>№{n} · {label} {related}</h2>{note}
        <small>{escape(row["id"])} · наблюдений {len(cards[n])}</small><p>{LABELS[label]} {escape(row["comment"])}</p>
        <div>{"".join(cards[n])}</div></section>""")
    (root / "review.html").write_text("".join(content) + FOOTER, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
