"""Export category groups and original evidence coordinates."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

from .settings import CATEGORIES
from .line_review import line_groups


def save_exports(result, directory, *, map_objects=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if map_objects is None:
        map_objects = result["objects"]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1000", height="1000", viewBox="0 0 1000 1000")
    image = Image.new("RGBA", (2000, 2000))
    draw = ImageDraw.Draw(image)
    for category in CATEGORIES:
        color = result["settings"]["colors"][category]
        group = ET.SubElement(svg, "g", id=category.lower(), fill="none", stroke=color, **{"stroke-width": "1.5", "stroke-linecap": "round", "stroke-linejoin": "round"})
        groups = line_groups(map_objects) if category == "Line" else {}
        drawn = set()
        for obj in map_objects:
            if obj["category"] != category:
                continue
            geom = obj["geometry"]
            coords = geom["points"]
            if geom["type"] == "point":
                x, y = coords[0]
                r = max(1.5, geom["radius"])
                ET.SubElement(group, "circle", id=obj["id"], cx=str(x), cy=str(y), r=str(r), fill=color, stroke="none")
                draw.ellipse(((x-r)*2, (y-r)*2, (x+r)*2, (y+r)*2), fill=color)
            else:
                key = obj.get("line_group", obj["id"])
                if key not in drawn:
                    members = groups[key]
                    if len(members) > 1:
                        paths = ["M" + " L".join(f"{x},{y}" for x,y in part["geometry"]["points"])
                                 for part in members]
                        ET.SubElement(group, "path", id=key, d=" ".join(paths))
                    else:
                        ET.SubElement(group, "polyline", id=obj["id"], points=" ".join(f"{x},{y}" for x, y in coords))
                    drawn.add(key)
                draw.line([(x*2, y*2) for x, y in coords], fill=color, width=3, joint="curve")
    ET.ElementTree(svg).write(directory / "map.svg", encoding="utf-8", xml_declaration=True)
    image.save(directory / "map.png")
