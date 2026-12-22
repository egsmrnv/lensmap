import test from "node:test";
import assert from "node:assert/strict";
import {
  projectOnto,
  removeMarks,
  hitMarks,
  groupLines,
  filterLines,
  markColor,
  splitLines,
} from "../src/annotations.ts";

const point = (x, y) => ({ type: "point", points: [[x, y]], radius: 2 });
const observation = (frame, geometry, confidence = 0.7, motion_links = []) => ({
  frame,
  geometry,
  score: 6,
  confidence,
  motion_links,
});
const mark = (id, evidence, motion = "unknown") => ({
  id,
  evidence,
  motion,
  category: "Point",
  geometry: evidence[0].geometry,
  confidence: evidence[0].confidence,
  score: 6,
  source: "automatic",
});

test("reference uses local observation and transfers other features once", () => {
  const points = [
    mark("one", [observation("a", point(2, 4)), observation("b", point(3, 5))]),
    mark("two", [observation("a", point(50, 8))]),
  ];
  assert.deepEqual(
    projectOnto(points, "b").map((o) => o.geometry),
    [point(3, 5), point(50, 8)],
  );
  assert.deepEqual(points[0].geometry, point(2, 4));
});

test("a local erasure leaves the surviving observation and removes both kinds of stale links", () => {
  const a = observation("a", point(3, 4), 0.8, [
    { space: "glass", frame: "b", id: "1" },
    { space: "sensor", frame: "b", id: "2" },
  ]);
  const b = observation("b", point(4, 5), 0.4, [
    { space: "glass", frame: "a", id: "1" },
  ]);
  const c = observation("b", point(20, 40), 0.6, [
    { space: "sensor", frame: "a", id: "1" },
  ]);
  const all = [mark("1", [a, b], "ambiguous"), mark("2", [c], "sensor")];
  const after = removeMarks(all, new Set(["1"]), "a");
  assert.deepEqual(
    after.map((o) => o.motion),
    ["unknown", "unknown"],
  );
  assert.equal(after[0].confidence, 0.4);
  assert.deepEqual(after[0].geometry, b.geometry);
  assert.equal(all[0].evidence.length, 2);
  assert.equal(c.motion_links.length, 1);
  assert.deepEqual(removeMarks(all, new Set(["1"])), [after[1]]);
});

test("a tap erases only the nearest mark, a stroke hits points and crossed lines", () => {
  const items = [
    mark("one", [observation("a", point(1, 5))]),
    mark("two", [observation("a", point(3, 5))]),
    {
      id: "line",
      geometry: {
        type: "polyline",
        points: [
          [20, -10],
          [20, 10],
        ],
      },
    },
  ];
  assert.deepEqual([...hitMarks(items, [3, 5], [3, 5], 7)], ["two"]);
  assert.deepEqual([...hitMarks(items, [19, 0], [19, 0], 7)], ["line"]);
  assert.deepEqual(
    [...hitMarks(items, [0, 5], [40, 5], 2)],
    ["one", "two", "line"],
  );
  assert.equal(hitMarks(items, [0, 25], [45, 25], 2).size, 0);
});

test("map groups preserve two observations on one frame and split on edits", () => {
  const line = (id, start) => {
    const geometry = {
      type: "polyline",
      points: [
        [start, 20],
        [start + 10, 20],
      ],
    };
    return {
      ...mark(
        id,
        [observation("a", geometry), observation("b", geometry)],
        "glass",
      ),
      category: "Line",
      line_group: "main",
    };
  };
  const raw = [line("tip", 10), line("main", 25)];
  const grouped = groupLines(projectOnto(raw, "a"));
  assert.equal(grouped.length, 1);
  assert.equal(grouped[0].id, "main");
  assert.equal(grouped[0].evidence.length, 4);
  assert.deepEqual(
    grouped[0].fragments.map((o) => o.id),
    ["tip", "main"],
  );
  assert.equal(groupLines(splitLines(raw, new Set(["main"]))).length, 2);
  const after = removeMarks(raw, new Set(["tip"]), "a");
  assert.equal(groupLines(after).length, 2);
  assert.equal(after[0].evidence.length, 1);
  assert.equal(after[1].evidence.length, 2);
  assert.equal(groupLines(raw).length, 1);
});

test("removing a spot observation updates the majority without changing the original", () => {
  const line = {
    ...mark(
      "spot",
      ["a", "b", "c"].map((frame, i) => ({
        ...observation(frame, {
          type: "polyline",
          points: [
            [10, 20],
            [22, 20],
          ],
        }),
        line_profile: { pattern: i === 2 ? "ridge" : "spot" },
      })),
    ),
    category: "Line",
    line_pattern: "spot",
  };
  assert.equal(
    removeMarks([line], new Set(["spot"]), "a")[0].line_pattern,
    undefined,
  );
  assert.equal(line.line_pattern, "spot");
});

test("optical review is independent of spots, preserves overrides and drops stale decisions", () => {
  const obs = ["a", "b", "c"].map((frame, i) => ({
    ...observation(frame, point(1, 2), 0.8, [
      { space: "glass", frame: i ? "a" : "b", id: "arc" },
    ]),
    optics: { reason: i === 2 ? null : "edge" },
    line_profile: { pattern: "ridge" },
  }));
  const arc = {
    ...mark("arc", obs, "glass"),
    category: "Line",
    optical_artifact: "edge",
  };
  const restored = { ...arc, id: "restored", keep_line: true };
  const spot = { id: "spot", line_pattern: "spot" };
  const objects = [arc, restored, spot];
  assert.equal(markColor(arc, { Line: "orange" }), "#df98ff");
  assert.equal(markColor(restored, { Line: "orange" }), "orange");
  assert.deepEqual(filterLines(objects, false, false), [restored]);
  assert.deepEqual(filterLines(objects, true, false), [restored, spot]);
  assert.deepEqual(filterLines(objects, false, true), [arc, restored]);
  assert.equal(
    removeMarks([arc], new Set(["arc"]), "b")[0].optical_artifact,
    undefined,
  );
  assert.equal(
    removeMarks([arc], new Set(["arc"]), "c")[0].optical_artifact,
    "edge",
  );
  assert.equal(arc.optical_artifact, "edge");
});
