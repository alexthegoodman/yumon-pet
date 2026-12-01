// Procedural 3D Asset Gherkin IR: basic primitive/CSG compositions, transforms,
// materials, parent-child attachments, symmetry, and lighting.
//
//   node scripts/gherkin/asset_3d.mjs --out training-cache/gherkin-3d --count 10000
//   node scripts/gherkin/asset_3d.mjs --out training-cache/gherkin-3d-test --count 400 --themes test --seed 7
import { int, pick, chance, cap, sc, maybe, runGherkinGenerator } from "./lib.mjs";

const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "{pitch}",
  "h.background": "Background:",
  "t.base": "Scenario: Build the {base_part}",
  "t.attach": "Scenario: Attach the {child_part}",
  "t.array": "Scenario: Repeat {child_part} in a pattern",
  "t.detail": "Scenario: Add {detail_part}",
  "t.modifier": "Scenario: Shape the {base_part}",
  "t.material": "Scenario: Apply surface materials",
  "g.bounds": "the bounding box is {w} by {d} by {h} units",
  "g.origin": "the asset rests on the ground plane at origin",
  "g.palette": "the primary material is {mat_a} {color_a} and secondary is {mat_b} {color_b}",
  "g.light": "the scene uses {light} lighting",
  "w.build": "the {part} is created",
  "w.place": "the {part} is positioned",
  "w.finish": "the geometry is assembled",
  "t_.prim": "create a {prim} of size {sx} by {sy} by {sz}",
  "t_.move": "move it to x {x}, y {y}, z {z}",
  "t_.rot": "rotate it {deg} degrees around the {axis} axis",
  "t_.mount": "attach it to the {side} of the {parent}",
  "t_.mirror": "mirror across the {axis} axis",
  "t_.radial": "repeat {count} copies around the {axis} axis",
  "t_.bevel": "bevel edges by {bevel} units",
  "t_.hollow": "hollow the interior with wall thickness {wall}",
  "t_.shade": "assign {mat} {color} with roughness {rough}",
};

const POOLS = {
  train: {
    furniture: ["wooden desk", "cafe chair", "bookshelf", "bedside lamp", "coffee table"],
    prop: ["treasure chest", "ceramic mug", "desk monitor", "lantern post", "water bottle"],
    vehicle: ["delivery van", "hover scooter", "mine cart", "cargo boat", "toy plane"],
    instrument: ["retro radio", "arcade cabinet", "camera body", "desk clock", "speaker box"],
  },
  test: {
    furniture: ["bar stool", "nightstand"],
    prop: ["compass box", "trophy cup"],
    vehicle: ["kayak", "tractor"],
    instrument: ["synthesizer", "telescope"],
  },
};

const KINDS = ["furniture", "prop", "vehicle", "instrument"];
const PRIMS = ["box", "cylinder", "sphere", "cone", "torus", "capsule"];
const MATS = ["matte", "brushed metal", "glossy plastic", "painted wood", "frosted glass"];
const COLORS = ["oak", "charcoal", "cobalt", "amber", "ivory", "copper", "sage", "crimson"];
const LIGHTS = ["three-point studio", "soft daylight", "warm rim"];
const PARTS = ["frame", "body", "base", "handle", "cap", "rim", "stand", "panel", "knob", "leg"];

await runGherkinGenerator({
  title: "Procedural 3D Asset Gherkin IR",
  repo: "procedural-3d",
  defaultOut: "training-cache/gherkin-3d",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature(kind, pool) {
    const asset = pick(pool[kind]);
    const base_part = pick(["body", "frame", "base"]);
    const child_part = pick(["handle", "leg", "panel", "stand"]);
    const detail_part = pick(["knob", "rim", "cap"]);
    const s = {
      name: cap(asset),
      pitch: `A basic 3D ${kind} composition of a ${asset}`,
      w: pick([1, 2, 4]),
      d: pick([1, 2, 4]),
      h: pick([1, 2, 3]),
      mat_a: pick(MATS),
      color_a: pick(COLORS),
      mat_b: pick(MATS),
      color_b: pick(COLORS),
      light: pick(LIGHTS),
      base_part,
      child_part,
      detail_part,
      parent: base_part,
      prim: pick(PRIMS),
      sx: pick(["0.4", "0.8", "1.2", "1.8"]),
      sy: pick(["0.2", "0.6", "1.0", "1.5"]),
      sz: pick(["0.4", "0.8", "1.2"]),
      x: pick(["0", "0.4", "-0.4"]),
      y: pick(["0.2", "0.5", "0.8"]),
      z: pick(["0", "0.3", "-0.3"]),
      deg: pick([15, 30, 45, 90]),
      axis: pick(["x", "y", "z"]),
      side: pick(["top", "front", "side", "bottom"]),
      count: pick([2, 4, 6]),
      bevel: pick(["0.02", "0.05"]),
      wall: pick(["0.05", "0.1"]),
      rough: pick(["0.2", "0.5", "0.8"]),
    };

    const bg = [
      ["g.bounds", s],
      ["g.origin", s],
      ["g.palette", s],
      ...maybe(0.7, ["g.light", s]),
    ];

    const rules = [
      sc(["t.base", s], [], [["w.build", { part: base_part }]], [["t_.prim", s], ["t_.move", { ...s, x: "0", y: "0.5", z: "0" }]]),
      sc(["t.attach", s], [], [["w.place", { part: child_part }]], [["t_.prim", { ...s, prim: pick(PRIMS) }], ["t_.mount", s], ...maybe(0.5, ["t_.rot", s])]),
      sc(["t.array", s], [], [["w.place", { part: child_part }]], [chance(0.5) ? ["t_.mirror", s] : ["t_.radial", s]]),
      sc(["t.detail", s], [], [["w.build", { part: detail_part }]], [["t_.prim", { ...s, prim: pick(PRIMS) }], ["t_.move", s]]),
      sc(["t.modifier", s], [], [["w.finish", s]], [chance(0.6) ? ["t_.bevel", s] : ["t_.hollow", s]]),
      sc(["t.material", s], [], [["w.finish", s]], [["t_.shade", { mat: s.mat_a, color: s.color_a, rough: s.rough }]]),
    ];

    return {
      domain: `${kind}:${asset}`,
      head: [["h.feature", s], ...(chance(0.9) ? [["h.pitch", s]] : [])],
      bg,
      rules,
      fixed: 2,
    };
  },
});
