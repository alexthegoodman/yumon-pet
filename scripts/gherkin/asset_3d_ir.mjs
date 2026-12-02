// asset_3d grammar v2, shared by the procedural generator (asset_3d.mjs) and the Three.js
// importer (asset_3d_import.mjs) so both write exactly the same step templates.
//
// One scenario per part. A part is a primitive with its local size (its bounding box before
// rotation: x = width, y = height, z = depth; y is up, +z is the front), a material slot from the
// Background, and a center, either absolute ("place it at x, y, z") or flush against an earlier
// part ("set it on the top of the seat"). Rotations turn the part about its own center around a
// world axis, in the order written. Repeats copy it: "around the center" spins copies about the
// vertical axis through the origin, "along x" steps them; mirrors then reflect everything so far
// through the plane x = 0 (or z = 0). Primitives, before rotation:
//   box, cylinder (axis y), cone (apex +y), sphere, capsule (axis y),
//   torus (ring in the x-y plane, hole along z; size z = tube thickness).
// "taper it to t at the top" scales the top face of a box/cylinder by t (cone = cylinder at 0).
// Colours and finishes are closed vocabularies so the renderer and the importer agree on them.

export const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A 3D {kind} model of {thing}",
  "h.background": "Background:",
  "t.part": "Scenario: Add the {part}",
  "g.size": "the asset is {w} wide, {h} tall and {d} deep",
  "g.ground": "it stands on the ground at the origin",
  "g.material": "the {slot} material is {finish} {color}",
  "g.light": "the scene uses {light} lighting",
  "w.add": "the {part} is added",
  "t_.shape": "create a {prim} of size {sx} by {sy} by {sz} in {slot}",
  "t_.taper": "taper it to {taper} at the top",
  "t_.place": "place it at {x}, {y}, {z}",
  "t_.mount": "set it on the {side} of the {parent}",
  "t_.turn": "turn it {deg} degrees around {axis}",
  "t_.bevel": "round its edges by {bevel}",
  "t_.hollow": "hollow it out with walls {wall} thick",
  "t_.radial": "repeat it {count} times around the center",
  "t_.linear": "repeat it {count} times along {axis}, {step} apart",
  "t_.mirror": "mirror it across {axis}",
};

export const PRIMS = ["box", "cylinder", "cone", "sphere", "capsule", "torus"];
export const SLOTS = ["primary", "secondary", "accent", "trim", "detail", "highlight"];
export const SIDES = ["top", "bottom", "front", "back", "left", "right"];
export const LIGHTS = ["three-point studio", "soft daylight", "warm rim", "cool night"];

// name -> sRGB hex. Keep in sync with yumon-search src/studio/render/AssetView.tsx.
export const COLORS = {
  white: "#f2f2ee", ivory: "#efe8d6", cream: "#e8dcb8", sand: "#d8c39a", peach: "#f0c0a0",
  tan: "#c09a6b", oak: "#b07a45", walnut: "#6b4428", brown: "#7a4a2a", rust: "#9a4a26",
  charcoal: "#2b2b2e", black: "#141416", slate: "#4a5563", grey: "#8a8d93", silver: "#c4c8cc",
  gold: "#d4a72c", brass: "#b89545", copper: "#c0703a", crimson: "#a8202f", red: "#d63a2f",
  orange: "#e8772e", amber: "#f0a020", yellow: "#f2d03b", lime: "#9ccf3a", green: "#3f9a4a",
  sage: "#8fa98a", olive: "#6b7a3a", forest: "#2f5a36", teal: "#2a8c8c", cyan: "#3cc8e0",
  sky: "#7db8e8", cobalt: "#2f5fd0", navy: "#1f2d5a", purple: "#7a3fb0", violet: "#a07ae0",
  pink: "#ec8fb8", rose: "#d0607a",
};
// finish -> PBR parameters (the renderer's reading of each word).
export const FINISHES = {
  matte: { roughness: 0.9, metalness: 0 },
  satin: { roughness: 0.55, metalness: 0 },
  glossy: { roughness: 0.2, metalness: 0 },
  metallic: { roughness: 0.4, metalness: 0.9 },
  polished: { roughness: 0.12, metalness: 1 },
  glassy: { roughness: 0.1, metalness: 0, transmission: 0.7 },
  glowing: { roughness: 0.5, metalness: 0, emissive: 1.5 },
  wooden: { roughness: 0.7, metalness: 0 },
  stone: { roughness: 0.95, metalness: 0 },
};

/** 2-decimal number text, no trailing zeros, never "-0". */
export function num(v) {
  const r = Math.round(v * 100) / 100;
  return String(Object.is(r, -0) || r === 0 ? 0 : r);
}

// ---- geometry: rotations and world bounds, the same rules the renderer follows ----

const AX = { x: 0, y: 1, z: 2 };
function rotMat(axis, deg) {
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  if (axis === "x") return [[1, 0, 0], [0, c, -s], [0, s, c]];
  if (axis === "y") return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
}
const mul = (a, b) => a.map((r) => [0, 1, 2].map((j) => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j]));
const apply = (m, v) => m.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
const I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/** Rotation of a part: its turns applied in order about world axes. */
export function orientation(part) {
  return (part.turn ?? []).reduce((m, [axis, deg]) => mul(rotMat(axis, deg), m), I3);
}
/** Half extents of the part's world-axis box for orientation m. */
export function halfExtents(part, m = orientation(part)) {
  // A box/cylinder tapering past 1 is wider at the top than its size says.
  const k = (part.prim === "box" || part.prim === "cylinder") && part.taper > 1 ? part.taper : 1;
  const h = [(part.size[0] / 2) * k, part.size[1] / 2, (part.size[2] / 2) * k];
  return [0, 1, 2].map((i) => Math.abs(m[i][0]) * h[0] + Math.abs(m[i][1]) * h[1] + Math.abs(m[i][2]) * h[2]);
}

/** Center of a mounted part: centered on the parent's face, touching it. */
export function mountAt(parent, child, side) {
  const p = parent.at, ph = halfExtents(parent), ch = halfExtents(child);
  const at = [...p];
  if (side === "top") at[1] = p[1] + ph[1] + ch[1];
  else if (side === "bottom") at[1] = p[1] - ph[1] - ch[1];
  else if (side === "front") at[2] = p[2] + ph[2] + ch[2];
  else if (side === "back") at[2] = p[2] - ph[2] - ch[2];
  else if (side === "right") at[0] = p[0] + ph[0] + ch[0];
  else at[0] = p[0] - ph[0] - ch[0];
  return at;
}

/** Every copy of a part as {at, m}: linear/radial repeats first, then mirrors. */
export function instances(part) {
  const m0 = orientation(part);
  let list = [{ at: part.at, m: m0 }];
  if (part.linear) {
    const { count, axis, step } = part.linear;
    list = list.flatMap((c) => Array.from({ length: count }, (_, k) => {
      const at = [...c.at];
      at[AX[axis]] += k * step;
      return { at, m: c.m };
    }));
  }
  if (part.radial) {
    list = list.flatMap((c) => Array.from({ length: part.radial }, (_, k) => {
      const r = rotMat("y", (k * 360) / part.radial);
      return { at: apply(r, c.at), m: mul(r, c.m) };
    }));
  }
  for (const axis of part.mirror ?? []) {
    list = list.flatMap((c) => {
      const at = [...c.at];
      at[AX[axis]] = -at[AX[axis]];
      return [c, { at, m: c.m }];
    });
  }
  return list;
}

/** World bounds [min, max] of all copies of all parts. */
export function bounds(parts) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const p of parts) for (const c of instances(p)) {
    const h = halfExtents(p, c.m);
    for (let i = 0; i < 3; i++) {
      lo[i] = Math.min(lo[i], c.at[i] - h[i]);
      hi[i] = Math.max(hi[i], c.at[i] + h[i]);
    }
  }
  return [lo, hi];
}

/**
 * Centers the footprint on x and z, in place: shifts every placed part (mounted ones follow their
 * parent). An axis some part mirrors or spins around is left alone, since those copies are about 0.
 */
export function center(parts) {
  const [lo, hi] = bounds(parts);
  const locked = new Set(parts.flatMap((p) => [...(p.mirror ?? []), ...(p.radial ? ["x", "z"] : [])]));
  const shift = [locked.has("x") ? 0 : -(lo[0] + hi[0]) / 2, 0, locked.has("z") ? 0 : -(lo[2] + hi[2]) / 2];
  if (Math.abs(shift[0]) < 0.005 && Math.abs(shift[2]) < 0.005) return;
  const by = {};
  for (const p of parts) {
    if (p.mount) p.at = mountAt(by[p.mount.parent], p, p.mount.side);
    else p.at = [p.at[0] + shift[0], p.at[1], p.at[2] + shift[2]];
    p.at = p.at.map((v) => Math.round(v * 100) / 100);
    by[p.name] = p;
  }
}

// ---- writing a feature in the shape runGherkinGenerator renders ----

/**
 * Parts -> { head, bg, rules } for runGherkinGenerator (or renderText below). Each part:
 *   { name, prim, size: [x,y,z], slot, at: [x,y,z], mount?: {side, parent}, taper?, turn?: [[axis, deg]],
 *     bevel?, hollow?, radial?: n, linear?: {count, axis, step}, mirror?: ["x"|"z"] }
 * `at` is always the resolved center (mount lines are written instead of place when set).
 */
export function featureOf({ name, kind, thing, materials, light, parts, pitch = true }) {
  center(parts);
  const [lo, hi] = bounds(parts);
  if (lo[1] < -0.02) throw new Error(`${name}: parts reach ${num(lo[1])} below the ground`);
  // Height is from the ground (a hovering part still stands on it); width and depth are the span.
  const size = { w: num(hi[0] - lo[0]), h: num(hi[1]), d: num(hi[2] - lo[2]) };
  const bg = [
    ["g.size", size],
    ["g.ground", {}],
    ...materials.map(([slot, finish, color]) => ["g.material", { slot, finish, color }]),
    ...(light ? [["g.light", { light }]] : []),
  ];
  const rules = parts.map((p) => {
    const then = [["t_.shape", { prim: p.prim, sx: num(p.size[0]), sy: num(p.size[1]), sz: num(p.size[2]), slot: p.slot }]];
    if (p.taper !== undefined) then.push(["t_.taper", { taper: num(p.taper) }]);
    for (const [axis, deg] of p.turn ?? []) then.push(["t_.turn", { deg: num(deg), axis }]);
    if (p.mount) then.push(["t_.mount", { side: p.mount.side, parent: p.mount.parent }]);
    else then.push(["t_.place", { x: num(p.at[0]), y: num(p.at[1]), z: num(p.at[2]) }]);
    if (p.bevel) then.push(["t_.bevel", { bevel: num(p.bevel) }]);
    if (p.hollow) then.push(["t_.hollow", { wall: num(p.hollow) }]);
    if (p.linear) then.push(["t_.linear", { count: p.linear.count, axis: p.linear.axis, step: num(p.linear.step) }]);
    if (p.radial) then.push(["t_.radial", { count: p.radial }]);
    for (const axis of p.mirror ?? []) then.push(["t_.mirror", { axis }]);
    return { title: ["t.part", { part: p.name }], given: [], when: [["w.add", { part: p.name }]], then };
  });
  return {
    head: [["h.feature", { name }], ...(pitch ? [["h.pitch", { kind, thing }]] : [])],
    bg,
    rules,
    fixed: rules.length,
  };
}

/** The text runGherkinGenerator would write for a feature (for the importer, which has no runner). */
export function renderText(ft) {
  const fill = (key, slots) => STEPS[key].replace(/\{(\w+)\}/g, (_, s) => {
    if (slots[s] === undefined) throw new Error(`${key}: slot {${s}} unset`);
    return String(slots[s]);
  });
  const steps = (indent, kw, list) => list.map((st, i) => `${indent}${i ? "And" : kw} ${fill(st[0], st[1])}`);
  const head = ft.head.map((st, i) => (i === 0 ? fill(st[0], st[1]) : `  ${fill(st[0], st[1])}`));
  const bg = [`  ${fill("h.background", {})}`, ...steps("    ", "Given", ft.bg)];
  const rules = ft.rules.map((r) => [`  ${fill(r.title[0], r.title[1])}`, ...steps("    ", "When", r.when), ...steps("    ", "Then", r.then)]);
  return [head, bg, ...rules].map((p) => p.join("\n")).join("\n\n");
}

/** Nearest named colour to an sRGB hex (redmean distance). */
export function nearestColor(hex) {
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [r, g, b] = rgb(hex);
  let best = "grey", bd = Infinity;
  for (const [name, h] of Object.entries(COLORS)) {
    const [r2, g2, b2] = rgb(h);
    const rm = (r + r2) / 2, dr = r - r2, dg = g - g2, db = b - b2;
    const d = (2 + rm / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rm) / 256) * db * db;
    if (d < bd) [best, bd] = [name, d];
  }
  return best;
}
