// asset_3d grammar v3, shared by the procedural generator (asset_3d.mjs) and the Three.js
// importer (asset_3d_import.mjs) so both write exactly the same step templates.
//
// One scenario per part. A part is a primitive with its local size (its bounding box before
// rotation: x = width, y = height, z = depth; y is up, +z is the front, +x is the right), a
// material slot from the Background, and a position: either placed ("place it 12 left, 3 front,
// 0 up": its center 12 left of and 3 in front of the origin, its lowest point 0 above the ground;
// a zero offset is left out, "place it 40 up") or flush against an earlier part ("set it on the
// top of the seat", centered on that face, touching it), then offset from there ("set it on the
// front of the head, 6 right and 4 up"). Offsets are a number and a direction word, x then y then
// z: right/left, up/down, front/back. Rotations turn the part about its own center, in
// the order written: tilt (about x, forward = top toward the front), turn (about y, right = front
// toward the right), lean (about z, left = top toward the left). Repeats copy it: "around the
// center" spins copies about the vertical axis through the origin, "repeat it 3 times up, 20
// apart" steps them; mirrors then reflect everything so far through the plane x = 0 (or z = 0).
// Primitives, before rotation:
//   box, cylinder (axis y), cone (apex +y), sphere, capsule (axis y),
//   torus (ring in the x-y plane, hole along z; size z = tube thickness).
// "taper it to 60 percent at the top" scales the top face of a box/cylinder (cone = cylinder at 0).
// Colours and finishes are closed vocabularies so the renderer and the importer agree on them.
//
// Units (v3): every length is a whole number in hundredths of the asset's largest side (the
// Background's size is written in the same units, so its largest number is about 100). With the
// default "token" grid, numbers snap to the ones yumon_bpe has as single tokens: 0-30 exactly,
// then 35, 40, 45, 50, then tens. No minus signs: directions are words. v2 wrote world units with
// two decimals and signs, which cost ~29% of all tokens, digit by digit.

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
  "t_.taper": "taper it to {pct} percent at the top",
  "t_.tilt": "tilt it {deg} degrees {tilt}",
  "t_.spin": "turn it {deg} degrees {spin}",
  "t_.lean": "lean it {deg} degrees {lean}",
  "t_.place": "place it {a} {adir}, {b} {bdir}, {y} up",
  "t_.place1": "place it {a} {adir}, {y} up",
  "t_.place0": "place it {y} up",
  "t_.mount": "set it on the {side} of the {parent}",
  "t_.mount1": "set it on the {side} of the {parent}, {a} {adir}",
  "t_.mount2": "set it on the {side} of the {parent}, {a} {adir} and {b} {bdir}",
  "t_.mount3": "set it on the {side} of the {parent}, {a} {adir}, {b} {bdir} and {c} {cdir}",
  "t_.bevel": "round its edges by {bevel}",
  "t_.hollow": "hollow it out with walls {wall} thick",
  "t_.radial": "repeat it {count} times around the center",
  "t_.linear": "repeat it {count} times {dir}, {step} apart",
  "t_.mirror": "mirror it across {axis}",
};

export const PRIMS = ["box", "cylinder", "cone", "sphere", "capsule", "torus"];
export const SLOTS = ["primary", "secondary", "accent", "trim", "detail", "highlight"];
export const SIDES = ["top", "bottom", "front", "back", "left", "right"];
/** Direction words for +/- along x, y, z (shift, linear repeats, place). */
export const DIRS = [["right", "left"], ["up", "down"], ["front", "back"]];
/** Rotation words per axis: [template key, slot, word for +deg, word for -deg]. */
export const TURNS = { x: ["t_.tilt", "tilt", "forward", "back"], y: ["t_.spin", "spin", "right", "left"], z: ["t_.lean", "lean", "left", "right"] };
/** Number grids: "token" = single yumon_bpe tokens (0-30, 35, 40, 45, 50, tens), "int" = any integer. */
export const GRIDS = ["token", "int"];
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
 * Centers the footprint on x and z, in place: shifts every part by the same amount (a mounted
 * part's center moves with its parent). An axis some part mirrors or spins around is left alone,
 * since those copies are about 0.
 */
export function center(parts) {
  const [lo, hi] = bounds(parts);
  const locked = new Set(parts.flatMap((p) => [...(p.mirror ?? []), ...(p.radial ? ["x", "z"] : [])]));
  const shift = [locked.has("x") ? 0 : -(lo[0] + hi[0]) / 2, 0, locked.has("z") ? 0 : -(lo[2] + hi[2]) / 2];
  if (Math.abs(shift[0]) < 0.005 && Math.abs(shift[2]) < 0.005) return;
  for (const p of parts) p.at = [p.at[0] + shift[0], p.at[1], p.at[2] + shift[2]];
}

// ---- v3 units ----

/** A non-negative length in units, on the grid. */
export function snap(v, grid = "token") {
  if (grid === "int" || v < 30.5) return Math.round(v);
  if (v < 52.5) return Math.round(v / 5) * 5;
  return Math.round(v / 10) * 10;
}
/** A signed length on the grid (the sign becomes a direction word). */
const snapSigned = (v, grid) => Math.sign(v) * snap(Math.abs(v), grid);
/** Degrees in (-180, 180], to 5 up to 50 and to 10 past that. */
export function snapDeg(d) {
  let a = ((d % 360) + 540) % 360 - 180;
  if (a === -180) a = 180;
  const m = Math.abs(a);
  return Math.sign(a) * (m < 52.5 ? Math.round(m / 5) * 5 : Math.round(m / 10) * 10);
}

const SIDE_AXIS = { top: [1, 1], bottom: [1, -1], front: [2, 1], back: [2, -1], right: [0, 1], left: [0, -1] };

/**
 * Relative placement: every part not already mounted whose center sits over the face of an earlier
 * part, touching it within `tol` or sunk into it by less than its own half size, is mounted on the
 * nearest such face (the smallest remaining offset). A part more than twice as wide as the face
 * (a footrest ring against one thin leg) is not "on" it and stays placed. Its true center stays in
 * `at`; featureOf writes the difference from the mounted center as the mount line's offsets.
 */
export function autoMount(parts, tol) {
  const done = [];
  for (const p of parts) {
    if (!p.mount) {
      const hp = halfExtents(p);
      let best = null;
      for (const q of done) {
        const hq = halfExtents(q);
        for (const [side, [ax, sgn]] of Object.entries(SIDE_AXIS)) {
          if ([0, 1, 2].some((i) => i !== ax && (Math.abs(p.at[i] - q.at[i]) > hq[i] || hp[i] > 2 * hq[i]))) continue;
          const base = mountAt(q, p, side);
          const off = (p.at[ax] - base[ax]) * sgn; // > 0 floats off the face, < 0 sinks into it
          if (off > tol || off < -hp[ax]) continue;
          const cost = Math.abs(p.at[0] - base[0]) + Math.abs(p.at[1] - base[1]) + Math.abs(p.at[2] - base[2]);
          if (!best || cost < best.cost) best = { side, parent: q.name, cost };
        }
      }
      if (best) p.mount = { side: best.side, parent: best.parent };
    }
    done.push(p);
  }
}

/** Lowest point of all copies of a part. */
const lowest = (p) => Math.min(...instances(p).map((c) => c.at[1] - halfExtents(p, c.m)[1]));

/**
 * World parts -> unit parts (x k), snapped, with every position resolved the way the renderer
 * will resolve the written text: placed parts from their snapped center/base, mounted parts from
 * their snapped parent plus snapped shifts. Errors therefore never compound down a mount chain.
 */
function toUnits(parts, k, grid) {
  const out = [];
  const by = {};
  for (const p of parts) {
    const q = { name: p.name, prim: p.prim, slot: p.slot, size: p.size.map((v) => Math.max(1, snap(v * k, grid))) };
    if (p.taper !== undefined) {
      const pct = snap(Math.max(0, p.taper) * 100, grid);
      if (pct !== 100) q.taper = pct / 100;
    }
    const turn = (p.turn ?? []).map(([axis, deg]) => [axis, snapDeg(deg)]).filter(([, deg]) => deg !== 0);
    if (turn.length) q.turn = turn;
    if (p.bevel) q.bevel = Math.max(1, snap(p.bevel * k, grid));
    if (p.hollow) q.hollow = Math.max(1, snap(p.hollow * k, grid));
    if (p.linear) q.linear = { count: p.linear.count, axis: p.linear.axis, step: Math.sign(p.linear.step || 1) * Math.max(1, snap(Math.abs(p.linear.step * k), grid)) };
    if (p.radial) q.radial = p.radial;
    if (p.mirror) q.mirror = p.mirror;
    const target = p.at.map((v) => v * k);
    const parent = p.mount && by[p.mount.parent];
    if (parent) {
      q.mount = p.mount;
      const base = mountAt(parent, q, p.mount.side);
      q.shift = target.map((v, i) => snapSigned(v - base[i], grid));
      q.at = base.map((v, i) => v + q.shift[i]);
    } else {
      const h = halfExtents(q);
      q.place = [snapSigned(target[0], grid), Math.max(0, snap(target[1] - h[1], grid)), snapSigned(target[2], grid)];
      q.at = [q.place[0], q.place[1] + h[1], q.place[2]];
    }
    // Snapping must not push a copy below the ground: raise the part by whole units.
    const low = lowest(q);
    if (low < -1e-6) {
      const up = Math.ceil(-low - 1e-9);
      if (q.mount) q.shift[1] += up;
      else q.place[1] += up;
      q.at[1] += up;
    }
    by[q.name] = q;
    out.push(q);
  }
  return out;
}

const side = (v, axis) => DIRS[axis][v < 0 ? 1 : 0];
/** The non-zero components of v among `axes`, as [distance, direction word]. */
const offsets = (v, axes) => axes.filter((i) => v[i]).map((i) => [Math.abs(v[i]), side(v[i], i)]);
/** Offsets -> template slots a/adir, b/bdir, c/cdir. */
const slotsOf = (offs) => Object.fromEntries(offs.flatMap(([d, w], i) => [["abc"[i], d], [`${"abc"[i]}dir`, w]]));

// ---- writing a feature in the shape runGherkinGenerator renders ----

/**
 * Parts (world units) -> { head, bg, rules } for runGherkinGenerator (or renderText below). Each part:
 *   { name, prim, size: [x,y,z], slot, at: [x,y,z], mount?: {side, parent}, taper?, turn?: [[axis, deg]],
 *     bevel?, hollow?, radial?: n, linear?: {count, axis, step}, mirror?: ["x"|"z"] }
 * `at` is always the part's true center. Parts are mounted where they touch an earlier part
 * (autoMount), then everything is written in grid units (see the header).
 */
export function featureOf({ name, kind, thing, materials, light, parts, pitch = true, grid = "token" }) {
  if (!GRIDS.includes(grid)) throw new Error(`grid must be ${GRIDS.join(" or ")}`);
  center(parts);
  const [wlo, whi] = bounds(parts);
  if (wlo[1] < -0.02) throw new Error(`${name}: parts reach ${num(wlo[1])} below the ground`);
  const span = Math.max(whi[0] - wlo[0], whi[1], whi[2] - wlo[2]);
  autoMount(parts, 0.02 * span);
  const units = toUnits(parts, 100 / span, grid);
  const [lo, hi] = bounds(units);
  // Height is from the ground (a hovering part still stands on it); width and depth are the span.
  const size = { w: Math.round(hi[0] - lo[0]), h: Math.round(hi[1]), d: Math.round(hi[2] - lo[2]) };
  const bg = [
    ["g.size", size],
    ["g.ground", {}],
    ...materials.map(([slot, finish, color]) => ["g.material", { slot, finish, color }]),
    ...(light ? [["g.light", { light }]] : []),
  ];
  const rules = units.map((p) => {
    const then = [["t_.shape", { prim: p.prim, sx: p.size[0], sy: p.size[1], sz: p.size[2], slot: p.slot }]];
    if (p.taper !== undefined) then.push(["t_.taper", { pct: Math.round(p.taper * 100) }]);
    for (const [axis, deg] of p.turn ?? []) {
      const [key, slot, pos, neg] = TURNS[axis];
      then.push([key, { deg: Math.abs(deg), [slot]: deg < 0 ? neg : pos }]);
    }
    if (p.mount) {
      const offs = offsets(p.shift, [0, 1, 2]);
      then.push([["t_.mount", "t_.mount1", "t_.mount2", "t_.mount3"][offs.length], { side: p.mount.side, parent: p.mount.parent, ...slotsOf(offs) }]);
    } else {
      const offs = offsets(p.place, [0, 2]);
      then.push([["t_.place0", "t_.place1", "t_.place"][offs.length], { y: p.place[1], ...slotsOf(offs) }]);
    }
    if (p.bevel) then.push(["t_.bevel", { bevel: p.bevel }]);
    if (p.hollow) then.push(["t_.hollow", { wall: p.hollow }]);
    if (p.linear) {
      const { count, axis, step } = p.linear;
      then.push(["t_.linear", { count, dir: side(step, "xyz".indexOf(axis)), step: Math.abs(step) }]);
    }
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
