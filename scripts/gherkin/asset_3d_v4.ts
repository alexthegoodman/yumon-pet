// asset_3d grammar v4: named Three.js objects, no numbers. Shared word for word by the importer
// (yumon-pet scripts/gherkin/asset_3d_v4_import.mjs) and Studio's renderer (yumon-search
// src/studio/render/asset4.ts is a copy of this file: keep them identical, `npm run test:asset`
// checks). Pure TypeScript with only erasable syntax, so Node 24 runs it directly; no three.js here.
//
// A part's name is its shape. The library (built from the import's train split, shipped inside the
// dataset's grammar.json as `library`) maps a name to one Three.js object: geometry type and
// constructor parameters, the posture it usually has (a signed axis permutation) and its usual size
// as a fraction of the asset's largest side. Unknown names fall back to the name without left/right,
// then its last two words, then its last word, then a small box. Everything else is words:
//   size        minute, tiny, small, big, huge, giant (x0.57 a step)
//   proportions wide/narrow (x), tall/flat (y), long/short (z), "very" for two steps
//   shape       boxy, round, domed, faceted, cylindrical, pointed, ring-shaped: a plain object of
//               that kind replaces the library's (written only when the kinds differ)
//   rotation    tilt forward/back (about x), turn right/left (y), lean left/right (z):
//               "slightly" 20, plain 45, "fully" 90 degrees; "flip it over", "turn it around" = 180
//   placement   the first part sits at the center; every later one is put relative to an earlier
//               part: on its face (touching), into its face (center on the face), beside it with a
//               gap ("above", "left of") or a big gap ("far above"), or inside it; then aligned
//               along the other axes: left/right, low/high, back/front at half the parent's half
//               size, "far" at its edge
//   repeats     around the center (vertical axis through the first part), along an axis spaced by
//               its own size (touching 1, close together 1.5, apart 2.5, far apart 5), mirrors
//               through x = 0 / z = 0. Counts are words.
// A scenario is "Scenario: Add the <name>" and Then steps only: the title names the part (no When line,
// which only repeated it). y is up, +z is the front, +x is the right. World sizes are fractions of the
// asset's largest side.

export type V3 = [number, number, number];
/** Row-major 3x3. */
export type M3 = number[];
export type Cls = "boxy" | "round" | "domed" | "faceted" | "cylindrical" | "pointed" | "ring";

export interface Geo {
  /** Three.js geometry name without "Geometry": Box, Sphere, Cylinder, Cone, Capsule, Torus, Icosahedron... */
  g: string;
  /** Constructor parameters that change the shape (sizes are normalized away). */
  p?: Record<string, number>;
}
export interface Entry extends Geo {
  /** Posture: row-major signed permutation taking the geometry's axes to world axes (absent = identity). */
  r?: number[];
  /** Usual world extents x, y, z in that posture, as fractions of the asset's largest side. */
  e: V3;
}
export type Library = Record<string, Entry>;

export const STEPS: Record<string, string> = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A 3D {kind} model of {thing}",
  "h.background": "Background:",
  "t.part": "Scenario: Add the {part}",
  "g.material": "the {slot} material is {finish} {color}",
  "g.light": "the scene uses {light} lighting",
  "t_.made": "make it in {slot}",
  "t_.made1": "make it {look} in {slot}",
  "t_.center": "place it at the center",
  "t_.into": "sink it into the {side} of the {parent}",
  "t_.into1": "sink it into the {side} of the {parent}, {align}",
  "t_.on": "put it on the {side} of the {parent}",
  "t_.on1": "put it on the {side} of the {parent}, {align}",
  "t_.near": "put it {dir} the {parent}",
  "t_.near1": "put it {dir} the {parent}, {align}",
  "t_.far": "put it far {dir} the {parent}",
  "t_.far1": "put it far {dir} the {parent}, {align}",
  "t_.inside": "put it inside the {parent}",
  "t_.inside1": "put it inside the {parent}, {align}",
  "t_.tilt": "tilt it {tilt}",
  "t_.spin": "turn it {spin}",
  "t_.lean": "lean it {lean}",
  "t_.flip": "flip it over",
  "t_.around": "turn it around",
  "t_.radial": "repeat it {count} times around the center",
  "t_.linear": "repeat it {count} times {dir}, {spacing}",
  "t_.mirror": "mirror it across {axis}",
};

// ---------- vocabulary ----------

/** One size or proportion step multiplies by 2^STEP. */
export const STEP = 0.8;
export const SIZE_WORDS: Record<string, number> = { minute: -3, tiny: -2, small: -1, big: 1, huge: 2, giant: 3 };
/** [shrink, grow] word per world axis. */
export const PROP_WORDS: [string, string][] = [["narrow", "wide"], ["flat", "tall"], ["short", "long"]];
export const SHAPE_WORDS: Record<string, Cls> = { boxy: "boxy", round: "round", domed: "domed", faceted: "faceted", cylindrical: "cylindrical", pointed: "pointed", "ring-shaped": "ring" };
/** The plain object a shape word puts in place of the library's. */
export const SHAPE_GEO: Record<Cls, Geo> = {
  boxy: { g: "Box" },
  round: { g: "Sphere", p: { widthSegments: 24, heightSegments: 16 } },
  domed: { g: "Sphere", p: { widthSegments: 24, heightSegments: 12, thetaLength: 1.5708 } },
  faceted: { g: "Icosahedron", p: { detail: 0 } },
  cylindrical: { g: "Cylinder", p: { radialSegments: 24 } },
  pointed: { g: "Cone", p: { radialSegments: 24 } },
  ring: { g: "Torus", p: { radius: 1, tube: 0.3, radialSegments: 12, tubularSegments: 32 } },
};
export const DEFAULT_ENTRY: Entry = { g: "Box", e: [0.12, 0.12, 0.12] };

export const SIDES = ["top", "bottom", "front", "back", "left", "right"];
/** side -> [axis, sign]. */
export const SIDE_AXIS: Record<string, [number, number]> = { top: [1, 1], bottom: [1, -1], front: [2, 1], back: [2, -1], right: [0, 1], left: [0, -1] };
/**
 * Placement against an earlier part, by depth: 0 "sink it into the top of" (its center on the face),
 * 1 "put it on the top of" (touching), 2 "put it above" (a gap), 3 "put it far above" (a big gap), or
 * "inside" (centers together). Template keys by depth, and the {dir} word per side for 2 and 3.
 */
export const PUT_KEYS = ["t_.into", "t_.on", "t_.near", "t_.far"];
export const GAP_WORDS: Record<string, string> = { top: "above", bottom: "below", front: "in front of", back: "behind", left: "left of", right: "right of" };
/** Gap between the faces for depth 2 and 3, in units of the larger of the two sizes along the axis. */
export const GAPS = [0, 0, 0.5, 1.5];
/** [negative, positive] alignment word per axis; "far" doubles it. Level 1 = half the parent's half size. */
export const ALIGN_WORDS: [string, string][] = [["left", "right"], ["low", "high"], ["back", "front"]];
export const TURN_KEYS: Record<string, [number, string, string, string]> = {
  "t_.tilt": [0, "tilt", "forward", "back"],
  "t_.spin": [1, "spin", "right", "left"],
  "t_.lean": [2, "lean", "left", "right"],
};
/** Rotation amount words -> degrees ("" = plain). */
export const AMOUNTS: [string, number][] = [["slightly ", 20], ["", 45], ["fully ", 90]];
export const COUNT_WORDS: Record<number, string> = {
  2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
  16: "sixteen", 20: "twenty", 24: "twenty four", 32: "thirty two", 48: "forty eight", 64: "sixty four",
};
/** [negative, positive] repeat direction per axis. */
export const DIR_WORDS: [string, string][] = [["to the left", "to the right"], ["downward", "upward"], ["backward", "forward"]];
/** Repeat spacing: step = this x its own size along the axis. */
export const SPACING: Record<string, number> = { touching: 1, "close together": 1.5, apart: 2.5, "far apart": 5, "very far apart": 12 };
export const ORDINALS = ["second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"];

// ---------- small linear algebra ----------

export const I3: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
export function mul(a: M3, b: M3): M3 {
  const o: number[] = [];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o.push(a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j]);
  return o;
}
export function rot(axis: number, deg: number): M3 {
  const t = (deg * Math.PI) / 180, c = Math.cos(t), s = Math.sin(t);
  if (axis === 0) return [1, 0, 0, 0, c, -s, 0, s, c];
  if (axis === 1) return [c, 0, s, 0, 1, 0, -s, 0, c];
  return [c, -s, 0, s, c, 0, 0, 0, 1];
}
/** Turns about world axes, applied in the order written. */
export function turnsMatrix(turns: [number, number][]): M3 {
  return turns.reduce((m, [axis, deg]) => mul(rot(axis, deg), m), I3);
}
export function apply(m: M3, v: V3): V3 {
  return [0, 1, 2].map((i) => m[3 * i] * v[0] + m[3 * i + 1] * v[1] + m[3 * i + 2] * v[2]) as V3;
}
/** Half extents of the world-axis box of a box of size s turned by m: |m| s / 2. */
export function halfBox(m: M3, s: V3): V3 {
  return [0, 1, 2].map((i) => (Math.abs(m[3 * i]) * s[0] + Math.abs(m[3 * i + 1]) * s[1] + Math.abs(m[3 * i + 2]) * s[2]) / 2) as V3;
}

// ---------- shapes and the library ----------

/** Kind of a geometry, and its distinguished local axis (-1 none) and which way it points (0 either). */
export function shapeOf(geo: Geo): { cls: Cls; axis: number; dir: number } {
  const p = geo.p ?? {};
  switch (geo.g) {
    case "Box":
      return { cls: "boxy", axis: -1, dir: 0 };
    case "Sphere": {
      const ts = p.thetaStart ?? 0, tl = p.thetaLength ?? Math.PI;
      if (tl < 0.8 * Math.PI) return { cls: "domed", axis: 1, dir: ts + tl / 2 < Math.PI / 2 ? 1 : -1 };
      return { cls: "round", axis: -1, dir: 0 };
    }
    case "Icosahedron": case "Dodecahedron": case "Octahedron": case "Tetrahedron":
      return { cls: (p.detail ?? 0) >= 2 ? "round" : "faceted", axis: -1, dir: 0 };
    case "Cylinder": {
      const rt = p.radiusTop ?? 1, rb = p.radiusBottom ?? 1, mn = Math.min(rt, rb), mx = Math.max(rt, rb, 1e-9);
      if (mn / mx < 0.15) return { cls: "pointed", axis: 1, dir: rt < rb ? 1 : -1 };
      return { cls: "cylindrical", axis: 1, dir: mn / mx < 0.85 ? (rt < rb ? 1 : -1) : 0 };
    }
    case "Cone":
      return { cls: "pointed", axis: 1, dir: 1 };
    case "Capsule":
      return { cls: "cylindrical", axis: 1, dir: 0 };
    case "Torus":
      return { cls: "ring", axis: 2, dir: 0 };
  }
  return { cls: "boxy", axis: -1, dir: 0 };
}

/** A part name without its leading ordinal ("second wheel" -> "wheel"), lowercase, single spaced. */
export function baseName(name: string): string {
  const w = name.toLowerCase().trim().split(/\s+/);
  if (w.length > 1 && ORDINALS.includes(w[0])) w.shift();
  return w.join(" ");
}
/** The library entry a name draws, and the key it was found under (null = the default box). */
export function resolve(lib: Library, name: string): { entry: Entry; key: string | null } {
  const n = baseName(name);
  const w = n.split(" ").filter((x) => x !== "left" && x !== "right");
  for (const k of [n, w.join(" "), w.slice(-2).join(" "), w.slice(-1).join(" ")]) {
    if (k && Object.hasOwn(lib, k)) return { entry: lib[k], key: k };
  }
  return { entry: DEFAULT_ENTRY, key: null };
}

// ---------- words <-> values ----------

export interface Look {
  /** Size steps (-3..3). */
  size: number;
  /** Proportion steps per world axis (-2..2), in the library posture. */
  prop: V3;
  /** A shape word: a plain object of that kind replaces the library's. */
  shape?: Cls;
}
const join = (ws: string[]) => (ws.length < 2 ? ws.join("") : `${ws.slice(0, -1).join(", ")} and ${ws[ws.length - 1]}`);
const split = (s: string) => s.toLowerCase().split(/\s*,\s*|\s+and\s+/).map((w) => w.trim()).filter(Boolean);

export function lookText(l: Look): string {
  const ws: string[] = [];
  const size = Object.entries(SIZE_WORDS).find(([, v]) => v === l.size);
  if (size) ws.push(size[0]);
  l.prop.forEach((v, i) => {
    if (v) ws.push(`${Math.abs(v) > 1 ? "very " : ""}${PROP_WORDS[i][v > 0 ? 1 : 0]}`);
  });
  if (l.shape) ws.push(Object.entries(SHAPE_WORDS).find(([, c]) => c === l.shape)![0]);
  return join(ws);
}
export function parseLook(text: string): Look {
  const l: Look = { size: 0, prop: [0, 0, 0] };
  for (const raw of split(text)) {
    const very = raw.startsWith("very ");
    const w = very ? raw.slice(5) : raw;
    if (Object.hasOwn(SIZE_WORDS, w)) l.size = SIZE_WORDS[w];
    else if (Object.hasOwn(SHAPE_WORDS, w)) l.shape = SHAPE_WORDS[w];
    else PROP_WORDS.forEach(([neg, pos], i) => {
      if (w === neg || w === pos) l.prop[i] = (w === pos ? 1 : -1) * (very ? 2 : 1);
    });
  }
  return l;
}

/** Alignment levels per axis (-2..2) -> words; the side's own axis is never written. */
export function alignText(a: V3): string {
  const ws: string[] = [];
  a.forEach((v, i) => {
    if (v) ws.push(`${Math.abs(v) > 1 ? "far " : ""}${ALIGN_WORDS[i][v > 0 ? 1 : 0]}`);
  });
  return join(ws);
}
export function parseAlign(text: string): V3 {
  const a: V3 = [0, 0, 0];
  for (const raw of split(text)) {
    const far = raw.startsWith("far ");
    const w = far ? raw.slice(4) : raw;
    ALIGN_WORDS.forEach(([neg, pos], i) => {
      if (w === neg || w === pos) a[i] = (w === pos ? 1 : -1) * (far ? 2 : 1);
    });
  }
  return a;
}

/** "slightly forward" -> signed degrees for that template, or null. */
export function parseTurn(key: string, text: string): [number, number] | null {
  const k = TURN_KEYS[key];
  if (!k) return null;
  let t = text.toLowerCase().trim();
  let deg = 45;
  for (const [w, d] of AMOUNTS) if (w && t.startsWith(w)) [t, deg] = [t.slice(w.length), d];
  if (t === k[2]) return [k[0], deg];
  if (t === k[3]) return [k[0], -deg];
  return null;
}
export function turnText(axis: number, deg: number): [string, Record<string, string>] {
  if (Math.abs(deg) === 180) return axis === 1 ? ["t_.around", {}] : ["t_.flip", {}];
  const [key, [, slot, pos, neg]] = Object.entries(TURN_KEYS).find(([, v]) => v[0] === axis)!;
  const amount = AMOUNTS.find(([, d]) => d === Math.abs(deg))![0];
  return [key, { [slot]: `${amount}${deg > 0 ? pos : neg}` }];
}

export function countText(n: number): string {
  const ks = Object.keys(COUNT_WORDS).map(Number);
  return COUNT_WORDS[ks.reduce((b, k) => (Math.abs(k - n) < Math.abs(b - n) ? k : b), ks[0])];
}
export function parseCount(text: string): number {
  const t = text.toLowerCase().trim().replace(/\s+/g, " ");
  if (/^\d+$/.test(t)) return Math.max(1, Math.min(64, Number(t)));
  const hit = Object.entries(COUNT_WORDS).find(([, w]) => w === t);
  return hit ? Number(hit[0]) : 1;
}
export function parseDir(text: string): { axis: number; sign: number } | null {
  const t = text.toLowerCase().trim();
  for (let i = 0; i < 3; i++) for (let s = 0; s < 2; s++) if (DIR_WORDS[i][s] === t) return { axis: i, sign: s ? 1 : -1 };
  return null;
}

// ---------- parts ----------

export interface PartSpec {
  name: string;
  slot: string;
  look: Look;
  /** null: at the center (the first part, or "place it at the center"). */
  put: { side: string | null; depth: number; parent: string; align: V3 } | null;
  /** [axis, degrees], applied in order. */
  turns: [number, number][];
  radial?: number;
  linear?: { count: number; axis: number; sign: number; spacing: number };
  /** 0 = x, 2 = z. */
  mirror: number[];
}

/** The template steps (key, slots) for a part's Then lines. */
export function stepsOf(p: PartSpec): [string, Record<string, string>][] {
  const look = lookText(p.look);
  const out: [string, Record<string, string>][] = [look ? ["t_.made1", { look, slot: p.slot }] : ["t_.made", { slot: p.slot }]];
  for (const [axis, deg] of p.turns) out.push(turnText(axis, deg));
  if (!p.put) out.push(["t_.center", {}]);
  else {
    const { side, depth, parent } = p.put;
    const align = alignText(p.put.align);
    const key = side === null ? "t_.inside" : PUT_KEYS[depth];
    const s: Record<string, string> = { parent };
    if (side !== null) {
      if (depth < 2) s.side = side;
      else s.dir = GAP_WORDS[side];
    }
    if (align) s.align = align;
    out.push([align ? `${key}1` : key, s]);
  }
  if (p.linear) {
    const { count, axis, sign, spacing } = p.linear;
    const sp = Object.entries(SPACING).find(([, v]) => v === spacing)![0];
    out.push(["t_.linear", { count: countText(count), dir: DIR_WORDS[axis][sign > 0 ? 1 : 0], spacing: sp }]);
  }
  if (p.radial) out.push(["t_.radial", { count: countText(p.radial) }]);
  for (const axis of p.mirror) out.push(["t_.mirror", { axis: "xyz"[axis] }]);
  return out;
}

/**
 * Reads one matched Then step into the scenario's part (the inverse of stepsOf). `t_.made`/`made1`
 * start a part; the caller creates it with newPart. Unknown words are ignored.
 */
export function newPart(name: string, key: string, s: Record<string, string>): PartSpec {
  return { name: name.toLowerCase().trim(), slot: (s.slot ?? "primary").toLowerCase().trim(), look: key === "t_.made1" ? parseLook(s.look ?? "") : { size: 0, prop: [0, 0, 0] }, put: null, turns: [], mirror: [] };
}
export function applyStep(p: PartSpec, key: string, s: Record<string, string>): void {
  const turn = parseTurn(key, s[TURN_KEYS[key]?.[1] ?? ""] ?? "");
  if (turn) p.turns.push(turn);
  else if (key === "t_.flip") p.turns.push([0, 180]);
  else if (key === "t_.around") p.turns.push([1, 180]);
  else if (key === "t_.center") p.put = null;
  else if (/^t_\.(into|on|near|far|inside)1?$/.test(key)) {
    const base = key.replace(/1$/, "");
    const depth = base === "t_.inside" ? 0 : PUT_KEYS.indexOf(base);
    const word = (depth < 2 ? s.side : s.dir)?.toLowerCase().trim();
    const side = base === "t_.inside" ? null : depth < 2 ? word : Object.keys(GAP_WORDS).find((k) => GAP_WORDS[k] === word);
    if (side === null || (side && SIDES.includes(side))) {
      p.put = { side: side ?? null, depth, parent: (s.parent ?? "").toLowerCase().trim(), align: key.endsWith("1") ? parseAlign(s.align ?? "") : [0, 0, 0] };
    }
  } else if (key === "t_.radial") p.radial = parseCount(s.count ?? "");
  else if (key === "t_.linear") {
    const d = parseDir(s.dir ?? "");
    const spacing = SPACING[(s.spacing ?? "").toLowerCase().trim()] ?? 1;
    if (d) p.linear = { count: parseCount(s.count ?? ""), ...d, spacing };
  } else if (key === "t_.mirror") {
    const a = "xz".indexOf((s.axis ?? "").toLowerCase().trim());
    if (a >= 0) p.mirror.push(a * 2);
  }
}

// ---------- layout: the renderer's reading of a spec ----------

export interface Laid {
  spec: PartSpec;
  /** The library key the name resolved to (null = default box). */
  key: string | null;
  geo: Geo;
  /** Rotation of the geometry: the turns, then the library posture. */
  m: M3;
  /** Local size (the geometry's own axes). */
  size: V3;
  /** Half extents of the world-axis box (|m| size / 2). */
  half: V3;
  /** Center of the first copy. */
  at: V3;
  copies: { at: V3; m: M3 }[];
  /** Its parent is not an earlier part. */
  orphan: boolean;
}

const abs3 = (r: number[]) => r.map(Math.abs);
/** Local size and world half extents of a part, before it is placed. */
export function shapeAndSize(entry: Entry, p: PartSpec): { geo: Geo; m: M3; size: V3; half: V3 } {
  const rc = entry.r ?? I3;
  const geo: Geo = p.look.shape ? SHAPE_GEO[p.look.shape] : { g: entry.g, p: entry.p };
  const k = 2 ** (STEP * p.look.size);
  const e = entry.e.map((v, i) => v * k * 2 ** (STEP * p.look.prop[i])) as V3;
  // e = |rc| size, rc a permutation: size = |rc|^T e.
  const a = abs3(rc);
  const size = [0, 1, 2].map((j) => a[j] * e[0] + a[3 + j] * e[1] + a[6 + j] * e[2]) as V3;
  const m = mul(turnsMatrix(p.turns), rc);
  return { geo, m, size, half: halfBox(m, size) };
}

/** Center of a part put against its parent (center `at`, half extents `ph`); `half` = its own. */
export function putAt(put: { side: string | null; depth: number; align: V3 }, at: V3, ph: V3, half: V3): V3 {
  const out = at.map((v, i) => v + put.align[i] * 0.5 * ph[i]) as V3;
  if (put.side === null) return out;
  const [ax, sg] = SIDE_AXIS[put.side];
  const gap = GAPS[put.depth] * 2 * Math.max(ph[ax], half[ax]);
  out[ax] = at[ax] + sg * (ph[ax] + (put.depth >= 1 ? half[ax] : 0) + gap);
  return out;
}

/** Every copy of a part: linear repeats, then radial, then mirrors (all through the first part's center). */
export function copiesOf(p: PartSpec, at: V3, m: M3, half: V3): { at: V3; m: M3 }[] {
  let list = [{ at, m }];
  if (p.linear) {
    const { count, axis, sign, spacing } = p.linear;
    const step = sign * spacing * 2 * half[axis];
    list = list.flatMap((c) => Array.from({ length: count }, (_, k) => {
      const a = [...c.at] as V3;
      a[axis] += k * step;
      return { at: a, m: c.m };
    }));
  }
  if (p.radial && p.radial > 1) {
    const n = p.radial;
    list = list.flatMap((c) => Array.from({ length: n }, (_, k) => {
      const r = rot(1, (k * 360) / n);
      return { at: apply(r, c.at), m: mul(r, c.m) };
    }));
  }
  for (const axis of p.mirror) {
    list = list.flatMap((c) => {
      const a = [...c.at] as V3;
      a[axis] = -a[axis];
      return [c, { at: a, m: c.m }];
    });
  }
  return list;
}

/**
 * Where every part goes, then the whole model moved to stand on the ground, its footprint centered
 * on any axis no mirror or ring of copies is tied to. Returns the parts and the world bounds.
 */
export function layout(specs: PartSpec[], lib: Library): { parts: Laid[]; bounds: [V3, V3] } {
  const parts: Laid[] = [];
  const by = new Map<string, Laid>();
  for (const spec of specs) {
    const { entry, key } = resolve(lib, spec.name);
    const { geo, m, size, half } = shapeAndSize(entry, spec);
    const parent = spec.put ? by.get(spec.put.parent) : undefined;
    const at: V3 = spec.put && parent ? putAt(spec.put, parent.at, parent.half, half) : [0, 0, 0];
    const laid: Laid = { spec, key, geo, m, size, half, at, copies: copiesOf(spec, at, m, half), orphan: !!spec.put && !parent };
    parts.push(laid);
    if (!by.has(spec.name)) by.set(spec.name, laid);
  }
  const lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
  for (const p of parts) for (const c of p.copies) {
    const h = halfBox(c.m, p.size);
    for (let i = 0; i < 3; i++) {
      lo[i] = Math.min(lo[i], c.at[i] - h[i]);
      hi[i] = Math.max(hi[i], c.at[i] + h[i]);
    }
  }
  if (!parts.length) return { parts, bounds: [[0, 0, 0], [0, 0, 0]] };
  const locked = new Set(parts.flatMap((p) => [...p.spec.mirror, ...(p.spec.radial && p.spec.radial > 1 ? [0, 2] : [])]));
  const shift: V3 = [locked.has(0) ? 0 : -(lo[0] + hi[0]) / 2, -lo[1], locked.has(2) ? 0 : -(lo[2] + hi[2]) / 2];
  const mv = (v: V3) => v.map((x, i) => x + shift[i]) as V3;
  for (const p of parts) {
    p.at = mv(p.at);
    p.copies = p.copies.map((c) => ({ at: mv(c.at), m: c.m }));
  }
  return { parts, bounds: [mv(lo), mv(hi)] };
}
