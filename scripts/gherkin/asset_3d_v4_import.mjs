// ccore/ThreeJS-3D-GLB-Assets -> asset_3d Gherkin, grammar v4 (asset_3d_v4.ts): no numbers. A part's
// name draws a Three.js object from a library built here from the train split; the text only says how
// the part differs from it (size, proportion and shape words), how it is turned, which earlier part it
// sits against and where along it, and how it repeats.
//
//   1. Each mesh the page's GLB export held (threejs_extract.mjs) keeps its geometry type and the
//      constructor parameters that shape it (cylinder radii, segments, sphere/torus arcs, polyhedron
//      detail). Types three.js cannot rebuild from numbers alone (Extrude, Shape, Tube, Buffer, Lathe,
//      Circle, Ring, Plane) become a box, or a cylinder along a long thin one's axis, as in v3.
//   2. Assets are scaled to a largest side of 1, grounded and centered; materials, symmetry collapse
//      (radial, mirror, linear) and names as in v3, plus: a name shared inside one asset by parts of
//      different shapes is a group's name, so each becomes "<last word of it> <shape noun>" (cart panel,
//      cart rod); l/r name tokens read as left/right; repeats are "second wheel", "third wheel".
//   3. Library: every name, name without left/right, last two words and last word seen in at least
//      --min-assets train assets gets one entry: the most common shape kind and posture among its
//      parts, the per-axis median size, and the geometry of the part nearest that median.
//   4. Each part is fitted against the entry its name resolves to (resolve() in asset_3d_v4.ts, the
//      renderer's own lookup): the rotation words (at most two) that best match its posture, then size
//      and proportion words, then the earlier part, relation and alignment that put it nearest its true
//      center, every choice paying LAMBDA (in fractions of the asset) per word it writes. Positions are
//      the renderer's, so error never compounds down a chain of parts.
//   5. Parts are ranked as in v3 (what each adds that the earlier picks do not cover) and the longest
//      prefix that fits --context is kept, in build order, the anchor (largest part on the mirror
//      planes) first.
// train-split rows -> <out>, validation rows -> <out>-test. grammar.json carries the library.
//
//   node scripts/gherkin/asset_3d_v4_import.mjs [--data data/threejs-glb-assets] [--out training-cache/gherkin-3d-v4-threejs]
//        [--context 1024] [--min-assets 3] [--limit N]
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { parseArgs, loadTokenCounter, an, cap } from "./lib.mjs";
import { COLORS, nearestColor } from "./asset_3d_ir.mjs";
import { writeGrammar } from "./grammar.mjs";
import {
  STEPS, STEP, I3, mul, rot, halfBox, shapeOf, resolve, baseName, stepsOf, layout, putAt, copiesOf, shapeAndSize, SHAPE_GEO,
  SIDES, ORDINALS, AMOUNTS, SPACING, newPart, applyStep, countText, parseCount,
} from "./asset_3d_v4.ts";

const args = parseArgs();
const DATA = args.data ?? "data/threejs-glb-assets";
const OUT = args.out ?? "training-cache/gherkin-3d-v4-threejs";
const CONTEXT = Number(args.context ?? 1024);
const MIN_PARTS = Number(args["min-parts"] ?? 3);
const MIN_ASSETS = Number(args["min-assets"] ?? 3);
const LIMIT = Number(args.limit ?? Infinity);
/** Cost of one written word, in fractions of the asset's largest side. */
const LAMBDA = Number(args.lambda ?? 0.004);
const count = await loadTokenCounter(args.tokenizer, args.hyperfield);
const budget = CONTEXT - 2;

export const KINDS = {
  characters_and_npcs: "character", civilian_characters: "character", fantasy_adventurers: "character", modern_specialists: "character",
  enemies: "enemy", bosses: "enemy", enemies_and_bosses: "enemy",
  companions_and_creatures: "creature", creatures_and_companions: "creature",
  weapons_and_armor: "weapon", weapons_armor_and_equipment: "weapon",
  items_tools_and_pickups: "item", workshop_and_repair: "item", cuisine_and_markets: "item", camping_and_travel: "item",
  laboratory_and_medical: "item", museum_and_field_research: "item",
  props_and_furniture: "furniture", furniture_and_interiors: "furniture", household_appliances: "furniture",
  air_and_space_transport: "vehicle", watercraft: "vehicle", ground_transport: "vehicle",
  modular_architecture: "building", underwater_structures: "building",
  interactive_objects: "prop", puzzle_and_gameplay_markers: "prop", traps_and_hazards: "prop", festivals_and_ceremonies: "prop",
  sports_and_playgrounds: "prop", fitness_and_rehabilitation: "prop", urban_services: "prop", battlefield_scenery: "prop", farming_and_homestead: "prop",
  nature_and_environment: "nature", nature_and_garden: "nature",
  industrial_machinery: "machine", robots_and_constructs: "machine", electronics_and_optics: "machine",
  musical_instruments: "instrument",
};

// ---------- matrices (row-major 3x3, as asset_3d_v4.ts) ----------
const col = (m, j) => [m[j], m[3 + j], m[6 + j]];
const T = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
const matDist = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** The proper signed permutation nearest m. */
function nearestPerm(m) {
  const used = new Set(), p = new Array(9).fill(0);
  const cells = [];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cells.push([Math.abs(m[3 * i + j]), i, j]);
  cells.sort((a, b) => b[0] - a[0]);
  const cols = new Set();
  for (const [, i, j] of cells) {
    if (used.has(i) || cols.has(j)) continue;
    used.add(i);
    cols.add(j);
    p[3 * i + j] = m[3 * i + j] < 0 ? -1 : 1;
  }
  const det = p[0] * (p[4] * p[8] - p[5] * p[7]) - p[1] * (p[3] * p[8] - p[5] * p[6]) + p[2] * (p[3] * p[7] - p[4] * p[6]);
  if (det < 0) {
    // Flip the weakest column.
    let wj = 0, wv = Infinity;
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) if (p[3 * i + j] && Math.abs(m[3 * i + j]) < wv) [wj, wv] = [j, Math.abs(m[3 * i + j])];
    for (let i = 0; i < 3; i++) p[3 * i + wj] = -p[3 * i + wj];
  }
  return p;
}
const isI = (m) => m.every((v, i) => v === I3[i]);

// ---------- mesh -> part ----------
const POLY = new Set(["IcosahedronGeometry", "DodecahedronGeometry", "OctahedronGeometry", "TetrahedronGeometry"]);
const ONTO_Y = { 0: { R: rot(2, -90), perm: [1, 0, 2] }, 1: { R: I3, perm: [0, 1, 2] }, 2: { R: rot(0, 90), perm: [0, 2, 1] } };
const r3 = (v) => Math.round(v * 1000) / 1000;
const segs = (v, lo, hi) => (v === undefined ? undefined : Math.max(lo, Math.min(hi, Math.round(v))));
const pick = (o) => {
  const out = Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && Number.isFinite(v)));
  return Object.keys(out).length ? out : undefined;
};
const TAU = 2 * Math.PI;
/** Shape parameters worth keeping (defaults dropped), sizes as ratios. */
function geoOf(t, p) {
  switch (t) {
    case "BoxGeometry": case "RoundedBoxGeometry": case "PlaneGeometry":
      return { g: "Box" };
    case "SphereGeometry":
      return { g: "Sphere", p: pick({
        widthSegments: (p.widthSegments ?? 32) < 16 ? segs(p.widthSegments, 3, 64) : undefined,
        heightSegments: (p.heightSegments ?? 16) < 12 ? segs(p.heightSegments, 2, 64) : undefined,
        phiLength: (p.phiLength ?? TAU) < TAU - 0.01 ? r3(p.phiLength) : undefined,
        phiStart: (p.phiLength ?? TAU) < TAU - 0.01 && p.phiStart ? r3(p.phiStart) : undefined,
        thetaStart: p.thetaStart ? r3(p.thetaStart) : undefined,
        thetaLength: (p.thetaLength ?? Math.PI) < Math.PI - 0.01 ? r3(p.thetaLength) : undefined,
      }) };
    case "IcosahedronGeometry": case "DodecahedronGeometry": case "OctahedronGeometry": case "TetrahedronGeometry":
      return { g: t.replace("Geometry", ""), p: pick({ detail: p.detail ? Math.min(3, p.detail) : undefined }) };
    case "CylinderGeometry": {
      const rt = p.radiusTop ?? 1, rb = p.radiusBottom ?? 1, mx = Math.max(rt, rb, 1e-9);
      return { g: "Cylinder", p: pick({
        radiusTop: Math.abs(rt - rb) > 0.01 * mx ? r3(rt / mx) : undefined,
        radiusBottom: Math.abs(rt - rb) > 0.01 * mx ? r3(rb / mx) : undefined,
        radialSegments: (p.radialSegments ?? 32) < 16 ? segs(p.radialSegments, 3, 64) : undefined,
        thetaLength: (p.thetaLength ?? TAU) < TAU - 0.01 ? r3(p.thetaLength) : undefined,
      }) };
    }
    case "ConeGeometry":
      return { g: "Cone", p: pick({
        radialSegments: (p.radialSegments ?? 32) < 16 ? segs(p.radialSegments, 3, 64) : undefined,
        thetaLength: (p.thetaLength ?? TAU) < TAU - 0.01 ? r3(p.thetaLength) : undefined,
      }) };
    case "CapsuleGeometry": {
      const r = p.radius ?? 1, l = p.length ?? p.height ?? 1;
      return { g: "Capsule", p: pick({ radius: 1, length: r3(l / Math.max(r, 1e-9)) }) };
    }
    case "TorusGeometry": {
      const r = p.radius ?? 1;
      return { g: "Torus", p: pick({
        radius: 1, tube: r3((p.tube ?? 0.4) / Math.max(r, 1e-9)),
        radialSegments: (p.radialSegments ?? 12) < 8 ? segs(p.radialSegments, 3, 64) : undefined,
        tubularSegments: (p.tubularSegments ?? 48) < 16 ? segs(p.tubularSegments, 3, 64) : undefined,
        arc: (p.arc ?? TAU) < TAU - 0.01 ? r3(p.arc) : undefined,
      }) };
    }
    case "TorusKnotGeometry":
      return { g: "Torus" };
  }
  return null;
}

function meshToPart(m) {
  const e = m.matrix; // column-major 4x4
  let cols = [[e[0], e[1], e[2]], [e[4], e[5], e[6]], [e[8], e[9], e[10]]];
  const scale = cols.map((c) => Math.hypot(...c));
  if (scale.some((s) => s < 1e-6)) return null;
  cols = cols.map((c, i) => c.map((v) => v / scale[i]));
  const det = cols[0][0] * (cols[1][1] * cols[2][2] - cols[1][2] * cols[2][1]) - cols[1][0] * (cols[0][1] * cols[2][2] - cols[0][2] * cols[2][1]) + cols[2][0] * (cols[0][1] * cols[1][2] - cols[0][2] * cols[1][1]);
  if (det < 0) cols[0] = cols[0].map((v) => -v); // mirrored mesh: keep a proper rotation
  const Rm = [0, 1, 2].flatMap((r) => [cols[0][r], cols[1][r], cols[2][r]]);
  const [lo, hi] = m.bbox;
  const ext = [0, 1, 2].map((i) => (hi[i] - lo[i]) * scale[i]);
  const lc = [0, 1, 2].map((i) => (lo[i] + hi[i]) / 2);
  const at = [0, 1, 2].map((r) => e[r] * lc[0] + e[4 + r] * lc[1] + e[8 + r] * lc[2] + e[12 + r]);
  const t = m.type, p = m.params ?? {};
  let geo = geoOf(t, p), onto = ONTO_Y[1];
  if (!geo) {
    const flat = [0, 1, 2].reduce((b, i) => (ext[i] < ext[b] ? i : b), 2);
    if (t === "LatheGeometry") geo = { g: "Cylinder" };
    else if (t === "CircleGeometry" || t === "RingGeometry") {
      geo = { g: "Cylinder" };
      onto = ONTO_Y[flat];
    } else {
      // Extrude/Shape/Tube/Buffer...: a box, or a cylinder along the long axis of a long thin one.
      const order = [0, 1, 2].sort((a, b) => ext[b] - ext[a]);
      geo = { g: "Box" };
      if (ext[order[0]] > 2.5 * ext[order[1]] && ext[order[1]] < 1.6 * ext[order[2]]) {
        geo = { g: "Cylinder" };
        onto = ONTO_Y[order[0]];
      }
    }
  }
  const size = onto.perm.map((i) => Math.max(1e-4, ext[i]));
  return { geo, R: mul(Rm, onto.R), size, at, material: m.material, names: m.names };
}

// ---------- materials (as v3) ----------
const hex2rgb = (h) => [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
const rgb2hex = (c) => "#" + c.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("");
function hsl([r, g, b]) {
  r /= 255; g /= 255; b /= 255;
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2, d = mx - mn;
  if (!d) return [0, 0, l];
  const s = d / (1 - Math.abs(2 * l - 1));
  const h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [(h * 60 + 360) % 360, s, l];
}
function finishOf(mt) {
  let color = hex2rgb(mt.color ?? "cccccc");
  if (mt.map) color = color.map((v, i) => (v * mt.map[i]) / 255);
  if (mt.vcolor) color = color.map((v, i) => (v * mt.vcolor[i]) / 255);
  const em = mt.emissive ? hex2rgb(mt.emissive) : [0, 0, 0];
  const glow = (Math.max(...em) / 255) * (mt.emissiveIntensity ?? 1);
  const rough = mt.roughness ?? 0.6, metal = mt.metalness ?? 0;
  let finish;
  if (glow > 0.35) {
    finish = "glowing";
    if (Math.max(...color) < 90 || glow > 1) color = em;
  } else if ((mt.transmission ?? 0) > 0.3 || (mt.transparent && mt.opacity < 0.85)) finish = "glassy";
  else if (metal >= 0.6) finish = rough < 0.3 ? "polished" : "metallic";
  else {
    const [h, s, l] = hsl(color);
    if (mt.map && h >= 12 && h <= 45 && s > 0.25 && l < 0.7) finish = "wooden";
    else if (mt.map && s < 0.15 && rough > 0.75) finish = "stone";
    else finish = rough < 0.35 ? "glossy" : rough > 0.75 ? "matte" : "satin";
  }
  return { finish, color: nearestColor(rgb2hex(color)) };
}

// ---------- names ----------
const GENERIC = new Set(["mesh", "group", "root", "asset", "model", "object", "geo", "geometry", "part", "node", "pivot", "obj", "scene", "export"]);
const SHORT = { l: "left", r: "right" };
/** A name chain's first usable name as words (at most 3), or "". */
function nameOf(names, title) {
  for (const raw of names) {
    const words = raw.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_\-.:/]+/g, " ").replace(/\d+/g, " ").toLowerCase()
      .split(/\s+/).map((w) => SHORT[w] ?? w).filter((w) => w.length > 1 && /^[a-z]+$/.test(w) && !GENERIC.has(w) && !ORDINALS.includes(w));
    const name = words.slice(-3).join(" ");
    if (name && name !== title) return name;
  }
  return "";
}
/** A noun for a part's shape, for parts named only by their group. */
function noun(p) {
  const { cls, axis } = shapeOf(p.geo);
  const so = [...p.size].sort((a, b) => b - a);
  if (cls === "boxy") return so[2] < 0.25 * so[0] && so[1] > 0.4 * so[0] ? "panel" : so[0] > 3 * so[1] ? "beam" : "block";
  if (cls === "cylindrical") {
    const ax = p.size[axis], rad = Math.max(...p.size.filter((_, i) => i !== axis));
    return ax > 3 * rad ? "rod" : ax < 0.4 * rad ? "disc" : "drum";
  }
  return { round: "ball", domed: "dome", faceted: "chunk", pointed: "spike", ring: "ring" }[cls];
}
const sameShape = (a, b) => {
  if (shapeOf(a.geo).cls !== shapeOf(b.geo).cls) return false;
  const sa = [...a.size].sort((x, y) => x - y), sb = [...b.size].sort((x, y) => x - y);
  return sa.every((v, i) => Math.max(v, sb[i]) < 2.5 * Math.min(v, sb[i]) + 1e-6);
};

// ---------- symmetry (v3's collapse, on rotation matrices) ----------
const FLIP = { x: [-1, 0, 0, 0, 1, 0, 0, 0, 1], z: [1, 0, 0, 0, 1, 0, 0, 0, -1] };
function collapse(parts, tol) {
  const key = (p) => `${p.geo.g}|${JSON.stringify(p.geo.p ?? {})}|${p.slot}|${p.size.map((v) => Math.round(v / tol)).join(",")}`;
  const near = (a, b) => dist(a, b) < tol;
  const groups = () => {
    const g = new Map();
    for (const p of parts) {
      if (p.gone) continue;
      const k = `${key(p)}|${(p.mirror ?? []).join("")}|${p.radial ?? ""}|${p.linear ? "L" : ""}`;
      g.set(k, [...(g.get(k) ?? []), p]);
    }
    return [...g.values()].filter((v) => v.length > 1);
  };
  const R2D = 180 / Math.PI;
  for (const g of groups()) {
    const free = g.filter((p) => !p.gone && !p.mirror && Math.hypot(p.at[0], p.at[2]) > tol);
    const byRing = new Map();
    for (const p of free) {
      const k = `${Math.round(p.at[1] / tol)}|${Math.round(Math.hypot(p.at[0], p.at[2]) / tol)}`;
      byRing.set(k, [...(byRing.get(k) ?? []), p]);
    }
    for (const ring of byRing.values()) {
      const n = ring.length;
      if (n < 3) continue;
      const a0 = ring[0], step = 360 / n;
      const ang = (p) => Math.atan2(-p.at[2], p.at[0]) * R2D;
      const ks = ring.map((p) => {
        const d = ((ang(p) - ang(a0)) % 360 + 360) % 360;
        const k = Math.round(d / step);
        const fits = Math.abs(d - k * step) < 4 && matDist(p.R, mul(rot(1, k * step), a0.R)) < 0.12;
        return fits ? k % n : -1;
      });
      if (ks.includes(-1) || new Set(ks).size !== n) continue;
      a0.radial = n;
      for (const p of ring.slice(1)) p.gone = true;
    }
  }
  for (const axis of ["x", "z"]) {
    const i = axis === "x" ? 0 : 2;
    const F = FLIP[axis];
    for (const g of groups()) {
      for (const p of g) {
        if (p.gone || p.radial || p.at[i] <= tol / 2) continue;
        const want = [...p.at];
        want[i] = -want[i];
        const fr = mul(mul(F, p.R), F);
        const q = g.find((o) => o !== p && !o.gone && near(o.at, want) && matDist(o.R, fr) < 0.12);
        if (!q) continue;
        q.gone = true;
        p.mirror = [...(p.mirror ?? []), i];
      }
    }
  }
  for (const g of groups()) {
    for (const ax of [0, 1, 2]) {
      const others = [0, 1, 2].filter((i) => i !== ax);
      const lines = new Map();
      for (const p of g) {
        if (p.gone || p.radial || p.linear) continue;
        const k = others.map((i) => Math.round(p.at[i] / tol)).join("|") + "|" + p.R.map((v) => Math.round(v * 10)).join(",");
        lines.set(k, [...(lines.get(k) ?? []), p]);
      }
      for (const line of lines.values()) {
        if (line.length < 3) continue;
        line.sort((a, b) => a.at[ax] - b.at[ax]);
        const step = (line.at(-1).at[ax] - line[0].at[ax]) / (line.length - 1);
        if (step < tol || !line.every((p, k) => Math.abs(p.at[ax] - (line[0].at[ax] + k * step)) < tol / 2)) continue;
        line[0].linear = { count: line.length, axis: ax, step };
        for (const p of line.slice(1)) p.gone = true;
      }
    }
  }
  return parts.filter((p) => !p.gone);
}

// ---------- one asset, before the library ----------
const SLOTS = ["primary", "secondary", "accent", "trim", "detail", "highlight"];
const volOf = (p) => p.size[0] * p.size[1] * p.size[2];
function bound(ps) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const p of ps) {
    const h = halfBox(p.R, p.size);
    for (let i = 0; i < 3; i++) {
      lo[i] = Math.min(lo[i], p.at[i] - h[i]);
      hi[i] = Math.max(hi[i], p.at[i] + h[i]);
    }
  }
  return [lo, hi];
}
function prepare(rec) {
  let parts = rec.meshes.map(meshToPart).filter(Boolean);
  if (parts.length < MIN_PARTS) return { skip: "few meshes" };
  // A preview ground plane: flat, at the bottom, much wider than everything else.
  parts = parts.filter((p) => {
    const rest = parts.filter((q) => q !== p);
    if (!rest.length) return true;
    const [lo, hi] = bound(rest), [plo, phi] = bound([p]);
    const flat = phi[1] - plo[1] < 0.02 * Math.max(phi[0] - plo[0], phi[2] - plo[2]);
    return !(flat && plo[1] <= lo[1] + 0.05 && phi[0] - plo[0] > 1.5 * (hi[0] - lo[0]) && phi[2] - plo[2] > 1.5 * (hi[2] - lo[2]));
  });
  const [lo, hi] = bound(parts);
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  if (!(span > 0)) return { skip: "empty" };
  const c = [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2];
  for (const p of parts) {
    p.at = p.at.map((v, i) => (v - c[i]) / span);
    p.size = p.size.map((v) => Math.max(0.002, v / span));
  }
  const weight = new Map();
  for (const p of parts) {
    p.mat = finishOf(p.material);
    const k = `${p.mat.finish} ${p.mat.color}`;
    weight.set(k, (weight.get(k) ?? 0) + volOf(p));
  }
  const kept = [...weight.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k]) => k);
  const rgb = (name) => hex2rgb(COLORS[name].slice(1));
  for (const p of parts) {
    let k = `${p.mat.finish} ${p.mat.color}`;
    if (!kept.includes(k)) {
      const d = (cand) => {
        const [f2, c2] = cand.split(" ");
        const a = rgb(p.mat.color), b = rgb(c2);
        return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) + (f2 === p.mat.finish ? 0 : 60);
      };
      k = kept.reduce((best, cand) => (d(cand) < d(best) ? cand : best), kept[0]);
    }
    p.slot = SLOTS[kept.indexOf(k)];
  }
  const tol = 0.012;
  parts = collapse(parts, tol);
  // Names: a name shared by parts of different shapes belongs to their group.
  const title = rec.title.trim().replace(/\s+/g, " ").toLowerCase();
  for (const p of parts) p.cand = nameOf(p.names, title);
  const byCand = new Map();
  for (const p of parts) byCand.set(p.cand, [...(byCand.get(p.cand) ?? []), p]);
  for (const [cand, ps] of byCand) {
    const group = !cand || ps.some((p) => !sameShape(p, ps[0]));
    for (const p of ps) {
      let n = group ? `${cand.split(" ").at(-1) ?? ""} ${noun(p)}`.trim() : cand;
      if (p.mirror?.includes(0)) n = n.replace(/\b(left|right)\b\s*/g, "").trim() || noun(p);
      p.base = n;
    }
  }
  parts.forEach((p, i) => {
    p.order = i;
    p.copies = (p.radial ?? 1) * (p.linear?.count ?? 1) * 2 ** (p.mirror?.length ?? 0);
    const h = halfBox(p.R, p.size);
    p.boxes = copiesOf({ radial: p.radial, linear: p.linear && { count: p.linear.count, axis: p.linear.axis, sign: 1, spacing: p.linear.step / (2 * h[p.linear.axis]) }, mirror: p.mirror ?? [] }, p.at, p.R, h)
      .map((cp) => [cp.at.map((v, k) => v - h[k]), cp.at.map((v, k) => v + h[k])]);
  });
  return { id: rec.id, split: rec.split, kind: KINDS[rec.domain] ?? "prop", title, materials: kept.map((k, i) => [SLOTS[i], ...k.split(" ")]), parts };
}

// ---------- library ----------
/** The keys a base name can be looked up under (resolve()'s order). */
function keysOf(base) {
  const w = base.split(" ").filter((x) => x !== "left" && x !== "right");
  return [...new Set([base, w.join(" "), w.slice(-2).join(" "), w.slice(-1).join(" ")].filter(Boolean))];
}
/** Posture class of a part: which world axis its distinguished axis lies along (and which way, when it points). */
function postureKey(p) {
  const { cls, axis, dir } = shapeOf(p.geo);
  if (axis < 0) return cls;
  const v = col(p.R, axis);
  const a = [0, 1, 2].reduce((b, i) => (Math.abs(v[i]) > Math.abs(v[b]) ? i : b), 0);
  return `${cls}|${a}${dir ? (v[a] * dir > 0 ? "+" : "-") : ""}`;
}
function buildLibrary(assets) {
  const by = new Map();
  for (const a of assets) for (const p of a.parts) for (const k of keysOf(p.base)) {
    const e = by.get(k) ?? { assets: new Set(), parts: [] };
    e.assets.add(a.id);
    e.parts.push({ p, asset: a.id });
    by.set(k, e);
  }
  const lib = {};
  for (const [k, { assets: ids, parts }] of [...by].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    if (ids.size < MIN_ASSETS) continue;
    // One vote per asset, split over its parts with this key.
    const per = new Map();
    for (const { asset } of parts) per.set(asset, (per.get(asset) ?? 0) + 1);
    const votes = new Map();
    for (const { p, asset } of parts) {
      const pk = postureKey(p);
      votes.set(pk, (votes.get(pk) ?? 0) + 1 / per.get(asset));
    }
    const best = [...votes].sort((a, b) => b[1] - a[1])[0][0];
    const group = parts.filter(({ p }) => postureKey(p) === best).map(({ p }) => {
      const P = nearestPerm(p.R);
      const a = P.map(Math.abs);
      const e = [0, 1, 2].map((i) => a[3 * i] * p.size[0] + a[3 * i + 1] * p.size[1] + a[3 * i + 2] * p.size[2]);
      return { p, P, e };
    });
    const med = [0, 1, 2].map((i) => {
      const v = group.map((g) => g.e[i]).sort((x, y) => x - y);
      return v[v.length >> 1];
    });
    const far = (g) => g.e.reduce((s, v, i) => s + Math.abs(Math.log(v / med[i])), 0);
    const m = group.reduce((b, g) => (far(g) < far(b) ? g : b), group[0]);
    const { cls } = shapeOf(m.p.geo);
    // Boxes, balls and polyhedra stand as they are: only the shapes with an axis keep a posture.
    const r = ["boxy", "round", "faceted"].includes(cls) ? I3 : m.P;
    lib[k] = { g: m.p.geo.g, ...(m.p.geo.p ? { p: m.p.geo.p } : {}), ...(isI(r) ? {} : { r }), e: med.map((v) => Math.round(v * 10000) / 10000) };
  }
  return lib;
}

// ---------- fitting one part's words ----------
/** Rotation word lists the writer may use: none, one, or two on different axes. */
const TURNS = (() => {
  const one = [];
  for (let axis = 0; axis < 3; axis++) for (const [, d] of AMOUNTS) one.push([axis, d], [axis, -d]);
  one.push([0, 180], [1, 180]);
  const out = [[]];
  for (const a of one) out.push([a]);
  for (const a of one) for (const b of one) if (a[0] !== b[0]) out.push([a, b]);
  return out.map((t) => ({ turns: t, m: t.reduce((m, [ax, d]) => mul(rot(ax, d), m), I3) }));
})();

/** Rotation words, look and local size for a part against its library entry. */
function fitShape(p, entry) {
  const inst = shapeOf(p.geo);
  const shape = shapeOf(entry).cls === inst.cls ? undefined : inst.cls;
  const geo = shape ? SHAPE_GEO[shape] : { g: entry.g, p: entry.p };
  const rend = shapeOf(geo);
  const rc = entry.r ?? I3;
  const so = [...p.size].sort((a, b) => a - b);
  const ball = inst.cls === "round" && so[2] < 1.2 * so[0];
  let best = null;
  for (const c of ball ? [TURNS[0]] : TURNS) {
    const F = mul(c.m, rc);
    let err = 0;
    if (rend.axis >= 0 && inst.axis >= 0) {
      const vr = col(F, rend.axis).map((v) => v * (rend.dir || 1)), vi = col(p.R, inst.axis).map((v) => v * (inst.dir || 1));
      const d1 = dist(vr, vi), d2 = Math.hypot(vr[0] + vi[0], vr[1] + vi[1], vr[2] + vi[2]);
      err = ((rend.dir && inst.dir) ? d1 : Math.min(d1, d2)) * p.size[inst.axis] / 2;
    } else {
      for (let j = 0; j < 3; j++) {
        const vi = col(p.R, j);
        let m = Infinity;
        for (let k = 0; k < 3; k++) {
          const vr = col(F, k);
          m = Math.min(m, dist(vr, vi), Math.hypot(vr[0] + vi[0], vr[1] + vi[1], vr[2] + vi[2]));
        }
        err += m * p.size[j] / 2;
      }
    }
    const cost = err + LAMBDA * c.turns.length * 2;
    if (!best || cost < best.cost) best = { cost, err, c, F };
  }
  // Pair the rendered geometry's axes with the part's: the axis with the axis, then by alignment.
  const M = mul(T(best.F), p.R);
  const pairs = new Map(), usedJ = new Set();
  if (rend.axis >= 0 && inst.axis >= 0) {
    pairs.set(rend.axis, inst.axis);
    usedJ.add(inst.axis);
  }
  const cells = [];
  for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) cells.push([Math.abs(M[3 * k + j]), k, j]);
  cells.sort((a, b) => b[0] - a[0]);
  for (const [, k, j] of cells) if (!pairs.has(k) && !usedJ.has(j)) {
    pairs.set(k, j);
    usedJ.add(j);
  }
  const target = [0, 1, 2].map((k) => p.size[pairs.get(k)]);
  const a = rc.map(Math.abs);
  const et = [0, 1, 2].map((i) => a[3 * i] * target[0] + a[3 * i + 1] * target[1] + a[3 * i + 2] * target[2]);
  const lr = et.map((v, i) => Math.log2(v / entry.e[i]) / STEP);
  const size = Math.max(-3, Math.min(3, Math.round((lr[0] + lr[1] + lr[2]) / 3)));
  const prop = lr.map((v) => {
    const q = v - size;
    return Math.abs(q) < 0.5 ? 0 : Math.sign(q) * (Math.abs(q) < 1.5 ? 1 : 2);
  });
  return { look: { size, prop, ...(shape ? { shape } : {}) }, turns: best.c.turns, rotErr: best.err };
}

/** Best relation to an earlier laid part, as asset_3d_v4.ts putAt reads it. */
function fitPut(target, half, laid) {
  let best = null;
  const levels = (v) => (Math.abs(v) < 0.25 ? 0 : Math.sign(v) * (Math.abs(v) < 0.75 ? 1 : 2));
  for (const q of laid) {
    const f = [0, 1, 2].map((i) => (target[i] - q.at[i]) / Math.max(1e-6, q.half[i]));
    const align = f.map(levels);
    for (const side of [null, ...SIDES]) {
      const ax = side === null ? -1 : SIDES.indexOf(side) < 2 ? 1 : SIDES.indexOf(side) < 4 ? 2 : 0;
      const al = align.map((v, i) => (i === ax ? 0 : v));
      for (const depth of side === null ? [0] : [0, 1, 2, 3]) {
        const put = { side, depth, align: al };
        const at = putAt(put, q.at, q.half, half);
        const err = dist(at, target);
        const words = (side === null ? 3 : [3, 2, 1, 2][depth]) + al.filter(Boolean).length * 1.5;
        const cost = err + LAMBDA * words;
        if (!best || cost < best.cost) best = { cost, err, put: { ...put, parent: q.name }, at };
      }
    }
  }
  return best;
}

/** Specs for picked parts (in build order) + the fit errors, against `lib`. */
function fitAsset(asset, ps, lib) {
  const tol = 0.012;
  const needX = ps.some((p) => p.mirror?.includes(0) || p.radial), needZ = ps.some((p) => p.mirror?.includes(2) || p.radial);
  const ok = (p) => (!needX || Math.abs(p.at[0]) < tol) && (!needZ || Math.abs(p.at[2]) < tol);
  const anchors = ps.filter(ok);
  const anchor = (anchors.length ? anchors : ps).reduce((b, p) => (volOf(p) > volOf(b) ? p : b));
  const order = [anchor, ...ps.filter((p) => p !== anchor)];
  // Names: base, then "second <base>", "third <base>"...
  const seen = new Map();
  const named = [];
  for (const p of order) {
    const k = seen.get(p.base) ?? 0;
    if (k > ORDINALS.length) continue;
    seen.set(p.base, k + 1);
    named.push({ p, name: k ? `${ORDINALS[k - 1]} ${p.base}` : p.base });
  }
  const origin = anchor.at;
  const laid = [], specs = [], errs = [];
  for (const { p, name } of named) {
    const { entry, key } = resolve(lib, name);
    const shape = fitShape(p, entry);
    const spec = { name, slot: p.slot, look: shape.look, put: null, turns: shape.turns, mirror: [...(p.mirror ?? [])] };
    const { half } = shapeAndSize(entry, spec);
    const target = p.at.map((v, i) => v - origin[i]);
    let at = [0, 0, 0];
    if (laid.length) {
      const b = fitPut(target, half, laid);
      spec.put = b.put;
      at = b.at;
    }
    if (p.radial) spec.radial = parseCount(countText(p.radial));
    if (p.linear) {
      const own = 2 * half[p.linear.axis];
      const ratio = Math.abs(p.linear.step) / Math.max(1e-6, own);
      const sp = Object.entries(SPACING).reduce((b, e) => (Math.abs(Math.log(e[1] / ratio)) < Math.abs(Math.log(b[1] / ratio)) ? e : b));
      spec.linear = { count: parseCount(countText(p.linear.count)), axis: p.linear.axis, sign: Math.sign(p.linear.step) || 1, spacing: sp[1] };
    }
    specs.push(spec);
    laid.push({ name, at, half });
    const th = halfBox(p.R, p.size);
    const inter = [0, 1, 2].reduce((v, i) => v * Math.max(0, Math.min(at[i] + half[i], target[i] + th[i]) - Math.max(at[i] - half[i], target[i] - th[i])), 1);
    const vr = 8 * half[0] * half[1] * half[2], vt = 8 * th[0] * th[1] * th[2];
    errs.push({ center: dist(at, target), iou: inter / (vr + vt - inter), rot: shape.rotErr, hit: key === baseName(name), fallback: key === null });
  }
  return { specs, errs };
}

// ---------- text ----------
function textOf(asset, specs) {
  const fill = (key, s) => STEPS[key].replace(/\{(\w+)\}/g, (_, k) => {
    if (s[k] === undefined) throw new Error(`${key}: slot {${k}} unset`);
    return String(s[k]);
  });
  const used = asset.materials.filter(([slot]) => specs.some((p) => p.slot === slot));
  const head = [fill("h.feature", { name: cap(asset.title) }), `  ${fill("h.pitch", { kind: asset.kind, thing: an(asset.title) })}`];
  const bg = [`  ${fill("h.background", {})}`, ...used.map(([slot, finish, color], i) => `    ${i ? "And" : "Given"} ${fill("g.material", { slot, finish, color })}`)];
  const rules = specs.map((p) => [
    `  ${fill("t.part", { part: p.name })}`,
    ...stepsOf(p).map(([k, s], i) => `    ${i ? "And" : "Then"} ${fill(k, s)}`),
  ]);
  return [head, bg, ...rules].map((x) => x.join("\n")).join("\n\n");
}

/** Reads a unit's text back the way the renderer does (grammar keys by exact template match). */
const MATCHERS = Object.entries(STEPS).map(([key, t]) => {
  const names = [];
  const src = t.split(/(\{\w+\})/).map((s) => (/^\{\w+\}$/.test(s) ? (names.push(s.slice(1, -1)), "(.+?)") : s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))).join("");
  return { key, names, re: new RegExp(`^${src}$`), weight: t.replace(/\{\w+\}/g, "").length };
}).sort((a, b) => b.weight - a.weight);
function readBack(text) {
  const specs = [];
  let name = null, cur = null;
  for (const raw of text.split("\n")) {
    const title = /^Scenario: Add the (.+)$/.exec(raw.trim());
    if (title) {
      [name, cur] = [title[1], null];
      continue;
    }
    const line = raw.trim().replace(/^(Given|When|Then|And) /, "");
    const m = MATCHERS.map((t) => [t, t.re.exec(line)]).find(([, r]) => r);
    if (!m) continue;
    const [t, r] = m;
    const s = Object.fromEntries(t.names.map((n, i) => [n, r[i + 1]]));
    if (t.key === "t_.made" || t.key === "t_.made1") specs.push((cur = newPart(name, t.key, s)));
    else if (cur && t.key.startsWith("t_.")) applyStep(cur, t.key, s);
  }
  return specs;
}

// ---------- one asset, with the library ----------
const boxVol = ([lo, hi]) => (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
const inter = ([a0, a1], [b0, b1]) => [0, 1, 2].reduce((v, i) => v * Math.max(0, Math.min(a1[i], b1[i]) - Math.max(a0[i], b0[i])), 1);
function convert(asset, lib) {
  // v3's ranking: the part showing the most that the picks so far do not cover.
  const covered = (p, picked) => {
    const own = p.boxes.reduce((s, b) => s + boxVol(b), 0) || 1e-12;
    let hit = 0;
    for (const b of p.boxes) for (const q of picked) for (const c of q.boxes) hit += inter(b, c);
    return Math.min(1, hit / own);
  };
  const area = (p) => { const [x, y, z] = p.size; return Math.max(x * y, y * z, x * z); };
  const pool = [...asset.parts], ranked = [];
  while (pool.length) {
    let bi = 0, bs = -Infinity;
    for (let i = 0; i < pool.length; i++) {
      const s = area(pool[i]) * Math.sqrt(pool[i].copies) * (1 - covered(pool[i], ranked));
      if (s > bs) [bi, bs] = [i, s];
    }
    ranked.push(pool.splice(bi, 1)[0]);
  }
  const write = (k) => {
    const ps = ranked.slice(0, k).sort((a, b) => a.order - b.order);
    const fit = fitAsset(asset, ps, lib);
    const text = textOf(asset, fit.specs);
    return { ...fit, text, tokens: count(text) };
  };
  // Longest prefix of the ranking that fits.
  let lo = 0, hi = ranked.length, best = null;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    const w = write(mid);
    if (w.tokens <= budget) [lo, best] = [mid, w];
    else hi = mid - 1;
  }
  if (!best || lo < MIN_PARTS) return { skip: "too long" };
  return { best, parts: best.specs.length, dropped: ranked.length - best.specs.length };
}

/** JSON with sorted keys and no undefined members, for comparing parsed parts. */
function canon(v) {
  if (Array.isArray(v)) return `[${v.map(canon).join(",")}]`;
  if (v && typeof v === "object") return `{${Object.keys(v).filter((k) => v[k] !== undefined).sort().map((k) => `${k}:${canon(v[k])}`).join(",")}}`;
  return JSON.stringify(v === 0 ? 0 : v);
}

// ---------- run ----------
const t0 = Date.now();
const lines = fs.readFileSync(path.join(DATA, "scenes.jsonl"), "utf8").split("\n").filter(Boolean).slice(0, LIMIT);
const prepared = [], skipped = {};
for (const l of lines) {
  const rec = JSON.parse(l);
  let a;
  try {
    a = prepare(rec);
  } catch (e) {
    a = { skip: `error: ${e.message.split("\n")[0]}` };
  }
  if (a.skip) skipped[a.skip] = (skipped[a.skip] ?? 0) + 1;
  else prepared.push(a);
}
const lib = buildLibrary(prepared.filter((a) => a.split !== "validation"));
console.log(`prepared ${prepared.length} assets in ${((Date.now() - t0) / 1000).toFixed(0)} s; library ${Object.keys(lib).length} names`);

const sets = { train: [], validation: [] };
const acc = { train: [], validation: [] };
const stats = { assets: lines.length, kept: 0, skipped, parts: 0, dropped: 0, by_kind: {} };
let checked = 0;
for (const asset of prepared) {
  let r;
  try {
    r = convert(asset, lib);
  } catch (e) {
    r = { skip: `error: ${e.message.split("\n")[0]}` };
  }
  if (r.skip) {
    stats.skipped[r.skip] = (stats.skipped[r.skip] ?? 0) + 1;
    continue;
  }
  const split = asset.split === "validation" ? "validation" : "train";
  const { text, tokens, specs, errs } = r.best;
  // The text must read back to the same parts (the renderer's view), for every asset.
  const back = readBack(text);
  if (canon(back) !== canon(specs)) {
    if (checked++ < 3) {
      const i = Math.max(0, back.findIndex((b, k) => canon(b) !== canon(specs[k])));
      console.error(`${asset.id}: part ${i} reads back differently\n  ${canon(back[i])}\n  ${canon(specs[i])}`);
    }
    stats.skipped["reads back differently"] = (stats.skipped["reads back differently"] ?? 0) + 1;
    continue;
  }
  const out = layout(back, lib);
  stats.kept++;
  stats.parts += r.parts;
  stats.dropped += r.dropped;
  stats.by_kind[asset.kind] = (stats.by_kind[asset.kind] ?? 0) + 1;
  acc[split].push(...errs);
  sets[split].push({
    repo: "threejs-glb-assets", file: `${asset.kind}/${asset.id}`, kind: asset.kind, domain: `${asset.kind}:${asset.title}`, tokens, text, source: asset.id,
    bounds: out.bounds.map((v) => v.map((x) => Math.round(x * 10000) / 10000)),
  });
}

const mean = (xs) => (xs.length ? xs.reduce((s, v) => s + v, 0) / xs.length : 0);
const q = (xs, f) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length * f)];
const libSha = crypto.createHash("sha256").update(JSON.stringify(lib)).digest("hex");
for (const [split, units] of Object.entries(sets)) {
  const dir = split === "train" ? OUT : `${OUT}-test`;
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "units.jsonl"), units.map((u) => JSON.stringify(u)).join("\n") + (units.length ? "\n" : ""));
  const toks = units.map((u) => u.tokens);
  const e = acc[split];
  const fidelity = e.length ? {
    parts: e.length,
    center_err_mean: +mean(e.map((x) => x.center)).toFixed(4),
    center_err_p50: +q(e.map((x) => x.center), 0.5).toFixed(4),
    center_err_p90: +q(e.map((x) => x.center), 0.9).toFixed(4),
    box_iou_mean: +mean(e.map((x) => x.iou)).toFixed(3),
    rot_err_mean: +mean(e.map((x) => x.rot)).toFixed(4),
    name_in_library: +mean(e.map((x) => (x.hit ? 1 : 0))).toFixed(3),
    name_default_box: +mean(e.map((x) => (x.fallback ? 1 : 0))).toFixed(3),
  } : null;
  const s = {
    ...stats, split, units: units.length, context: CONTEXT, lambda: LAMBDA, min_assets: MIN_ASSETS, library: Object.keys(lib).length, library_sha256: libSha,
    parts_per_asset: +(units.length ? e.length / units.length : 0).toFixed(1),
    tokens_per_part: +(e.length ? toks.reduce((a, b) => a + b, 0) / e.length : 0).toFixed(1),
    tokens: toks.length ? { p10: q(toks, 0.1), p50: q(toks, 0.5), p90: q(toks, 0.9), max: Math.max(...toks) } : null,
    fidelity,
  };
  fs.writeFileSync(path.join(dir, "stats.json"), JSON.stringify(s, null, 2) + "\n");
  if (units.length) {
    const g = writeGrammar(dir, { generator: "scripts/gherkin/asset_3d_v4_import.mjs", steps: STEPS, usage: undefined, units });
    // The library is what a part name means to the renderer: it travels with the templates.
    fs.writeFileSync(path.join(dir, "grammar.json"), JSON.stringify({ ...g, library_sha256: libSha, library: lib }) + "\n");
  }
  const preview = units.slice(0, 8).map((u) => `## ${u.file} ${u.domain} (${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n");
  fs.writeFileSync(path.join(dir, "preview.md"), `# ThreeJS-3D-GLB-Assets as asset_3d Gherkin v4 (${split})\n\n${preview}`);
  console.log(split, JSON.stringify({ units: units.length, parts_per_asset: s.parts_per_asset, tokens_per_part: s.tokens_per_part, tokens: s.tokens, fidelity }));
}
console.log(JSON.stringify({ skipped: stats.skipped, by_kind: stats.by_kind, seconds: Math.round((Date.now() - t0) / 1000) }));
