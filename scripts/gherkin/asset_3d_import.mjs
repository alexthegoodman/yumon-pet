// ccore/ThreeJS-3D-GLB-Assets -> asset_3d Gherkin (grammar v3, asset_3d_ir.mjs). Reads the meshes
// threejs_extract.mjs recorded from each asset page's GLB export and writes them as parts:
//   - primitive from the geometry type; size and center from its bounding box (so geometry.translate/
//     scale in helpers are honored); cylinders/cones/capsules/tori built along another axis get the
//     turn that brings our primitive's axis there; Extrude/Shape/Tube/Buffer geometry becomes a box,
//     or a cylinder along its long axis when it is long and thin;
//   - material -> finish word (metalness/roughness/emissive/transmission, canvas textures averaged)
//     + nearest named colour; the six heaviest pairs become the Background's slots;
//   - grounded, centered, scaled so the longest side is 1..5 units; equal copies collapse into
//     "repeat it N times around the center", "mirror it across x/z" and "repeat ... along";
//   - parts touching an earlier part are mounted on it (featureOf/autoMount), all in grid units;
//   - the smallest parts are dropped until the text fits the context.
// train-split rows -> <out>, validation rows -> <out>-test (held out for evaluation).
//
//   node scripts/gherkin/asset_3d_import.mjs [--data data/threejs-glb-assets] [--out training-cache/gherkin-3d-v3-threejs] [--context 1024] [--grid token|int]
//   node scripts/gherkin/asset_3d.mjs ... --import training-cache/gherkin-3d-v3-threejs/units.jsonl
import fs from "node:fs";
import path from "node:path";
import { parseArgs, loadTokenCounter, an, cap } from "./lib.mjs";
import { STEPS, COLORS, featureOf, renderText, nearestColor, instances, halfExtents } from "./asset_3d_ir.mjs";
import { writeGrammar } from "./grammar.mjs";

const args = parseArgs();
const DATA = args.data ?? "data/threejs-glb-assets";
const OUT = args.out ?? "training-cache/gherkin-3d-v3-threejs";
const CONTEXT = Number(args.context ?? 1024);
const MIN_PARTS = Number(args["min-parts"] ?? 3);
const LIMIT = Number(args.limit ?? Infinity);
const GRID = args.grid ?? "token";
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

// ---------- small linear algebra (row-major 3x3) ----------
const R2D = 180 / Math.PI;
const matMul = (a, b) => a.map((r) => [0, 1, 2].map((j) => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j]));
const rot = (axis, deg) => {
  const t = deg / R2D, c = Math.cos(t), s = Math.sin(t);
  if (axis === "x") return [[1, 0, 0], [0, c, -s], [0, s, c]];
  if (axis === "y") return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
};
/** Turns [z, y, x] (applied in that order) for R = Rx Ry Rz, i.e. three's Euler XYZ. */
function turnsOf(R) {
  const m13 = Math.max(-1, Math.min(1, R[0][2]));
  const ey = Math.asin(m13);
  let ex, ez;
  if (Math.abs(m13) < 0.9999999) {
    ex = Math.atan2(-R[1][2], R[2][2]);
    ez = Math.atan2(-R[0][1], R[0][0]);
  } else {
    ex = Math.atan2(R[2][1], R[1][1]);
    ez = 0;
  }
  const deg = (v) => {
    let d = Math.round(v * R2D);
    if (d <= -180) d += 360;
    return Math.abs(d) < 4 ? 0 : d; // smaller turns are modelling noise, not worth their tokens
  };
  return [["z", deg(ez)], ["y", deg(ey)], ["x", deg(ex)]].filter(([, d]) => d !== 0);
}
const turnsMat = (turns) => turns.reduce((m, [a, d]) => matMul(rot(a, d), m), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
const matDist = (a, b) => Math.hypot(...a.flatMap((r, i) => r.map((v, j) => v - b[i][j])));

// ---------- mesh -> part ----------
const ROUND = new Set(["SphereGeometry", "IcosahedronGeometry", "DodecahedronGeometry", "OctahedronGeometry", "TetrahedronGeometry"]);
// Rotation taking our primitive's axis (y, or z for a torus) onto geometry axis i, and how the
// primitive's x/y/z sizes read from the geometry's extents.
const ONTO_Y = { 0: { R: rot("z", -90), perm: [1, 0, 2] }, 1: { R: rot("x", 0), perm: [0, 1, 2] }, 2: { R: rot("x", 90), perm: [0, 2, 1] } };
const ONTO_Z = { 0: { R: rot("y", 90), perm: [2, 1, 0] }, 1: { R: rot("x", 90), perm: [0, 2, 1] }, 2: { R: rot("x", 0), perm: [0, 1, 2] } };
const closest = (ext, want) => [0, 1, 2].reduce((best, i) => (Math.abs(ext[i] - want) < Math.abs(ext[best] - want) ? i : best), 1);

function meshToPart(m) {
  const e = m.matrix; // column-major 4x4
  let cols = [[e[0], e[1], e[2]], [e[4], e[5], e[6]], [e[8], e[9], e[10]]];
  const scale = cols.map((c) => Math.hypot(...c));
  if (scale.some((s) => s < 1e-6)) return null;
  cols = cols.map((c, i) => c.map((v) => v / scale[i]));
  const det = cols[0][0] * (cols[1][1] * cols[2][2] - cols[1][2] * cols[2][1]) - cols[1][0] * (cols[0][1] * cols[2][2] - cols[0][2] * cols[2][1]) + cols[2][0] * (cols[0][1] * cols[1][2] - cols[0][2] * cols[1][1]);
  if (det < 0) cols[0] = cols[0].map((v) => -v); // a mirrored mesh: keep a proper rotation, sizes stay positive
  const Rm = [0, 1, 2].map((r) => [cols[0][r], cols[1][r], cols[2][r]]);
  const [lo, hi] = m.bbox;
  const ext = [0, 1, 2].map((i) => (hi[i] - lo[i]) * scale[i]);
  const lc = [0, 1, 2].map((i) => (lo[i] + hi[i]) / 2);
  const at = [0, 1, 2].map((r) => e[r] * lc[0] + e[4 + r] * lc[1] + e[8 + r] * lc[2] + e[12 + r]);
  const p = m.params, t = m.type;
  let prim = "box", onto = ONTO_Y[1], taper;
  const extLocal = [0, 1, 2].map((i) => hi[i] - lo[i]);
  if (t === "BoxGeometry" || t === "RoundedBoxGeometry") prim = "box";
  else if (ROUND.has(t)) prim = "sphere";
  else if (t === "CylinderGeometry" || t === "ConeGeometry") {
    const rt = t === "ConeGeometry" ? 0 : p.radiusTop ?? 1, rb = t === "ConeGeometry" ? p.radius ?? 1 : p.radiusBottom ?? 1;
    onto = ONTO_Y[closest(extLocal, p.height ?? extLocal[1])];
    if (rt < 1e-3 && rb > 1e-3) prim = "cone";
    else if (rb < 1e-3 && rt > 1e-3) {
      prim = "cone";
      onto = { R: matMul(onto.R, rot("x", 180)), perm: onto.perm }; // apex down
    } else {
      prim = "cylinder";
      if (Math.abs(rt / rb - 1) > 0.05) taper = rt / rb;
    }
  } else if (t === "CapsuleGeometry") {
    prim = "capsule";
    onto = ONTO_Y[closest(extLocal, (p.length ?? 1) + 2 * (p.radius ?? 0.5))];
  } else if (t === "TorusGeometry" || t === "TorusKnotGeometry") {
    prim = "torus";
    const thin = [0, 1, 2].reduce((b, i) => (extLocal[i] < extLocal[b] ? i : b), 2);
    onto = ONTO_Z[thin];
  } else if (t === "LatheGeometry") prim = "cylinder";
  else if (t === "CircleGeometry" || t === "RingGeometry") {
    prim = "cylinder";
    onto = ONTO_Y[[0, 1, 2].reduce((b, i) => (extLocal[i] < extLocal[b] ? i : b), 2)];
  } else {
    // Extrude/Shape/Tube/Plane/Buffer...: a box, or a cylinder along the long axis of a long thin one.
    const order = [0, 1, 2].sort((a, b) => ext[b] - ext[a]);
    if (t !== "PlaneGeometry" && ext[order[0]] > 2.5 * ext[order[1]] && ext[order[1]] < 1.6 * ext[order[2]]) {
      prim = "cylinder";
      onto = ONTO_Y[order[0]];
    }
  }
  const size = onto.perm.map((i) => Math.max(0.005, ext[i]));
  const R = matMul(Rm, onto.R);
  let turns = turnsOf(R);
  // Rotation that changes nothing visible: a ball, or a round shape spun about its own axis.
  if (prim === "sphere" && Math.max(...size) - Math.min(...size) < 0.02 * Math.max(...size)) turns = [];
  return { prim, size, at, turns, taper, material: m.material, names: m.names, type: t };
}

// ---------- materials ----------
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
function nameOf(names, title, fallback) {
  for (const raw of names) {
    const words = raw.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_\-.:/]+/g, " ").replace(/\d+/g, " ").toLowerCase()
      .split(/\s+/).filter((w) => w && /^[a-z]+$/.test(w) && !GENERIC.has(w));
    const name = words.slice(-3).join(" ");
    if (name && name !== title.toLowerCase()) return name;
  }
  return fallback;
}

// ---------- symmetry ----------
function collapse(parts, tol) {
  const key = (p) => `${p.prim}|${p.slot}|${p.size.map((v) => Math.round(v / tol)).join(",")}|${p.taper ? p.taper.toFixed(2) : ""}`;
  const near = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < tol;
  // Equal parts with the same repeats so far (only those can be one part's copies).
  const groups = () => {
    const g = new Map();
    for (const p of parts) {
      if (p.gone) continue;
      const k = `${key(p)}|${(p.mirror ?? []).join("")}|${p.radial ?? ""}|${p.linear ? "L" : ""}`;
      g.set(k, [...(g.get(k) ?? []), p]);
    }
    return [...g.values()].filter((v) => v.length > 1);
  };
  // Radial: >= 3 equal parts at one height and radius, evenly spaced, each turned with its angle.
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
      const ang = (p) => Math.atan2(-p.at[2], p.at[0]) * R2D; // angle about +y (three's convention)
      // Each copy must sit on its own step k of the ring, turned by k steps from the first.
      const ks = ring.map((p) => {
        const d = ((ang(p) - ang(a0)) % 360 + 360) % 360;
        const k = Math.round(d / step);
        const fits = Math.abs(d - k * step) < 4 && matDist(turnsMat(p.turns), matMul(rot("y", k * step), turnsMat(a0.turns))) < 0.12;
        return fits ? k % n : -1;
      });
      if (ks.includes(-1) || new Set(ks).size !== n) continue;
      a0.radial = n;
      for (const p of ring.slice(1)) p.gone = true;
    }
  }
  // Mirrors: across x (x -> -x; a turn's y and z flip sign), then across z.
  for (const axis of ["x", "z"]) {
    const i = axis === "x" ? 0 : 2;
    const flip = (turns) => turnsMat(turns.map(([a, d]) => [a, (axis === "x" ? a !== "x" : a !== "z") ? -d : d]));
    for (const g of groups()) {
      for (const p of g) {
        if (p.gone || p.radial || p.at[i] <= tol / 2) continue;
        const want = [...p.at];
        want[i] = -want[i];
        const q = g.find((o) => o !== p && !o.gone && near(o.at, want) && matDist(turnsMat(o.turns), flip(p.turns)) < 0.12);
        if (!q) continue;
        q.gone = true;
        p.mirror = [...(p.mirror ?? []), axis];
      }
    }
  }
  // Linear: >= 3 equal parts on a line along x, y or z, evenly spaced.
  for (const g of groups()) {
    for (const ax of [0, 1, 2]) {
      const others = [0, 1, 2].filter((i) => i !== ax);
      const lines = new Map();
      for (const p of g) {
        if (p.gone || p.radial || p.linear) continue;
        const k = others.map((i) => Math.round(p.at[i] / tol)).join("|") + "|" + p.turns.map((t) => t.join("")).join("");
        lines.set(k, [...(lines.get(k) ?? []), p]);
      }
      for (const line of lines.values()) {
        if (line.length < 3) continue;
        line.sort((a, b) => a.at[ax] - b.at[ax]);
        const step = (line.at(-1).at[ax] - line[0].at[ax]) / (line.length - 1);
        if (step < tol || !line.every((p, k) => Math.abs(p.at[ax] - (line[0].at[ax] + k * step)) < tol / 2)) continue;
        line[0].linear = { count: line.length, axis: "xyz"[ax], step: Math.round(step * 100) / 100 };
        for (const p of line.slice(1)) p.gone = true;
      }
    }
  }
  return parts.filter((p) => !p.gone);
}

// ---------- one asset ----------
const vol = (p) => p.size[0] * p.size[1] * p.size[2] * (p.copies ?? 1);
function convert(rec) {
  let parts = rec.meshes.map(meshToPart).filter(Boolean);
  if (parts.length < MIN_PARTS) return { skip: "few meshes" };
  // A preview ground plane: flat, at the bottom, much wider than everything else.
  const bound = (ps) => {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of ps) {
      const h = halfExtents(p, turnsMat(p.turns));
      for (let i = 0; i < 3; i++) {
        lo[i] = Math.min(lo[i], p.at[i] - h[i]);
        hi[i] = Math.max(hi[i], p.at[i] + h[i]);
      }
    }
    return [lo, hi];
  };
  parts = parts.filter((p) => {
    const rest = parts.filter((q) => q !== p);
    if (!rest.length) return true;
    const [lo, hi] = bound(rest), [plo, phi] = bound([p]);
    const flat = phi[1] - plo[1] < 0.02 * Math.max(phi[0] - plo[0], phi[2] - plo[2]);
    return !(flat && plo[1] <= lo[1] + 0.05 && phi[0] - plo[0] > 1.5 * (hi[0] - lo[0]) && phi[2] - plo[2] > 1.5 * (hi[2] - lo[2]));
  });
  // Ground, center, scale.
  let [lo, hi] = bound(parts);
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  if (!(span > 0)) return { skip: "empty" };
  const f = span > 5 ? 4 / span : span < 1 ? 2 / span : 1;
  const c = [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2];
  for (const p of parts) {
    p.at = p.at.map((v, i) => Math.round((v - c[i]) * f * 100) / 100);
    p.size = p.size.map((v) => Math.max(0.01, Math.round(v * f * 100) / 100));
    if (p.taper !== undefined) p.taper = Math.round(p.taper * 100) / 100;
  }
  // Materials: the heaviest six (finish, colour) pairs become slots; the rest take the nearest.
  const weight = new Map();
  for (const p of parts) {
    p.mat = finishOf(p.material);
    const k = `${p.mat.finish} ${p.mat.color}`;
    weight.set(k, (weight.get(k) ?? 0) + vol(p));
  }
  const kept = [...weight.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k]) => k);
  const SLOT = ["primary", "secondary", "accent", "trim", "detail", "highlight"];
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
    p.slot = SLOT[kept.indexOf(k)];
  }
  // Symmetry.
  const tol = Math.max(0.02, 0.012 * span * f);
  parts = collapse(parts, tol);
  parts.forEach((p, i) => {
    p.order = i;
    p.copies = (p.radial ?? 1) * (p.linear?.count ?? 1) * 2 ** (p.mirror?.length ?? 0);
    p.boxes = instances({ ...p, turn: p.turns }).map((c) => {
      const h = halfExtents(p, turnsMat(p.turns));
      return [c.at.map((v, k) => v - h[k]), c.at.map((v, k) => v + h[k])];
    });
  });
  const kind = KINDS[rec.domain] ?? "prop";
  const title = rec.title.trim().replace(/\s+/g, " ");
  const used = (ps) => kept.map((k, i) => [SLOT[i], ...k.split(" ")]).filter(([slot]) => ps.some((p) => p.slot === slot));
  const write = (ps) => {
    const clean = ps.map(({ name, prim, size, at, turns, taper, mirror, radial, linear, slot }) =>
      Object.fromEntries(Object.entries({ name, prim, size, at, turn: turns.length ? turns : undefined, taper, mirror, radial, linear, slot }).filter(([, v]) => v !== undefined)));
    const ft = featureOf({ name: cap(title.toLowerCase()), kind, thing: an(title.toLowerCase()), materials: used(ps), light: undefined, parts: clean, grid: GRID });
    return renderText(ft);
  };
  // Fit the context, greedily: each pick is the part showing the most that the picks so far do not
  // cover (silhouette area x sqrt(copies) x the share of its box outside theirs), so a trunk wins
  // over the seventh overlapping leaf ball. The kept parts stay in the page's build order.
  const boxVol = ([lo, hi]) => (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
  const inter = ([a0, a1], [b0, b1]) => [0, 1, 2].reduce((v, i) => v * Math.max(0, Math.min(a1[i], b1[i]) - Math.max(a0[i], b0[i])), 1);
  const covered = (p, picked) => {
    const own = p.boxes.reduce((s, b) => s + boxVol(b), 0) || 1e-9;
    let hit = 0;
    for (const b of p.boxes) for (const q of picked) for (const c of q.boxes) hit += inter(b, c);
    return Math.min(1, hit / own);
  };
  const area = (p) => { const [x, y, z] = p.size; return Math.max(x * y, y * z, x * z); };
  const score = (p, picked) => area(p) * Math.sqrt(p.copies) * (1 - covered(p, picked));
  const nameAll = (ps) => {
    const seen = new Map();
    for (const p of ps) {
      let n = nameOf(p.names, rec.title, p.prim);
      if (p.mirror?.includes("x")) n = n.replace(/\b(left|right)\b\s*/g, "").trim() || p.prim;
      const k = (seen.get(n) ?? 0) + 1;
      seen.set(n, k);
      p.name = k > 1 ? `${n} ${k}` : n;
    }
    return ps;
  };
  const inOrder = (ps) => nameAll([...ps].sort((a, b) => a.order - b.order));
  let picked = [], pool = [...parts], text = "", tokens = 0;
  while (pool.length) {
    pool.sort((a, b) => score(b, picked) - score(a, picked));
    const next = pool.shift();
    const t = write(inOrder([...picked, next]));
    const n = count(t);
    if (n > budget) {
      // Too long with this one; a cheaper part may still fit, but stop after a few misses.
      if ((pool.misses = (pool.misses ?? 0) + 1) > 4) break;
      continue;
    }
    picked.push(next);
    [text, tokens] = [t, n];
  }
  if (picked.length < MIN_PARTS) return { skip: "too long" };
  return { unit: { repo: "threejs-glb-assets", file: `${kind}/${rec.id}`, kind, domain: `${kind}:${title.toLowerCase()}`, tokens, text, source: rec.id }, meshes: rec.meshes.length, parts: picked.length, dropped: parts.length - picked.length };
}

// ---------- run ----------
const recs = fs.readFileSync(path.join(DATA, "scenes.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)).slice(0, LIMIT);
const sets = { train: [], validation: [] };
const stats = { assets: recs.length, kept: 0, skipped: {}, meshes: 0, parts: 0, dropped: 0, by_kind: {} };
for (const rec of recs) {
  let r;
  try {
    r = convert(rec);
  } catch (e) {
    r = { skip: `error: ${e.message.split("\n")[0]}` };
  }
  if (r.skip) {
    stats.skipped[r.skip] = (stats.skipped[r.skip] ?? 0) + 1;
    continue;
  }
  stats.kept++;
  stats.meshes += r.meshes;
  stats.parts += r.parts;
  stats.dropped += r.dropped;
  stats.by_kind[r.unit.kind] = (stats.by_kind[r.unit.kind] ?? 0) + 1;
  (rec.split === "validation" ? sets.validation : sets.train).push(r.unit);
}
for (const [split, units] of Object.entries(sets)) {
  const dir = split === "train" ? OUT : `${OUT}-test`;
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "units.jsonl"), units.map((u) => JSON.stringify(u)).join("\n") + (units.length ? "\n" : ""));
  const toks = units.map((u) => u.tokens).sort((a, b) => a - b);
  const s = { ...stats, split, units: units.length, context: CONTEXT, tokens: toks.length ? { p10: toks[Math.floor(toks.length * 0.1)], p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) } : null };
  fs.writeFileSync(path.join(dir, "stats.json"), JSON.stringify(s, null, 2) + "\n");
  if (units.length) writeGrammar(dir, { generator: "scripts/gherkin/asset_3d_import.mjs", steps: STEPS, usage: undefined, units });
  const preview = units.slice(0, 8).map((u) => `## ${u.file} ${u.domain} (${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n");
  fs.writeFileSync(path.join(dir, "preview.md"), `# ThreeJS-3D-GLB-Assets as asset_3d Gherkin (${split})\n\n${preview}`);
}
console.log(JSON.stringify({ ...stats, train: sets.train.length, validation: sets.validation.length, mean_meshes: +(stats.meshes / stats.kept).toFixed(1), mean_parts: +(stats.parts / stats.kept).toFixed(1) }, null, 2));
