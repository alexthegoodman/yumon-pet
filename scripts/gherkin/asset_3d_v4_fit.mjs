// Shared v4 library builder, part-to-word fitter, round-trip verifier, and dataset writer
// for asset_3d_v4.ts. Used by both asset_3d_v4_import.mjs and asset_3d_v4_proc.mjs.
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { an, cap } from "./lib.mjs";
import { writeGrammar } from "./grammar.mjs";
import {
  STEPS, STEP, I3, mul, rot, halfBox, shapeOf, resolve, baseName, stepsOf, layout, putAt, copiesOf, shapeAndSize, SHAPE_GEO,
  SIDES, ORDINALS, AMOUNTS, SPACING, newPart, applyStep, countText, parseCount,
} from "./asset_3d_v4.ts";

const col = (m, j) => [m[j], m[3 + j], m[6 + j]];
const T = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const volOf = (p) => p.size[0] * p.size[1] * p.size[2];
const isI = (m) => m.every((v, i) => v === I3[i]);

/** The proper signed permutation nearest m. */
export function nearestPerm(m) {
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
    let wj = 0, wv = Infinity;
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) if (p[3 * i + j] && Math.abs(m[3 * i + j]) < wv) [wj, wv] = [j, Math.abs(m[3 * i + j])];
    for (let i = 0; i < 3; i++) p[3 * i + wj] = -p[3 * i + wj];
  }
  return p;
}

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

export function buildLibrary(assets, minAssets = 3) {
  const by = new Map();
  for (const a of assets) for (const p of a.parts) for (const k of keysOf(p.base)) {
    const e = by.get(k) ?? { assets: new Set(), parts: [] };
    e.assets.add(a.id);
    e.parts.push({ p, asset: a.id });
    by.set(k, e);
  }
  const lib = {};
  for (const [k, { assets: ids, parts }] of [...by].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    if (ids.size < minAssets) continue;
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
    const r = ["boxy", "round", "faceted"].includes(cls) ? I3 : m.P;
    lib[k] = { g: m.p.geo.g, ...(m.p.geo.p ? { p: m.p.geo.p } : {}), ...(isI(r) ? {} : { r }), e: med.map((v) => Math.round(v * 10000) / 10000) };
  }
  return lib;
}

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

function fitShape(p, entry, lambda) {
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
    const cost = err + lambda * c.turns.length * 2;
    if (!best || cost < best.cost) best = { cost, err, c, F };
  }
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

function fitPut(target, half, laid, lambda) {
  let best = null;
  const levels = (v) => (Math.abs(v) < 0.25 ? 0 : Math.sign(v) * (Math.abs(v) < 0.75 ? 1 : 2));
  for (const q of laid) {
    // Penalize mounting a centered part onto an off-center mirrored/radial/linear copy.
    let symPen = 0;
    for (const a of [0, 2]) {
      if ((q.mirror?.includes(a) || (q.radial ?? 1) > 1 || q.linear?.axis === a) && Math.abs(q.at[a]) > 0.02 && Math.abs(target[a]) < 0.015) {
        symPen += 0.2;
      }
    }
    const f = [0, 1, 2].map((i) => (target[i] - q.at[i]) / Math.max(1e-6, q.half[i]));
    const align = f.map(levels);
    for (const side of [null, ...SIDES]) {
      const ax = side === null ? -1 : SIDES.indexOf(side) < 2 ? 1 : SIDES.indexOf(side) < 4 ? 2 : 0;
      const al = align.map((v, i) => (i === ax ? 0 : v));
      for (const depth of side === null ? [0] : [0, 1, 2, 3]) {
        const put = { side, depth, align: al };
        const at = putAt(put, q.at, q.half, half);
        const err = dist(at, target);
        const linPen = q.linear && depth >= 2 ? 0.15 : 0;
        const words = (side === null ? 3 : [3, 2, 1, 2][depth]) + al.filter(Boolean).length * 1.5;
        const cost = err + symPen + linPen + lambda * words;
        if (!best || cost < best.cost) best = { cost, err, put: { ...put, parent: q.name }, at };
      }
    }
  }
  return best;
}

export function fitAsset(asset, ps, lib, lambda) {
  const tol = 0.012;
  const needX = ps.some((p) => p.mirror?.includes(0) || p.radial), needZ = ps.some((p) => p.mirror?.includes(2) || p.radial);
  const ok = (p) => (!needX || Math.abs(p.at[0]) < tol) && (!needZ || Math.abs(p.at[2]) < tol);
  const anchors = ps.filter(ok);
  const anchor = (anchors.length ? anchors : ps).reduce((b, p) => (volOf(p) > volOf(b) ? p : b));
  const seen = new Map();
  const prep = (p) => {
    const k = seen.get(p.base) ?? 0;
    if (k > ORDINALS.length) return null;
    seen.set(p.base, k + 1);
    const name = k ? `${ORDINALS[k - 1]} ${p.base}` : p.base;
    const { entry, key } = resolve(lib, name);
    const shape = fitShape(p, entry, lambda);
    const spec = { name, slot: p.slot, look: shape.look, put: null, turns: shape.turns, mirror: [...(p.mirror ?? [])] };
    const { half } = shapeAndSize(entry, spec);
    if (p.radial) spec.radial = parseCount(countText(p.radial));
    if (p.linear) {
      const own = 2 * half[p.linear.axis];
      const ratio = Math.abs(p.linear.step) / Math.max(1e-6, own);
      const sp = Object.entries(SPACING).reduce((b, e) => (Math.abs(Math.log(e[1] / ratio)) < Math.abs(Math.log(b[1] / ratio)) ? e : b));
      spec.linear = { count: parseCount(countText(p.linear.count)), axis: p.linear.axis, sign: Math.sign(p.linear.step) || 1, spacing: sp[1] };
    }
    return { p, name, key, shape, spec, half, target: p.at.map((v, i) => v - anchor.at[i]) };
  };
  const first = prep(anchor);
  const remaining = ps.filter((p) => p !== anchor).map(prep).filter(Boolean);
  const laid = [], specs = [], errs = [];
  const push = (item, at) => {
    const { p, name, key, shape, spec, half, target } = item;
    specs.push(spec);
    laid.push({ name, at, half, mirror: p.mirror, radial: p.radial, linear: spec.linear });
    const th = halfBox(p.R, p.size);
    const inter = [0, 1, 2].reduce((v, i) => v * Math.max(0, Math.min(at[i] + half[i], target[i] + th[i]) - Math.max(at[i] - half[i], target[i] - th[i])), 1);
    const vr = 8 * half[0] * half[1] * half[2], vt = 8 * th[0] * th[1] * th[2];
    errs.push({ center: dist(at, target), iou: inter / (vr + vt - inter), rot: shape.rotErr, hit: key === baseName(name), fallback: key === null });
  };
  push(first, [0, 0, 0]);
  while (remaining.length) {
    let bi = 0, best = null;
    for (let i = 0; i < remaining.length; i++) {
      const b = fitPut(remaining[i].target, remaining[i].half, laid, lambda);
      if (!best || b.cost < best.cost) [bi, best] = [i, b];
    }
    const item = remaining.splice(bi, 1)[0];
    item.spec.put = best.put;
    push(item, best.at);
  }
  return { specs, errs };
}

function textOf(asset, specs) {
  const fill = (key, s) => STEPS[key].replace(/\{(\w+)\}/g, (_, k) => {
    if (s[k] === undefined) throw new Error(`${key}: slot {${k}} unset`);
    return String(s[k]);
  });
  const used = asset.materials.filter(([slot]) => specs.some((p) => p.slot === slot));
  const head = [fill("h.feature", { name: cap(asset.title) }), ...(asset.pitch !== false ? [`  ${fill("h.pitch", { kind: asset.kind, thing: an(asset.title) })}`] : [])];
  const bg = [
    `  ${fill("h.background", {})}`,
    ...used.map(([slot, finish, color], i) => `    ${i ? "And" : "Given"} ${fill("g.material", { slot, finish, color })}`),
    ...(asset.light ? [`    ${used.length ? "And" : "Given"} ${fill("g.light", { light: asset.light })}`] : []),
  ];
  const rules = specs.map((p) => [
    `  ${fill("t.part", { part: p.name })}`,
    ...stepsOf(p).map(([k, s], i) => `    ${i ? "And" : "Then"} ${fill(k, s)}`),
  ]);
  return [head, bg, ...rules].map((x) => x.join("\n")).join("\n\n");
}

const MATCHERS = Object.entries(STEPS).map(([key, t]) => {
  const names = [];
  const src = t.split(/(\{\w+\})/).map((s) => (/^\{\w+\}$/.test(s) ? (names.push(s.slice(1, -1)), "(.+?)") : s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))).join("");
  return { key, names, re: new RegExp(`^${src}$`), weight: t.replace(/\{\w+\}/g, "").length };
}).sort((a, b) => b.weight - a.weight);

export function readBack(text) {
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

const boxVol = ([lo, hi]) => (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
const inter = ([a0, a1], [b0, b1]) => [0, 1, 2].reduce((v, i) => v * Math.max(0, Math.min(a1[i], b1[i]) - Math.max(a0[i], b0[i])), 1);

export function convertAsset(asset, lib, { count, budget, minParts, lambda }) {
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
    const fit = fitAsset(asset, ps, lib, lambda);
    const text = textOf(asset, fit.specs);
    return { ...fit, text, tokens: count(text) };
  };
  let lo = 0, hi = ranked.length, best = null;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    const w = write(mid);
    if (w.tokens <= budget) [lo, best] = [mid, w];
    else hi = mid - 1;
  }
  if (!best || lo < minParts) return { skip: "too long" };
  return { best, parts: best.specs.length, dropped: ranked.length - best.specs.length };
}

export function canon(v) {
  if (Array.isArray(v)) return `[${v.map(canon).join(",")}]`;
  if (v && typeof v === "object") return `{${Object.keys(v).filter((k) => v[k] !== undefined).sort().map((k) => `${k}:${canon(v[k])}`).join(",")}}`;
  return JSON.stringify(v === 0 ? 0 : v);
}

export function writeV4Datasets(prepared, lib, { count, context, minParts, minAssets, lambda, out, generator, title, repo, totalAssets }) {
  const budget = context - 2;
  const sets = { train: [], validation: [] };
  const acc = { train: [], validation: [] };
  const stats = { assets: totalAssets ?? prepared.length, kept: 0, skipped: {}, parts: 0, dropped: 0, by_kind: {} };
  let checked = 0;
  for (const asset of prepared) {
    let r;
    try {
      r = convertAsset(asset, lib, { count, budget, minParts, lambda });
    } catch (e) {
      r = { skip: `error: ${e.message.split("\n")[0]}` };
    }
    if (r.skip) {
      stats.skipped[r.skip] = (stats.skipped[r.skip] ?? 0) + 1;
      continue;
    }
    const split = asset.split === "validation" ? "validation" : "train";
    const { text, tokens, specs, errs } = r.best;
    const back = readBack(text);
    if (canon(back) !== canon(specs)) {
      if (checked++ < 3) {
        const i = Math.max(0, back.findIndex((b, k) => canon(b) !== canon(specs[k])));
        console.error(`${asset.id}: part ${i} reads back differently\n  ${canon(back[i])}\n  ${canon(specs[i])}`);
      }
      stats.skipped["reads back differently"] = (stats.skipped["reads back differently"] ?? 0) + 1;
      continue;
    }
    const layoutOut = layout(back, lib);
    stats.kept++;
    stats.parts += r.parts;
    stats.dropped += r.dropped;
    stats.by_kind[asset.kind] = (stats.by_kind[asset.kind] ?? 0) + 1;
    acc[split].push(...errs);
    sets[split].push({
      repo, file: `${asset.kind}/${asset.id}`, kind: asset.kind, domain: `${asset.kind}:${asset.title}`, tokens, text, source: asset.id,
      bounds: layoutOut.bounds.map((v) => v.map((x) => Math.round(x * 10000) / 10000)),
    });
  }

  const mean = (xs) => (xs.length ? xs.reduce((s, v) => s + v, 0) / xs.length : 0);
  const q = (xs, f) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length * f)];
  const libSha = crypto.createHash("sha256").update(JSON.stringify(lib)).digest("hex");
  for (const [split, units] of Object.entries(sets)) {
    const dir = split === "train" ? out : `${out}-test`;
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
      ...stats, split, units: units.length, context, lambda, min_assets: minAssets, library: Object.keys(lib).length, library_sha256: libSha,
      parts_per_asset: +(units.length ? e.length / units.length : 0).toFixed(1),
      tokens_per_part: +(e.length ? toks.reduce((a, b) => a + b, 0) / e.length : 0).toFixed(1),
      tokens: toks.length ? { p10: q(toks, 0.1), p50: q(toks, 0.5), p90: q(toks, 0.9), max: Math.max(...toks) } : null,
      fidelity,
    };
    fs.writeFileSync(path.join(dir, "stats.json"), JSON.stringify(s, null, 2) + "\n");
    if (units.length) {
      const g = writeGrammar(dir, { generator, steps: STEPS, usage: undefined, units });
      fs.writeFileSync(path.join(dir, "grammar.json"), JSON.stringify({ ...g, library_sha256: libSha, library: lib }) + "\n");
    }
    const preview = units.slice(0, 8).map((u) => `## ${u.file} ${u.domain} (${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n");
    fs.writeFileSync(path.join(dir, "preview.md"), `# ${title} (${split})\n\n${preview}`);
    console.log(split, JSON.stringify({ units: units.length, parts_per_asset: s.parts_per_asset, tokens_per_part: s.tokens_per_part, tokens: s.tokens, fidelity }));
  }
  return stats;
}
