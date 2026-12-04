// Procedural 3D Asset Gherkin IR (grammar v3, see asset_3d_ir.mjs): every asset is built by its own
// recipe (a chair is a seat, four legs and a back), with proportions, optional parts, primitive
// choices and materials varied per sample. Positions are computed, so parts touch where they
// should and the Background's size is the measured bounding box of the parts.
//
//   node scripts/gherkin/asset_3d.mjs --out training-cache/gherkin-3d-v3 --count 10000 --context 1024
//   node scripts/gherkin/asset_3d.mjs --out training-cache/gherkin-3d-v3-test --count 400 --themes test --seed 7 --context 1024
//   ... --import training-cache/gherkin-3d-v3-threejs/units.jsonl   (adds asset_3d_import.mjs output)
//   ... --grid int   (whole units instead of the single-token grid; asset_3d_ir.mjs GRIDS)
import path from "node:path";
import { pathToFileURL } from "node:url";
import { pick, chance, rand, int, cap, an, parseArgs, runGherkinGenerator } from "./lib.mjs";
import { STEPS, LIGHTS, featureOf, mountAt } from "./asset_3d_ir.mjs";
import { buildExtraRecipes } from "./asset_3d_recipes_extra.mjs";

const GRID = parseArgs().grid ?? "token";
const r2 = (v) => Math.round(v * 100) / 100;
/** Uniform in [lo, hi], snapped to `st`. */
const u = (lo, hi, st = 0.05) => r2(Math.round((lo + rand() * (hi - lo)) / st) * st);

function kit() {
  const parts = [];
  const byName = {};
  const add = (name, prim, size, slot, where, extra = {}) => {
    const p = { name, prim, size: size.map((v) => Math.max(0.02, r2(v))), slot, ...extra };
    if (p.taper !== undefined) p.taper = r2(p.taper);
    if (where.on) {
      if (!byName[where.on]) throw new Error(`${name}: no part ${where.on} to mount on`);
      p.mount = { side: where.side ?? "top", parent: where.on };
      p.at = mountAt(byName[where.on], p, p.mount.side).map(r2);
    } else p.at = where.map(r2);
    parts.push(p);
    byName[name] = p;
    return p;
  };
  /** Raise every placed (not mounted) part except `keep` by dy, e.g. to make room for feet. */
  const lift = (dy, keep) => {
    for (const p of parts) if (!p.mount && !keep.includes(p.name)) p.at = [p.at[0], r2(p.at[1] + dy), p.at[2]];
  };
  return { parts, add, lift, get: (n) => byName[n] };
}

/** Mounted centers follow their parents: recompute in order after any recipe moved a part. */
export function resolveMounts(parts) {
  const by = {};
  for (const p of parts) {
    if (p.mount) p.at = mountAt(by[p.mount.parent], p, p.mount.side).map(r2);
    by[p.name] = p;
  }
}

const WOODS = ["oak", "walnut", "tan", "brown", "sand"];
const BRIGHT = ["crimson", "red", "orange", "amber", "yellow", "lime", "green", "teal", "cyan", "sky", "cobalt", "purple", "violet", "pink", "rose"];
const DARK = ["charcoal", "black", "slate", "navy", "forest", "walnut"];
const LIGHTC = ["white", "ivory", "cream", "sand", "grey", "silver"];
const METALS = ["silver", "grey", "gold", "brass", "copper", "charcoal"];
const wood = () => ["wooden", pick(WOODS)];
const painted = () => [pick(["satin", "matte", "glossy"]), pick([...BRIGHT, ...LIGHTC, ...DARK])];
const metal = () => [pick(["metallic", "polished"]), pick(METALS)];
const plastic = () => [pick(["glossy", "satin", "matte"]), pick([...BRIGHT, ...LIGHTC, ...DARK])];
const glow = () => ["glowing", pick(["amber", "yellow", "cyan", "white", "sky", "lime", "pink"])];
const glass = () => ["glassy", pick(["sky", "white", "cyan", "teal", "amber"])];
const stone = () => ["stone", pick(LIGHTC)];

/** Material table for a recipe: [[slot, finish, color]] in slot order. */
const mats = (...picks) => picks.map((p, i) => [["primary", "secondary", "accent", "trim", "detail", "highlight"][i], ...p]);
const sinD = (d) => Math.sin((d * Math.PI) / 180), cosD = (d) => Math.cos((d * Math.PI) / 180);

// Each recipe: () => { materials, parts }. Ground at y = 0, centered on x/z, front is +z.
export const RECIPES = {
  // ---------- furniture ----------
  "cafe chair"() {
    const k = kit();
    const w = u(0.8, 1.1), d = u(0.8, 1.05), t = u(0.06, 0.12, 0.02), seatY = u(0.85, 1.1);
    const round = chance(0.3);
    k.add("seat", round ? "cylinder" : "box", [w, t, d], "primary", [0, seatY, 0], { bevel: !round && chance(0.5) ? 0.02 : undefined });
    const lt = u(0.06, 0.12, 0.02), legH = seatY - t / 2, inset = u(0.04, 0.1, 0.02);
    const legPrim = pick(["box", "cylinder", "cylinder"]);
    k.add("leg", legPrim, [lt, legH, lt], chance(0.7) ? "primary" : "secondary", [w / 2 - lt / 2 - inset, legH / 2, d / 2 - lt / 2 - inset],
      { taper: legPrim === "cylinder" && chance(0.5) ? u(1.2, 1.6) : undefined, mirror: ["x", "z"] });
    const backH = u(0.7, 1.1), bt = u(0.05, 0.08, 0.01), tilt = chance(0.6) ? -int(5, 12) : 0;
    const bz = -(d / 2 - lt / 2 - inset);
    if (chance(0.5)) {
      k.add("back", "box", [w, backH, bt], "primary", [0, seatY + t / 2 + backH / 2, -(d / 2 - bt / 2)], { turn: tilt ? [["x", tilt]] : undefined, bevel: chance(0.4) ? 0.02 : undefined });
    } else {
      const n = pick([3, 4, 5]), sw = u(0.06, 0.1, 0.02), xs = w / 2 - inset - lt;
      k.add("back post", "box", [lt, backH, lt], "primary", [w / 2 - lt / 2 - inset, seatY + t / 2 + backH / 2, bz], { mirror: ["x"] });
      k.add("back rail", "box", [2 * xs, u(0.1, 0.18), bt], "primary", [0, seatY + t / 2 + backH - 0.08, bz]);
      k.add("slat", "box", [sw, backH * 0.7, bt * 0.8], "primary", [-xs + sw / 2, seatY + t / 2 + backH * 0.4, bz], { linear: { count: n, axis: "x", step: r2((2 * xs - sw) / (n - 1)) } });
    }
    if (chance(0.5)) k.add("cushion", "box", [w * 0.9, u(0.06, 0.12, 0.02), d * 0.9], "secondary", { on: "seat" }, { bevel: 0.03 });
    if (chance(0.4)) k.add("stretcher", "cylinder", [0.05, w - 2 * inset - lt, 0.05], "primary", [0, legH * u(0.25, 0.4), d / 2 - lt / 2 - inset], { turn: [["z", 90]], mirror: ["z"] });
    return { materials: mats(pick([wood, painted, metal])(), pick([painted, wood])()), parts: k.parts };
  },
  "wooden desk"() {
    const k = kit();
    const W = u(2, 3), D = u(1, 1.4), T = u(0.06, 0.12, 0.02), H = u(1.4, 1.7);
    k.add("top", "box", [W, T, D], "primary", [0, H - T / 2, 0], { bevel: chance(0.5) ? 0.02 : undefined });
    const lt = u(0.08, 0.14, 0.02);
    k.add("leg", pick(["box", "cylinder"]), [lt, H - T, lt], "primary", [W / 2 - lt / 2 - 0.05, (H - T) / 2, D / 2 - lt / 2 - 0.05], { mirror: ["x", "z"] });
    if (chance(0.7)) {
      const dw = u(0.6, 0.9), n = pick([2, 3]), dh = u(0.2, 0.28, 0.02), x = W / 2 - dw / 2 - 0.12, step = -r2(dh + 0.03);
      k.add("drawer", "box", [dw, dh, D * 0.85], "secondary", [x, H - T - dh / 2 - 0.02, 0], { linear: { count: n, axis: "y", step } });
      k.add("knob", pick(["sphere", "cylinder"]), [0.07, 0.07, 0.07], "accent", [x, H - T - dh / 2 - 0.02, D * 0.425 + 0.035], { linear: { count: n, axis: "y", step } });
    }
    if (chance(0.5)) k.add("modesty panel", "box", [W - 0.3, u(0.4, 0.7), 0.04], "primary", [0, H - T - 0.4, -(D / 2 - 0.1)]);
    if (chance(0.4)) k.add("shelf", "box", [W - 0.3, 0.04, D - 0.3], "primary", [0, u(0.2, 0.35), 0]);
    return { materials: mats(wood(), pick([wood, painted])(), metal()), parts: k.parts };
  },
  bookshelf() {
    const k = kit();
    const W = u(1.4, 2.4), H = u(2.4, 3.6), D = u(0.6, 0.9), t = u(0.05, 0.09, 0.01), n = int(3, 5);
    k.add("side", "box", [t, H, D], "primary", [W / 2 - t / 2, H / 2, 0], { mirror: ["x"] });
    k.add("back panel", "box", [W - 2 * t, H, 0.03], "secondary", [0, H / 2, -(D / 2 - 0.015)]);
    const gap = (H - t) / n;
    k.add("shelf", "box", [W - 2 * t, t, D - 0.03], "primary", [0, t / 2, 0.015], { linear: { count: n + 1, axis: "y", step: r2(gap) } });
    if (chance(0.7)) {
      const bw = u(0.08, 0.14, 0.02), bh = Math.min(gap - 0.1, u(0.4, 0.6)), nb = int(4, 8);
      k.add("book", "box", [bw, bh, D * 0.7], "accent", [-(W / 2 - t - bw / 2 - 0.05), t + bh / 2 + gap, 0.05], { linear: { count: nb, axis: "x", step: r2(bw + 0.01) } });
      if (chance(0.5)) k.add("leaning book", "box", [bw, bh, D * 0.7], "trim", [W / 2 - t - bh / 2 - 0.08, t + gap * 2 + bh / 2, 0.05], { turn: [["z", int(10, 25)]] });
    }
    if (chance(0.4)) {
      k.lift(0.1, []);
      k.add("plinth", "box", [W, 0.1, D], "primary", [0, 0.05, 0]);
    }
    return { materials: mats(pick([wood, painted])(), wood(), pick([painted, plastic])(), painted()), parts: k.parts };
  },
  "bedside lamp"() {
    const k = kit();
    const bw = u(0.4, 0.7), basePrim = pick(["cylinder", "sphere", "box"]);
    const bh = basePrim === "sphere" ? bw * 0.8 : u(0.08, 0.3, 0.02);
    k.add("base", basePrim, [bw, bh, bw], "primary", [0, bh / 2, 0]);
    const sh = u(0.6, 1.2);
    const stem = k.add("stem", "cylinder", [u(0.04, 0.08, 0.01), sh, u(0.04, 0.08, 0.01)], "secondary", { on: "base" });
    k.add("bulb", "sphere", [0.16, 0.2, 0.16], "accent", { on: "stem" });
    const sd = u(0.5, 0.8), shH = u(0.4, 0.6), cone = chance(0.25);
    k.add("shade", cone ? "cone" : "cylinder", [sd, shH, sd], "trim", [0, stem.at[1] + sh / 2 + shH / 2 - 0.05, 0], { taper: cone ? undefined : u(0.5, 0.8), hollow: 0.02 });
    if (chance(0.5)) k.add("finial", "sphere", [0.06, 0.06, 0.06], "secondary", { on: "shade" });
    if (chance(0.4)) k.add("switch", "box", [0.06, 0.04, 0.08], "secondary", [0, bh + 0.02, bw / 2 - 0.08]);
    return { materials: mats(pick([plastic, metal, wood, stone])(), metal(), glow(), [pick(["satin", "matte"]), pick([...LIGHTC, ...BRIGHT])]), parts: k.parts };
  },
  "coffee table"() {
    const k = kit();
    const round = chance(0.4), W = u(1.6, 2.4), D = round ? W : u(0.9, 1.3), T = u(0.06, 0.12, 0.02), H = u(0.7, 0.95);
    k.add("top", round ? "cylinder" : "box", [W, T, D], "primary", [0, H - T / 2, 0], { bevel: !round && chance(0.5) ? 0.03 : undefined });
    const lt = u(0.08, 0.14, 0.02), lh = H - T;
    if (round && chance(0.5)) {
      k.add("pedestal", "cylinder", [0.2, lh - 0.06, 0.2], "secondary", [0, 0.06 + (lh - 0.06) / 2, 0], { taper: u(0.6, 1) });
      k.add("foot", "cylinder", [W * 0.5, 0.06, W * 0.5], "secondary", [0, 0.03, 0]);
    } else if (round) {
      k.add("leg", "cylinder", [lt, lh, lt], "secondary", [W * 0.35, lh / 2, 0], { radial: pick([3, 4]), turn: chance(0.5) ? [["z", int(5, 10)]] : undefined });
    } else {
      k.add("leg", pick(["box", "cylinder"]), [lt, lh, lt], "secondary", [W / 2 - lt / 2 - 0.06, lh / 2, D / 2 - lt / 2 - 0.06], { mirror: ["x", "z"] });
      if (chance(0.5)) k.add("lower shelf", "box", [W - 0.2, 0.04, D - 0.2], "primary", [0, u(0.12, 0.22), 0]);
    }
    if (chance(0.4)) k.add("tray", "cylinder", [0.5, 0.04, 0.5], "accent", { on: "top" }, { hollow: 0.02 });
    return { materials: mats(pick([wood, glass, stone])(), pick([wood, metal])(), plastic()), parts: k.parts };
  },
  "bar stool"() {
    const k = kit();
    const sd = u(0.6, 0.85), H = u(1.6, 2.1), t = u(0.08, 0.14, 0.02);
    k.add("seat", pick(["cylinder", "cylinder", "box"]), [sd, t, sd], "primary", [0, H - t / 2, 0], { bevel: 0.02 });
    const lt = u(0.05, 0.08, 0.01);
    k.add("leg", "cylinder", [lt, H - t, lt], "secondary", [sd * 0.38, (H - t) / 2, 0], { radial: pick([3, 4]), turn: [["z", int(4, 9)]] });
    k.add("footrest", "torus", [sd * 0.95, sd * 0.95, 0.04], "secondary", [0, H * u(0.3, 0.4, 0.01), 0], { turn: [["x", 90]] });
    if (chance(0.5)) k.add("cushion", "cylinder", [sd * 0.92, 0.06, sd * 0.92], "accent", { on: "seat" });
    if (chance(0.3)) k.add("backrest", "box", [sd * 0.8, 0.35, 0.05], "primary", [0, H + 0.3, -sd / 2 + 0.03], { turn: [["x", -8]] });
    return { materials: mats(pick([wood, plastic])(), metal(), painted()), parts: k.parts };
  },
  nightstand() {
    const k = kit();
    const W = u(0.9, 1.3), H = u(1, 1.4), D = u(0.7, 0.9), lh = u(0.1, 0.25);
    k.add("body", "box", [W, H - lh, D], "primary", [0, lh + (H - lh) / 2, 0], { bevel: chance(0.5) ? 0.02 : undefined });
    k.add("leg", pick(["box", "cylinder"]), [0.07, lh, 0.07], "primary", [W / 2 - 0.08, lh / 2, D / 2 - 0.08], { mirror: ["x", "z"], taper: chance(0.5) ? 0.6 : undefined });
    const n = pick([1, 2, 3]), dh = r2((H - lh - 0.1) / n - 0.04), step = -r2(dh + 0.04);
    k.add("drawer front", "box", [W - 0.1, dh, 0.03], "secondary", [0, H - 0.05 - dh / 2, D / 2 + 0.015], n > 1 ? { linear: { count: n, axis: "y", step } } : {});
    k.add("knob", pick(["sphere", "cylinder", "box"]), [0.06, 0.06, 0.06], "accent", [0, H - 0.05 - dh / 2, D / 2 + 0.06], n > 1 ? { linear: { count: n, axis: "y", step } } : {});
    if (chance(0.5)) k.add("top lip", "box", [W + 0.06, 0.04, D + 0.04], "primary", { on: "body" });
    return { materials: mats(pick([wood, painted])(), pick([wood, painted])(), metal()), parts: k.parts };
  },

  // ---------- props ----------
  "treasure chest"() {
    const k = kit();
    const W = u(1.4, 2), D = u(0.9, 1.2), H = u(0.7, 1);
    k.add("body", "box", [W, H, D], "primary", [0, H / 2, 0], { hollow: chance(0.3) ? 0.05 : undefined });
    if (chance(0.6)) k.add("lid", "cylinder", [D, W, D], "primary", [0, H, 0], { turn: [["z", 90]] });
    else k.add("lid", "box", [W + 0.04, u(0.2, 0.3), D + 0.04], "primary", { on: "body" }, { bevel: 0.03 });
    const bands = pick([2, 3]);
    k.add("band", "box", [0.08, H + 0.02, D + 0.04], "secondary", [-W / 3, H / 2, 0], { linear: { count: bands, axis: "x", step: r2((2 * W) / 3 / (bands - 1)) } });
    k.add("lock", "box", [0.18, 0.22, 0.06], "secondary", [0, H - 0.06, D / 2 + 0.03]);
    if (chance(0.5)) k.add("keyhole", "cylinder", [0.04, 0.02, 0.04], "trim", [0, H - 0.08, D / 2 + 0.07], { turn: [["x", 90]] });
    if (chance(0.3)) k.add("gem", "sphere", [0.12, 0.12, 0.08], "accent", [0, H * 0.4, D / 2 + 0.04]);
    if (chance(0.4)) {
      k.lift(0.08, []);
      k.add("foot", "box", [0.12, 0.08, 0.12], "secondary", [W / 2 - 0.08, 0.04, D / 2 - 0.08], { mirror: ["x", "z"] });
    }
    return { materials: mats(wood(), metal(), glow(), ["matte", "black"]), parts: k.parts };
  },
  "ceramic mug"() {
    const k = kit();
    const d = u(0.6, 0.9), h = u(0.7, 1.1);
    k.add("cup", "cylinder", [d, h, d], "primary", [0, h / 2, 0], { hollow: 0.04, taper: chance(0.4) ? u(1.05, 1.25) : undefined });
    k.add("handle", "torus", [u(0.35, 0.5), h * 0.55, u(0.06, 0.1, 0.01)], "primary", [d / 2 + 0.05, h * 0.52, 0]);
    if (chance(0.6)) k.add("coffee", "cylinder", [d - 0.1, 0.02, d - 0.1], "secondary", [0, h - 0.1, 0]);
    if (chance(0.4)) k.add("stripe", "cylinder", [d + 0.01, 0.08, d + 0.01], "accent", [0, h * 0.7, 0]);
    if (chance(0.4)) {
      k.lift(0.05, []);
      k.add("saucer", "cylinder", [d * 1.6, 0.05, d * 1.6], "primary", [0, 0.025, 0], { taper: 1.15 });
    }
    return { materials: mats(plastic(), ["glossy", pick(["brown", "walnut", "cream"])], painted()), parts: k.parts };
  },
  "desk monitor"() {
    const k = kit();
    const sw = u(1.6, 2.4), sh = r2(sw * u(0.55, 0.65, 0.01)), st = u(0.06, 0.12, 0.02);
    k.add("foot", pick(["box", "cylinder"]), [u(0.5, 0.8), 0.05, u(0.35, 0.5)], "primary", [0, 0.025, 0]);
    const neckH = u(0.4, 0.7);
    k.add("neck", "box", [u(0.08, 0.14, 0.02), neckH, 0.06], "primary", { on: "foot" });
    const tilt = chance(0.5) ? [["x", -int(3, 10)]] : undefined, sy = 0.05 + neckH + sh / 2 - 0.15;
    k.add("screen", "box", [sw, sh, st], "secondary", [0, sy, 0.06], { bevel: 0.02, turn: tilt });
    k.add("display", "box", [sw - 0.1, sh - 0.1, 0.01], "accent", [0, sy, 0.06 + st / 2 + 0.005], { turn: tilt });
    if (chance(0.5)) k.add("power light", "sphere", [0.03, 0.03, 0.03], "trim", [sw / 2 - 0.15, sy - sh / 2 + 0.03, 0.06 + st / 2 + 0.01]);
    if (chance(0.3)) k.add("webcam", "box", [0.12, 0.05, 0.06], "secondary", { on: "screen" });
    return { materials: mats(pick([metal, plastic])(), plastic(), glow(), glow()), parts: k.parts };
  },
  "lantern post"() {
    const k = kit();
    const H = u(2.8, 4), bw = u(0.4, 0.7), bh = u(0.15, 0.4);
    k.add("base", pick(["box", "cylinder"]), [bw, bh, bw], "primary", [0, bh / 2, 0], { taper: chance(0.5) ? 0.8 : undefined });
    const pole = k.add("pole", "cylinder", [u(0.08, 0.14, 0.02), H - 0.9, u(0.08, 0.14, 0.02)], "primary", { on: "base" }, { taper: chance(0.5) ? 0.75 : undefined });
    const lw = u(0.35, 0.5);
    const lantern = k.add("lantern", pick(["box", "cylinder"]), [lw, u(0.45, 0.6), lw], "secondary", { on: "pole" }, { taper: chance(0.5) ? 1.2 : undefined });
    k.add("flame", "sphere", [0.15, 0.2, 0.15], "accent", [0, lantern.at[1], 0]);
    k.add("cap", "cone", [lw + 0.12, u(0.2, 0.3), lw + 0.12], "primary", { on: "lantern" });
    if (chance(0.5)) k.add("finial", "sphere", [0.08, 0.08, 0.08], "primary", { on: "cap" });
    if (chance(0.4)) k.add("crossbar", "cylinder", [0.05, u(0.6, 0.9), 0.05], "primary", [0, pole.at[1] + pole.size[1] * 0.3, 0], { turn: [["z", 90]] });
    return { materials: mats(metal(), glass(), glow()), parts: k.parts };
  },
  "water bottle"() {
    const k = kit();
    const d = u(0.5, 0.75), h = u(1.3, 2);
    k.add("body", pick(["cylinder", "cylinder", "capsule"]), [d, h, d], "primary", [0, h / 2, 0]);
    k.add("shoulder", "cylinder", [d, u(0.15, 0.3), d], "primary", { on: "body" }, { taper: u(0.45, 0.6) });
    k.add("neck", "cylinder", [d * 0.4, 0.12, d * 0.4], "primary", { on: "shoulder" });
    k.add("cap", "cylinder", [d * 0.48, u(0.15, 0.25), d * 0.48], "secondary", { on: "neck" }, { bevel: 0.02 });
    if (chance(0.6)) k.add("label", "cylinder", [d + 0.02, h * u(0.3, 0.45, 0.01), d + 0.02], "accent", [0, h * 0.5, 0]);
    if (chance(0.4)) k.add("loop", "torus", [0.2, 0.2, 0.04], "secondary", { on: "cap" }, { turn: [["y", 90]] });
    if (chance(0.3)) k.add("grip ring", "torus", [d + 0.02, d + 0.02, 0.04], "secondary", [0, h * 0.2, 0], { turn: [["x", 90]], linear: { count: pick([2, 3]), axis: "y", step: 0.1 } });
    return { materials: mats(pick([metal, plastic, glass])(), plastic(), painted()), parts: k.parts };
  },
  "compass box"() {
    const k = kit();
    const d = u(0.9, 1.3), h = u(0.18, 0.3, 0.02);
    k.add("case", "cylinder", [d, h, d], "primary", [0, h / 2, 0], { hollow: 0.04 });
    k.add("face", "cylinder", [d - 0.1, 0.02, d - 0.1], "secondary", [0, h - 0.05, 0]);
    k.add("needle", "box", [0.04, 0.02, d * 0.75], "accent", [0, h - 0.03, 0], { turn: [["y", int(1, 179)]] });
    k.add("pivot", "cylinder", [0.06, 0.04, 0.06], "primary", [0, h - 0.02, 0]);
    k.add("glass", "cylinder", [d - 0.06, 0.02, d - 0.06], "trim", { on: "case" });
    if (chance(0.6)) k.add("ring", "torus", [0.22, 0.22, 0.05], "primary", [0, Math.max(h / 2, 0.11), -(d / 2 + 0.1)], { turn: [["y", 90]] });
    if (chance(0.4)) k.add("lid", "cylinder", [d, 0.06, d], "primary", [0, h + d / 2, -(d / 2 + 0.03)], { turn: [["x", 80]] });
    return { materials: mats(metal(), ["matte", pick(["ivory", "cream", "white"])], ["glossy", pick(["red", "crimson"])], glass()), parts: k.parts };
  },
  "trophy cup"() {
    const k = kit();
    const bw = u(0.7, 1), ph = u(0.25, 0.4);
    k.add("plinth", "box", [bw, ph, bw], "secondary", [0, ph / 2, 0], { bevel: 0.02 });
    if (chance(0.5)) k.add("plate", "box", [bw * 0.6, 0.12, 0.02], "primary", [0, ph / 2, bw / 2 + 0.01]);
    k.add("foot", "cylinder", [bw * 0.7, 0.08, bw * 0.7], "primary", { on: "plinth" }, { taper: 0.7 });
    k.add("stem", "cylinder", [0.12, u(0.3, 0.5), 0.12], "primary", { on: "foot" }, { taper: 0.6 });
    const cd = u(0.7, 1), bowl = chance(0.4);
    const cup = k.add("cup", bowl ? "sphere" : "cylinder", [cd, u(0.7, 1), cd], "primary", { on: "stem" }, { taper: bowl ? undefined : 1.3, hollow: 0.04 });
    k.add("handle", "torus", [0.4, 0.5, 0.07], "primary", [cd / 2 + 0.08, cup.at[1], 0], { mirror: ["x"] });
    if (chance(0.4)) k.add("star", "sphere", [0.15, 0.15, 0.06], "accent", [0, cup.at[1], cd / 2 + 0.05]);
    return { materials: mats(["polished", pick(["gold", "silver", "brass", "copper"])], ["stone", pick(["black", "charcoal", "walnut", "white"])], glow()), parts: k.parts };
  },

  // ---------- vehicles ----------
  "delivery van"() {
    const k = kit();
    const L = u(3.6, 4.6), W = u(1.6, 2), H = u(1.6, 2.2), wd = u(0.6, 0.8), clr = wd / 2;
    k.add("cargo box", "box", [W, H, L * 0.65], "primary", [0, clr + H / 2, -L * 0.175], { bevel: 0.05 });
    const ch = H * u(0.7, 0.85, 0.01);
    k.add("cab", "box", [W, ch, L * 0.35], "primary", [0, clr + ch / 2, L * 0.325], { bevel: 0.08 });
    k.add("windshield", "box", [W - 0.2, ch * 0.4, 0.04], "secondary", [0, clr + ch * 0.72, L / 2 + 0.01], { turn: [["x", -int(8, 20)]] });
    k.add("wheel", "cylinder", [wd, u(0.22, 0.3), wd], "trim", [W / 2 - 0.05, clr, L * 0.3], { turn: [["z", 90]], mirror: ["x", "z"] });
    k.add("headlight", "sphere", [0.18, 0.14, 0.08], "accent", [W / 2 - 0.25, clr + 0.35, L / 2 + 0.02], { mirror: ["x"] });
    if (chance(0.6)) k.add("bumper", "box", [W + 0.06, 0.15, 0.12], "trim", [0, clr + 0.05, L / 2 + 0.04]);
    if (chance(0.5)) k.add("logo", "box", [0.04, H * 0.4, L * 0.3], "detail", [W / 2 + 0.02, clr + H * 0.55, -L * 0.2], { mirror: ["x"] });
    if (chance(0.3)) k.add("roof rack", "box", [W * 0.8, 0.08, L * 0.5], "trim", { on: "cargo box" });
    return { materials: mats(plastic(), glass(), glow(), ["matte", pick(["black", "charcoal"])], painted()), parts: k.parts };
  },
  "hover scooter"() {
    const k = kit();
    const L = u(1.8, 2.4), W = u(0.5, 0.7), hov = u(0.25, 0.4);
    k.add("deck", "box", [W, u(0.1, 0.16, 0.02), L], "primary", [0, hov + 0.06, 0], { bevel: 0.03 });
    k.add("thruster", "cylinder", [W * 0.7, 0.05, W * 0.7], "accent", [0, hov - 0.02, L * 0.3], { mirror: ["z"] });
    // The column leans forward (its top toward +z); the handlebar sits across its top end.
    const ch = u(1.2, 1.6), lean = int(8, 18), cz = L / 2 - 0.3, cy = hov + 0.1 + (ch / 2) * cosD(lean);
    const top = cy + (ch / 2) * cosD(lean), tz = cz + (ch / 2) * sinD(lean), bar = u(0.6, 0.8);
    k.add("column", "cylinder", [0.08, ch, 0.08], "secondary", [0, cy, cz], { turn: [["x", lean]] });
    k.add("handlebar", "cylinder", [0.06, bar, 0.06], "secondary", [0, top, tz], { turn: [["z", 90]] });
    k.add("grip", "capsule", [0.08, 0.16, 0.08], "trim", [bar / 2, top, tz], { turn: [["z", 90]], mirror: ["x"] });
    if (chance(0.5)) k.add("seat", "capsule", [0.3, 0.55, 0.3], "trim", [0, hov + 0.45, -L * 0.25], { turn: [["x", 90]] });
    if (chance(0.5)) k.add("fin", "box", [0.04, 0.3, 0.4], "primary", [0, hov + 0.28, -L / 2 + 0.2], { turn: [["x", -20]] });
    if (chance(0.5)) k.add("headlight", "sphere", [0.12, 0.12, 0.06], "accent", [0, hov + 0.3, L / 2 - 0.15]);
    return { materials: mats(plastic(), metal(), glow(), ["matte", pick(DARK)]), parts: k.parts };
  },
  "mine cart"() {
    const k = kit();
    const L = u(1.6, 2.2), W = u(1, 1.4), H = u(0.8, 1.1), wd = u(0.4, 0.55), floor = wd * 0.6;
    k.add("tub", "box", [W, H, L], "primary", [0, floor + H / 2, 0], { taper: u(1.1, 1.3), hollow: 0.05 });
    const wz = L / 2 - wd / 2 - 0.05;
    k.add("wheel", "cylinder", [wd, 0.12, wd], "secondary", [W / 2 - 0.05, wd / 2, wz], { turn: [["z", 90]], mirror: ["x", "z"] });
    k.add("axle", "cylinder", [0.06, W, 0.06], "secondary", [0, wd / 2, wz], { turn: [["z", 90]], mirror: ["z"] });
    if (chance(0.6)) k.add("rim band", "box", [W * 1.25, 0.08, 0.06], "secondary", [0, floor + H - 0.04, L / 2 + 0.03], { mirror: ["z"] });
    if (chance(0.5)) k.add("ore", "sphere", [0.35, 0.3, 0.35], "accent", [-0.25, floor + H - 0.05, -0.3], { linear: { count: pick([2, 3]), axis: "x", step: 0.25 }, mirror: ["z"] });
    if (chance(0.4)) k.add("bumper", "box", [W * 0.6, 0.15, 0.12], "secondary", [0, floor + 0.15, L / 2 + 0.06], { mirror: ["z"] });
    return { materials: mats(pick([wood, metal])(), ["metallic", pick(["charcoal", "grey", "rust"])], [pick(["glowing", "stone", "metallic"]), pick(["gold", "amber", "cyan", "grey", "purple"])]), parts: k.parts };
  },
  "cargo boat"() {
    const k = kit();
    const L = u(4, 6), W = u(1.4, 2), H = u(0.7, 1);
    k.add("hull", "box", [W * 0.75, H, L], "primary", [0, H / 2, 0], { taper: 1.33, bevel: 0.05 });
    k.add("bow", "cone", [W, L * 0.18, H], "primary", [0, H * 0.55, L / 2 + L * 0.09], { turn: [["x", 90]] });
    k.add("deck", "box", [W - 0.04, 0.05, L], "secondary", { on: "hull" });
    const cw = W * 0.7, chh = u(0.8, 1.2), cl = u(0.8, 1.2), cz = -L * 0.32;
    k.add("cabin", "box", [cw, chh, cl], "trim", [0, H + 0.05 + chh / 2, cz], { bevel: 0.03 });
    k.add("window", "box", [cw - 0.2, 0.2, 0.02], "detail", [0, H + 0.05 + chh * 0.7, cz + cl / 2 + 0.01]);
    if (chance(0.7)) {
      const n = pick([2, 3, 4]), len = u(0.7, 0.9), ch = u(0.5, 0.7);
      k.add("container", "box", [W * 0.7, ch, len], "accent", [0, H + 0.05 + ch / 2, -L * 0.1], { linear: { count: n, axis: "z", step: r2(len + 0.05) } });
    }
    k.add("funnel", "cylinder", [0.25, u(0.5, 0.8), 0.25], "accent", { on: "cabin" });
    if (chance(0.5)) {
      const mh = u(1, 1.6);
      k.add("mast", "cylinder", [0.06, mh, 0.06], "secondary", [0, H + 0.05 + mh / 2, L * 0.38]);
    }
    return { materials: mats(painted(), wood(), ["satin", pick(LIGHTC)], painted(), glass()), parts: k.parts };
  },
  "toy plane"() {
    const k = kit();
    const L = u(2.6, 3.4), fd = u(0.45, 0.65), wing = u(2.6, 3.6), gh = u(0.35, 0.55), cy = gh + fd / 2;
    k.add("fuselage", "capsule", [fd, L, fd], "primary", [0, cy, 0], { turn: [["x", 90]] });
    k.add("wing", "box", [wing, 0.08, u(0.5, 0.75)], "secondary", [0, gh + fd * 0.35, L * 0.08], { bevel: 0.02 });
    k.add("tailplane", "box", [wing * 0.35, 0.06, 0.35], "secondary", [0, gh + fd * 0.6, -L / 2 + 0.2]);
    k.add("fin", "box", [0.06, 0.5, 0.4], "secondary", [0, gh + fd + 0.2, -L / 2 + 0.25], { turn: [["x", -15]] });
    k.add("propeller", "box", [u(0.9, 1.2), 0.1, 0.03], "trim", [0, cy, L / 2 + 0.04], { turn: [["z", int(0, 80)]] });
    k.add("hub", "cone", [0.18, 0.2, 0.18], "accent", [0, cy, L / 2 + 0.1], { turn: [["x", 90]] });
    k.add("wheel", "cylinder", [gh * 0.8, 0.1, gh * 0.8], "trim", [0.35, gh * 0.4, L * 0.15], { turn: [["z", 90]], mirror: ["x"] });
    if (chance(0.5)) k.add("strut", "box", [0.05, gh * 0.8, 0.05], "trim", [0.35, gh * 0.8, L * 0.15], { mirror: ["x"] });
    if (chance(0.5)) k.add("cockpit", "sphere", [fd * 0.7, fd * 0.5, fd * 0.9], "detail", [0, gh + fd * 0.9, -L * 0.05]);
    return { materials: mats(plastic(), plastic(), plastic(), ["matte", pick(["black", "charcoal", "grey"])], glass()), parts: k.parts };
  },
  kayak() {
    const k = kit();
    const L = u(4, 5.5), W = u(0.6, 0.85), H = u(0.35, 0.5);
    k.add("hull", "capsule", [W, L, H], "primary", [0, H / 2, 0], { turn: [["x", 90]] });
    k.add("cockpit rim", "torus", [W * 0.8, W * 1.2, 0.06], "secondary", [0, H - 0.02, 0], { turn: [["x", 90]] });
    k.add("seat", "box", [W * 0.6, 0.08, 0.5], "secondary", [0, H * 0.6, -0.1]);
    if (chance(0.7)) {
      const len = u(2.2, 2.8);
      k.add("paddle shaft", "cylinder", [0.05, len, 0.05], "trim", [0, H + 0.15, 0.4], { turn: [["z", 90]] });
      k.add("blade", "box", [0.5, 0.03, 0.2], "accent", [len / 2, H + 0.15, 0.4], { mirror: ["x"] });
    }
    if (chance(0.5)) k.add("deck line", "box", [0.03, 0.03, L * 0.25], "trim", [0, H + 0.01, L * 0.3], { mirror: ["z"] });
    if (chance(0.4)) k.add("hatch", "cylinder", [0.35, 0.04, 0.35], "secondary", [0, H + 0.01, -L * 0.3]);
    return { materials: mats(plastic(), ["matte", pick(DARK)], metal(), painted()), parts: k.parts };
  },
  tractor() {
    const k = kit();
    const L = u(2.8, 3.6), W = u(1.4, 1.8), rw = u(1.2, 1.6), fw = u(0.6, 0.8), base = rw * 0.45;
    k.add("chassis", "box", [W * 0.55, u(0.5, 0.7), L], "primary", [0, base, 0], { bevel: 0.04 });
    k.add("hood", "box", [W * 0.5, u(0.5, 0.7), L * 0.45], "primary", [0, base + 0.5, L * 0.27], { bevel: 0.05 });
    const ch = u(1, 1.4);
    k.add("cab", "box", [W * 0.8, ch, L * 0.35], "secondary", [0, base + 0.3 + ch / 2, -L * 0.22], { hollow: 0.04 });
    k.add("roof", "box", [W * 0.9, 0.08, L * 0.4], "primary", { on: "cab" });
    k.add("rear wheel", "cylinder", [rw, u(0.35, 0.5), rw], "trim", [W / 2 - 0.05, rw / 2, -L * 0.25], { turn: [["z", 90]], mirror: ["x"] });
    k.add("front wheel", "cylinder", [fw, 0.25, fw], "trim", [W / 2 - 0.25, fw / 2, L * 0.36], { turn: [["z", 90]], mirror: ["x"] });
    k.add("hub", "cylinder", [rw * 0.45, 0.06, rw * 0.45], "accent", [W / 2 + 0.2, rw / 2, -L * 0.25], { turn: [["z", 90]], mirror: ["x"] });
    if (chance(0.7)) k.add("exhaust", "cylinder", [0.08, u(0.8, 1.2), 0.08], "detail", [0.2, base + 1.1, L * 0.35]);
    if (chance(0.5)) k.add("grille", "box", [W * 0.45, 0.4, 0.03], "detail", [0, base + 0.5, L / 2 + 0.02]);
    return { materials: mats(painted(), glass(), ["satin", pick(["yellow", "white", "red", "orange"])], ["matte", "black"], metal()), parts: k.parts };
  },

  // ---------- instruments / devices ----------
  "retro radio"() {
    const k = kit();
    const W = u(1.6, 2.2), H = u(0.9, 1.3), D = u(0.5, 0.7);
    k.add("cabinet", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: u(0.04, 0.1, 0.02) });
    const sd = Math.min(H * 0.7, W * 0.4);
    k.add("speaker grille", "cylinder", [sd, 0.03, sd], "secondary", [-W * 0.22, H * 0.5, D / 2 + 0.015], { turn: [["x", 90]] });
    k.add("dial", "box", [W * 0.35, H * 0.25, 0.02], "accent", [W * 0.22, H * 0.65, D / 2 + 0.01]);
    k.add("knob", "cylinder", [0.14, 0.08, 0.14], "trim", [W * 0.12, H * 0.3, D / 2 + 0.04], { turn: [["x", 90]], linear: { count: pick([2, 3]), axis: "x", step: 0.2 } });
    if (chance(0.5)) k.add("handle", "torus", [W * 0.4, 0.4, 0.06], "trim", [0, H + 0.05, 0]);
    if (chance(0.5)) k.add("antenna", "cylinder", [0.03, u(0.8, 1.2), 0.03], "trim", [W * 0.4, H + 0.4, -D * 0.25], { turn: [["z", -int(15, 35)]] });
    if (chance(0.4)) {
      k.lift(0.05, []);
      k.add("foot", "box", [0.12, 0.05, D * 0.8], "trim", [W / 2 - 0.15, 0.025, 0], { mirror: ["x"] });
    }
    return { materials: mats(pick([wood, painted])(), ["matte", pick(["cream", "sand", "charcoal", "tan"])], glow(), metal()), parts: k.parts };
  },
  "arcade cabinet"() {
    const k = kit();
    const W = u(1.2, 1.6), H = u(3.2, 3.8), D = u(1, 1.4);
    k.add("body", "box", [W, H, D], "primary", [0, H / 2, -0.1], { bevel: 0.03 });
    k.add("side art", "box", [0.02, H * 0.8, D * 0.9], "accent", [W / 2 + 0.01, H * 0.5, -0.1], { mirror: ["x"] });
    k.add("screen", "box", [W * 0.8, W * 0.62, 0.04], "detail", [0, H * 0.66, D / 2 - 0.05], { turn: [["x", -int(10, 18)]] });
    k.add("control panel", "box", [W, 0.12, 0.6], "secondary", [0, H * 0.42, D / 2 + 0.15], { turn: [["x", int(8, 15)]] });
    k.add("button", "cylinder", [0.1, 0.05, 0.1], "trim", [0.05, H * 0.42 + 0.08, D / 2 + 0.15], { linear: { count: pick([3, 4]), axis: "x", step: 0.13 } });
    k.add("joystick", "cylinder", [0.04, 0.2, 0.04], "secondary", [-W * 0.3, H * 0.42 + 0.15, D / 2 + 0.15]);
    k.add("ball top", "sphere", [0.12, 0.12, 0.12], "trim", { on: "joystick" });
    k.add("marquee", "box", [W * 0.9, 0.35, 0.04], "detail", [0, H - 0.25, D / 2 - 0.08]);
    if (chance(0.5)) k.add("coin door", "box", [0.4, 0.5, 0.02], "secondary", [0, H * 0.2, D / 2 - 0.09]);
    return { materials: mats(painted(), ["matte", "black"], plastic(), plastic(), glow()), parts: k.parts };
  },
  "camera body"() {
    const k = kit();
    const W = u(1.8, 2.4), H = u(1.1, 1.5), D = u(0.6, 0.9);
    k.add("body", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.06 });
    const ld = H * u(0.6, 0.8, 0.01), ll = u(0.5, 0.9);
    k.add("lens", "cylinder", [ld, ll, ld], "secondary", [0, H * 0.45, D / 2 + ll / 2], { turn: [["x", 90]], taper: chance(0.5) ? 1.1 : undefined });
    k.add("glass", "cylinder", [ld * 0.75, 0.02, ld * 0.75], "accent", [0, H * 0.45, D / 2 + ll + 0.01], { turn: [["x", 90]] });
    if (chance(0.6)) k.add("focus ring", "torus", [ld + 0.04, ld + 0.04, 0.08], "trim", [0, H * 0.45, D / 2 + ll * 0.5]);
    k.add("grip", "box", [0.35, H * 0.95, 0.25], "trim", [-W / 2 + 0.2, H * 0.48, D / 2 + 0.1], { bevel: 0.06 });
    k.add("shutter button", "cylinder", [0.14, 0.06, 0.14], "secondary", [-W / 2 + 0.25, H + 0.03, 0.05]);
    if (chance(0.7)) k.add("viewfinder", "box", [0.5, 0.25, D * 0.7], "primary", { on: "body" }, { taper: 0.7 });
    if (chance(0.4)) k.add("flash", "box", [0.35, 0.12, 0.04], "detail", [W * 0.3, H * 0.85, D / 2 + 0.02]);
    return { materials: mats(plastic(), metal(), glass(), ["matte", pick(["black", "charcoal", "brown"])], glow()), parts: k.parts };
  },
  "desk clock"() {
    const k = kit();
    const d = u(0.9, 1.3), t = u(0.25, 0.4), cy = d / 2 + 0.1, boxy = chance(0.35);
    k.add("case", boxy ? "box" : "cylinder", [d, boxy ? d : t, boxy ? t : d], "primary", [0, cy, 0], boxy ? { bevel: 0.05 } : { turn: [["x", 90]] });
    k.add("face", "cylinder", [d * 0.82, 0.02, d * 0.82], "secondary", [0, cy, t / 2 + 0.01], { turn: [["x", 90]] });
    k.add("hour hand", "box", [0.05, d * 0.22, 0.01], "trim", [0, cy + d * 0.09, t / 2 + 0.03], { turn: [["z", int(1, 11) * 30]] });
    k.add("minute hand", "box", [0.03, d * 0.32, 0.01], "trim", [0, cy + d * 0.14, t / 2 + 0.04], { turn: [["z", int(1, 11) * 30]] });
    k.add("foot", pick(["sphere", "box", "cylinder"]), [0.1, 0.12, 0.1], "trim", [d * 0.3, 0.06, 0], { mirror: ["x"] });
    if (chance(0.5)) {
      k.add("bell", "sphere", [0.3, 0.2, 0.3], "trim", [d * 0.28, d + 0.15, 0], { mirror: ["x"] });
      k.add("hammer", "cylinder", [0.03, 0.2, 0.03], "trim", [0, d + 0.2, 0]);
    }
    if (chance(0.3)) k.add("ring", "torus", [d * 0.9, d * 0.9, 0.05], "trim", [0, cy, t / 2 + 0.01]);
    return { materials: mats(pick([metal, plastic, wood])(), ["matte", pick(["ivory", "white", "cream"])], ["matte", "black"]), parts: k.parts };
  },
  "speaker box"() {
    const k = kit();
    const W = u(0.9, 1.3), H = u(1.6, 2.4), D = u(0.8, 1.1);
    k.add("cabinet", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.03 });
    const wd = W * 0.75;
    k.add("woofer", "cylinder", [wd, 0.06, wd], "secondary", [0, H * 0.33, D / 2 + 0.03], { turn: [["x", 90]] });
    k.add("woofer cap", "sphere", [wd * 0.3, wd * 0.3, 0.1], "trim", [0, H * 0.33, D / 2 + 0.06]);
    k.add("tweeter", "cylinder", [W * 0.3, 0.05, W * 0.3], "secondary", [0, H * 0.75, D / 2 + 0.025], { turn: [["x", 90]] });
    if (chance(0.5)) k.add("port", "cylinder", [0.14, 0.04, 0.14], "trim", [chance(0.5) ? -0.15 : 0, H * 0.08 + 0.1, D / 2 + 0.01], { turn: [["x", 90]] });
    const port = k.get("port");
    if (port && port.at[0] !== 0) port.linear = { count: 2, axis: "x", step: 0.3 };
    if (chance(0.4)) k.add("power light", "sphere", [0.04, 0.04, 0.04], "accent", [W / 2 - 0.1, H - 0.1, D / 2 + 0.01]);
    if (chance(0.4)) {
      k.lift(0.06, []);
      k.add("foot", "cylinder", [0.12, 0.06, 0.12], "trim", [W / 2 - 0.12, 0.03, D / 2 - 0.12], { mirror: ["x", "z"] });
    }
    return { materials: mats(pick([wood, painted])(), ["matte", pick(["black", "charcoal", "slate"])], glow(), metal()), parts: k.parts };
  },
  synthesizer() {
    const k = kit();
    const W = u(2.8, 3.6), D = u(0.9, 1.2), H = u(0.15, 0.25, 0.01);
    k.add("chassis", "box", [W, H, D], "primary", [0, H / 2, 0], { bevel: 0.02 });
    const n = int(10, 15), kw = r2((W * 0.8) / n);
    k.add("white key", "box", [kw - 0.01, 0.04, D * 0.4], "secondary", [-W * 0.4 + kw / 2, H + 0.02, D * 0.25], { linear: { count: n, axis: "x", step: kw } });
    k.add("black key", "box", [kw * 0.55, 0.05, D * 0.24], "trim", [-W * 0.4 + kw, H + 0.045, D * 0.17], { linear: { count: Math.min(6, n - 1), axis: "x", step: r2(kw * 2) } });
    k.add("knob", "cylinder", [0.1, 0.08, 0.1], "accent", [-W * 0.35, H + 0.04, -D * 0.25], { linear: { count: int(4, 8), axis: "x", step: 0.2 } });
    if (chance(0.6)) k.add("screen", "box", [0.6, 0.02, 0.25], "detail", [W * 0.28, H + 0.01, -D * 0.25]);
    if (chance(0.5)) k.add("end cheek", "box", [0.1, H + 0.15, D], "highlight", [W / 2 + 0.05, (H + 0.15) / 2, 0], { mirror: ["x"] });
    return { materials: mats(plastic(), ["glossy", "white"], ["glossy", "black"], plastic(), glow(), wood()), parts: k.parts };
  },
  telescope() {
    const k = kit();
    const L = u(2.2, 3.2), td = u(0.3, 0.45), mh = u(1.6, 2.2), tilt = int(20, 40), cy = mh + 0.25;
    k.add("leg", "cylinder", [0.06, mh, 0.06], "secondary", [0.35, mh / 2, 0], { radial: 3, turn: [["z", int(12, 20)]] });
    k.add("mount", "box", [0.25, 0.25, 0.25], "secondary", [0, mh, 0]);
    const aim = [["x", 90 - tilt]];
    k.add("tube", "cylinder", [td, L, td], "primary", [0, cy, 0], { turn: aim, taper: chance(0.4) ? 0.85 : undefined });
    k.add("eyepiece", "cylinder", [0.08, 0.25, 0.08], "trim", [0.1, cy - sinD(tilt) * L * 0.4, -cosD(tilt) * L * 0.4], { turn: [["z", 90]] });
    k.add("lens", "cylinder", [td * 0.9, 0.02, td * 0.9], "accent", [0, cy + sinD(tilt) * L * 0.5, cosD(tilt) * L * 0.5], { turn: aim });
    if (chance(0.5)) k.add("finder scope", "cylinder", [0.08, L * 0.3, 0.08], "trim", [0, cy + td / 2 + 0.06, 0], { turn: aim });
    if (chance(0.4)) k.add("tray", "box", [0.4, 0.03, 0.4], "secondary", [0, mh * 0.4, 0], { turn: [["y", 45]] });
    return { materials: mats(pick([painted, metal])(), metal(), glass(), ["matte", "black"]), parts: k.parts };
  },
};

Object.assign(
  RECIPES,
  buildExtraRecipes({ kit, u, r2, int, pick, chance, wood, painted, metal, plastic, glow, glass, stone, mats, sinD, cosD }),
);

export const POOLS = {
  train: {
    furniture: ["wooden desk", "cafe chair", "bookshelf", "bedside lamp", "coffee table", "sofa", "bed", "wardrobe"],
    prop: ["treasure chest", "ceramic mug", "desk monitor", "lantern post", "water bottle", "wooden barrel", "anvil", "table globe"],
    vehicle: ["delivery van", "hover scooter", "mine cart", "cargo boat", "toy plane", "motorcycle", "helicopter", "train locomotive"],
    instrument: ["retro radio", "arcade cabinet", "camera body", "desk clock", "speaker box", "electric guitar", "drum kit", "turntable"],
    character: ["knight", "robot", "wizard", "astronaut", "pirate", "ninja", "farmer", "mage"],
    creature: ["cat", "wolf", "dragon", "owl", "frog", "turtle", "bear", "deer"],
    enemy: ["slime", "skeleton", "stone golem", "sentry turret", "shadow imp", "mimic chest", "spider bot", "fire elemental"],
    weapon: ["broadsword", "battle axe", "longbow", "magic staff", "heater shield", "warhammer", "crossbow", "spear"],
    building: ["cottage", "watchtower", "stone bridge", "wishing well", "lighthouse", "tent", "shrine", "barn"],
    nature: ["pine tree", "oak tree", "boulder", "giant mushroom", "cactus", "crystal cluster", "fern bush", "campfire"],
    machine: ["generator", "tower crane", "drill press", "windmill", "conveyor belt", "water pump", "vending machine", "printer"],
    item: ["potion bottle", "skeleton key", "cut gem", "backpack", "scroll", "gold coin", "medkit", "flashlight"],
  },
  test: {
    furniture: ["bar stool", "nightstand"],
    prop: ["compass box", "trophy cup"],
    vehicle: ["kayak", "tractor"],
    instrument: ["synthesizer", "telescope"],
    character: ["ranger", "mech pilot"],
    creature: ["fox", "penguin"],
    enemy: ["ice wraith", "bone knight"],
    weapon: ["katana", "halberd"],
    building: ["gazebo", "gatehouse"],
    nature: ["palm tree", "stump"],
    machine: ["lathe", "steam boiler"],
    item: ["pocket watch", "spellbook"],
  },
};
export const KINDS = [
  "furniture", "prop", "vehicle", "instrument",
  "character", "creature", "enemy", "weapon",
  "building", "nature", "machine", "item",
];

/** Drop undefined extras so the writer only sees real options. */
export const clean = (p) => Object.fromEntries(Object.entries(p).filter(([, v]) => v !== undefined));

if (import.meta.url === pathToFileURL(path.resolve(process.argv[1] ?? "")).href) {
  await runGherkinGenerator({
    title: "Procedural 3D Asset Gherkin IR (v3)",
    repo: "procedural-3d",
    defaultOut: "training-cache/gherkin-3d-v3",
    steps: STEPS,
    kinds: KINDS,
    pools: POOLS,
    buildFeature(kind, pool) {
      const asset = pick(pool[kind]);
      const { materials, parts } = RECIPES[asset]();
      resolveMounts(parts);
      const used = new Set(parts.map((p) => p.slot));
      return {
        domain: `${kind}:${asset}`,
        ...featureOf({
          name: cap(asset),
          kind,
          thing: an(asset),
          // Only the slots a part uses, in slot order, so the Background never lists a dead material.
          materials: materials.filter(([slot]) => used.has(slot)),
          light: chance(0.75) ? pick(LIGHTS) : undefined,
          parts: parts.map(clean),
          pitch: chance(0.95),
          grid: GRID,
        }),
      };
    },
  });
}
