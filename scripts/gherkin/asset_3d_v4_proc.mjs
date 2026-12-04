// Procedural 3D Asset Gherkin v4 (asset_3d_v4.ts): converts the procedural recipes in
// asset_3d.mjs into v4 format (no numbers; library-backed part names + relative placement/size),
// writing <out> (train) and <out>-test (test themes).
//
//   node scripts/gherkin/asset_3d_v4_proc.mjs [--out training-cache/gherkin-3d-v4-proc] [--per-object 100] [--test-per-object 25] [--context 512] [--seed 42]
import { pick, chance, shuffle, parseArgs, loadTokenCounter, seed } from "./lib.mjs";
import { LIGHTS } from "./asset_3d_ir.mjs";
import { RECIPES, POOLS, KINDS, resolveMounts } from "./asset_3d.mjs";
import { buildLibrary, writeV4Datasets } from "./asset_3d_v4_fit.mjs";
import { I3, mul, rot, halfBox, copiesOf } from "./asset_3d_v4.ts";

const args = parseArgs();
const OUT = args.out ?? "training-cache/gherkin-3d-v4-proc";
const PER_OBJECT = args["per-object"] !== undefined ? Number(args["per-object"]) : (args.count === undefined ? 100 : 0);
const TEST_PER_OBJECT = args["test-per-object"] !== undefined ? Number(args["test-per-object"]) : (args["test-count"] === undefined ? 25 : 0);
const COUNT = Number(args.count ?? 10000);
const TEST_COUNT = Number(args["test-count"] ?? 400);
const CONTEXT = Number(args.context ?? 512);
const MIN_PARTS = Number(args["min-parts"] ?? 2);
const MIN_ASSETS = Number(args["min-assets"] ?? 3);
const LAMBDA = Number(args.lambda ?? 0.004);
const SEED = Number(args.seed ?? 42);

seed(SEED);
const count = await loadTokenCounter(args.tokenizer, args.hyperfield);

const AX = { x: 0, y: 1, z: 2 };

function geoOf(p) {
  switch (p.prim) {
    case "box": return { g: "Box" };
    case "sphere": return { g: "Sphere", p: { widthSegments: 24, heightSegments: 16 } };
    case "cone": return { g: "Cone", p: { radialSegments: 16 } };
    case "capsule": return { g: "Capsule" };
    case "torus": return { g: "Torus" };
    case "cylinder":
      if (p.taper !== undefined && p.taper !== 1) {
        const mx = Math.max(1, p.taper);
        return { g: "Cylinder", p: { radiusTop: Math.round((p.taper / mx) * 1000) / 1000, radiusBottom: Math.round((1 / mx) * 1000) / 1000, radialSegments: 16 } };
      }
      return { g: "Cylinder", p: { radialSegments: 16 } };
    default: return { g: "Box" };
  }
}

function buildPreparedAsset(id, kind, assetName, split) {
  const { materials, parts: rawParts } = RECIPES[assetName]();
  resolveMounts(rawParts);

  const parts = rawParts.map((p, i) => {
    const R = (p.turn ?? []).reduce((m, [axis, deg]) => mul(rot(AX[axis], deg), m), I3);
    const mirror = (p.mirror ?? []).map((a) => AX[a]).filter((a) => a !== undefined);
    const linear = p.linear ? { count: p.linear.count, axis: AX[p.linear.axis], step: p.linear.step } : undefined;
    return {
      order: i,
      base: p.name.trim().toLowerCase(),
      geo: geoOf(p),
      size: p.size.map((v) => Math.max(0.002, v)),
      at: [...p.at],
      R,
      slot: p.slot,
      radial: p.radial,
      linear,
      mirror,
    };
  });

  // Compute world bounds across all copies and normalize largest side to 1.
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const p of parts) {
    const h = halfBox(p.R, p.size);
    const lin = p.linear
      ? { count: p.linear.count, axis: p.linear.axis, sign: Math.sign(p.linear.step) || 1, spacing: Math.abs(p.linear.step) / Math.max(1e-6, 2 * h[p.linear.axis]) }
      : undefined;
    for (const c of copiesOf({ radial: p.radial, linear: lin, mirror: p.mirror }, p.at, p.R, h)) {
      const ch = halfBox(c.m, p.size);
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], c.at[k] - ch[k]);
        hi[k] = Math.max(hi[k], c.at[k] + ch[k]);
      }
    }
  }
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
  const locked = new Set(parts.flatMap((p) => [...p.mirror, ...(p.radial && p.radial > 1 ? [0, 2] : [])]));
  const center = [locked.has(0) ? 0 : (lo[0] + hi[0]) / 2, lo[1], locked.has(2) ? 0 : (lo[2] + hi[2]) / 2];

  for (const p of parts) {
    p.at = p.at.map((v, k) => (v - center[k]) / span);
    p.size = p.size.map((v) => Math.max(0.002, v / span));
    if (p.linear) p.linear = { ...p.linear, step: p.linear.step / span };
    p.copies = (p.radial ?? 1) * (p.linear?.count ?? 1) * 2 ** p.mirror.length;
    const h = halfBox(p.R, p.size);
    const lin = p.linear
      ? { count: p.linear.count, axis: p.linear.axis, sign: Math.sign(p.linear.step) || 1, spacing: Math.abs(p.linear.step) / Math.max(1e-6, 2 * h[p.linear.axis]) }
      : undefined;
    p.boxes = copiesOf({ radial: p.radial, linear: lin, mirror: p.mirror }, p.at, p.R, h)
      .map((cp) => [cp.at.map((v, k) => v - h[k]), cp.at.map((v, k) => v + h[k])]);
  }

  return {
    id,
    split,
    kind,
    title: assetName,
    pitch: chance(0.95),
    light: chance(0.75) ? pick(LIGHTS) : undefined,
    materials,
    parts,
  };
}

const t0 = Date.now();
function samplePairs(pool, totalCount, perObject) {
  if (perObject > 0) {
    const pairs = [];
    for (const kind of KINDS) {
      for (const assetName of pool[kind]) {
        for (let i = 0; i < perObject; i++) pairs.push([kind, assetName]);
      }
    }
    return shuffle(pairs);
  }
  const pairs = [];
  for (let i = 0; i < totalCount; i++) {
    const kind = pick(KINDS);
    pairs.push([kind, pick(pool[kind])]);
  }
  return pairs;
}

const prepared = [];
const trainPairs = samplePairs(POOLS.train, COUNT, PER_OBJECT);
for (let i = 0; i < trainPairs.length; i++) {
  const [kind, assetName] = trainPairs[i];
  prepared.push(buildPreparedAsset(`proc-${String(i).padStart(6, "0")}`, kind, assetName, "train"));
}
const testPairs = samplePairs(POOLS.test, TEST_COUNT, TEST_PER_OBJECT);
for (let i = 0; i < testPairs.length; i++) {
  const [kind, assetName] = testPairs[i];
  prepared.push(buildPreparedAsset(`proc-test-${String(i).padStart(5, "0")}`, kind, assetName, "validation"));
}

const lib = buildLibrary(prepared.filter((a) => a.split !== "validation"), MIN_ASSETS);
console.log(`prepared ${prepared.length} procedural assets in ${((Date.now() - t0) / 1000).toFixed(1)} s; library ${Object.keys(lib).length} names`);

const stats = writeV4Datasets(prepared, lib, {
  count,
  context: CONTEXT,
  minParts: MIN_PARTS,
  minAssets: MIN_ASSETS,
  lambda: LAMBDA,
  out: OUT,
  generator: "scripts/gherkin/asset_3d_v4_proc.mjs",
  title: "Procedural 3D Assets as asset_3d Gherkin v4",
  repo: "procedural-3d-v4",
  totalAssets: prepared.length,
});
console.log(JSON.stringify({ skipped: stats.skipped, by_kind: stats.by_kind, seconds: Math.round((Date.now() - t0) / 1000) }));
