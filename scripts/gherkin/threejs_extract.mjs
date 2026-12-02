// Runs every asset page of ccore/ThreeJS-3D-GLB-Assets (fetched by threejs_fetch.mjs) in headless
// Chrome and records the meshes its GLB export would contain, for asset_3d_import.mjs.
//
// The pages are model-written HTML/JS, so they only ever run inside Chrome's sandbox, with every
// request intercepted: the page itself and three.js (cached per exact version from jsdelivr, the CDN
// the pages name) are served locally, everything else is aborted. Two modules are swapped:
//   - "three" -> a shim re-exporting the real build, with a WebGLRenderer/PMREMGenerator that draw
//     nothing (no GPU work) and a Scene that registers itself;
//   - examples/jsm/exporters/GLTFExporter.js -> a recorder: the page's own Export GLB button is
//     clicked, and whatever object it hands the exporter is what gets walked.
// Output: <out>/scenes.jsonl, one line per asset: {id, title, domain, split, source, meshes: [...]}
// with each mesh's geometry type/parameters/local bbox, world matrix, material and name chain.
//
//   node scripts/gherkin/threejs_extract.mjs [--data data/threejs-glb-assets] [--limit 50] [--tabs 4]
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "./lib.mjs";

const args = parseArgs();
const DATA = args.data ?? "data/threejs-glb-assets";
const LIMIT = Number(args.limit ?? Infinity);
const TABS = Number(args.tabs ?? 4);
const ONLY = args.only ? new Set(args.only.split(",")) : null;
const { chromium } = await import(pathToFileURL(path.resolve(args.playwright ?? "../yumon-search/node_modules/playwright-core/index.mjs")).href);

const CDN = path.join(DATA, "cdn");
const rows = fs.readFileSync(path.join(DATA, "conversations.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l))
  .filter((r) => !ONLY || ONLY.has(r.id)).slice(0, LIMIT);
const outFile = path.join(DATA, "scenes.jsonl");
const done = new Set(fs.existsSync(outFile) && !ONLY ? fs.readFileSync(outFile, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).id) : []);
const out = fs.createWriteStream(outFile, { flags: ONLY ? "w" : "a" });

/** three.js file for a version, from the local cache or (once) from jsdelivr. */
async function threeFile(version, file) {
  const local = path.join(CDN, version, file);
  if (!local.startsWith(path.join(CDN, version))) throw new Error(`bad path ${file}`);
  if (fs.existsSync(local)) return fs.readFileSync(local);
  const r = await fetch(`https://cdn.jsdelivr.net/npm/three@${version}/${file}`);
  if (!r.ok) throw new Error(`three@${version}/${file}: HTTP ${r.status}`);
  const buf = Buffer.from(await r.arrayBuffer());
  fs.mkdirSync(path.dirname(local), { recursive: true });
  fs.writeFileSync(local, buf);
  return buf;
}

const SHIM = `
export * from "./three.module.real.js";
import * as T from "./three.module.real.js";
export class Scene extends T.Scene {
  constructor() { super(); (globalThis.__scenes ||= []).push(this); }
}
// Draws nothing: the scene graph is all we read.
export class WebGLRenderer {
  constructor() {
    this.domElement = document.createElement("canvas");
    this.shadowMap = { enabled: false, type: 0, autoUpdate: true };
    this.capabilities = { getMaxAnisotropy: () => 1, isWebGL2: true, maxTextures: 16, precision: "highp" };
    this.info = { render: {}, memory: {}, programs: [] };
    this.xr = { enabled: false, addEventListener() {}, setSession() {}, isPresenting: false };
    this.outputColorSpace = "srgb";
    return new Proxy(this, { get: (t, k) => (k in t || typeof k === "symbol" ? t[k] : () => {}) });
  }
  getPixelRatio() { return 1; }
  getSize(v) { return v.set(800, 600); }
  getContext() { return null; }
  setAnimationLoop(fn) { globalThis.__loop = fn; }
}
export class PMREMGenerator {
  fromScene() { return { texture: new T.Texture(), dispose() {} }; }
  fromEquirectangular() { return { texture: new T.Texture(), dispose() {} }; }
  fromCubemap() { return { texture: new T.Texture(), dispose() {} }; }
  compileEquirectangularShader() {}
  compileCubemapShader() {}
  dispose() {}
}
`;
const EXPORTER = `
export class GLTFExporter {
  register() { return this; }
  parse(input, onDone) { globalThis.__exported = input; onDone?.(new ArrayBuffer(0)); }
  parseAsync(input) { globalThis.__exported = input; return Promise.resolve(new ArrayBuffer(0)); }
}
`;

/** In-page: the meshes of what was exported (or of the busiest Scene), with what the importer needs. */
function walk() {
  const pick = () => {
    const e = globalThis.__exported;
    if (Array.isArray(e)) return { roots: e, how: "export" };
    if (e && e.isObject3D) return { roots: [e], how: "export" };
    const scenes = (globalThis.__scenes ?? []).map((s) => {
      let n = 0;
      s.traverse((o) => o.isMesh && n++);
      return [s, n];
    }).sort((a, b) => b[1] - a[1]);
    return scenes.length ? { roots: [scenes[0][0]], how: "scene" } : { roots: [], how: "none" };
  };
  const { roots, how } = pick();
  const avg = (tex) => {
    try {
      const img = tex?.image;
      if (!img || !(img.width > 0)) return null;
      const c = document.createElement("canvas");
      c.width = c.height = 4;
      const g = c.getContext("2d");
      g.drawImage(img, 0, 0, 4, 4);
      const d = g.getImageData(0, 0, 4, 4).data;
      const s = [0, 0, 0];
      for (let i = 0; i < d.length; i += 4) for (let k = 0; k < 3; k++) s[k] += d[i + k];
      return s.map((v) => Math.round(v / 16));
    } catch { return null; }
  };
  const visible = (o, root) => {
    for (let p = o; p; p = p.parent) {
      if (!p.visible) return false;
      if (p === root) break;
    }
    return true;
  };
  const meshes = [];
  for (const root of roots) {
    root.updateMatrixWorld?.(true);
    root.traverse((o) => {
      if (!o.isMesh || !visible(o, root) || meshes.length > 600) return;
      const g = o.geometry;
      if (!g) return;
      if (!g.boundingBox) g.computeBoundingBox();
      if (!g.boundingBox || g.boundingBox.isEmpty()) return;
      const m = Array.isArray(o.material) ? o.material[0] : o.material;
      if (!m || m.visible === false || (m.transparent && m.opacity < 0.05)) return;
      // Vertex colours (vertexColors: true) tint the material colour: keep their average.
      let vcolor = null;
      const ca = g.attributes?.color;
      if (m.vertexColors && ca && ca.count) {
        const s = [0, 0, 0], step = Math.max(1, Math.floor(ca.count / 2000));
        let k = 0;
        for (let i = 0; i < ca.count; i += step, k++) {
          s[0] += ca.getX(i);
          s[1] += ca.getY(i);
          s[2] += ca.getZ(i);
        }
        // Vertex colours are linear; the averaged value goes back to sRGB 0..255 like the map average.
        vcolor = s.map((v) => {
          const c = v / k;
          return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055));
        });
      }
      const params = {};
      for (const [k, v] of Object.entries(g.parameters ?? {})) if (typeof v === "number" || typeof v === "boolean") params[k] = v;
      const names = [];
      for (let p = o; p && p !== root.parent; p = p.parent) if (p.name) names.push(p.name);
      const base = {
        type: g.type, params, bbox: [g.boundingBox.min.toArray(), g.boundingBox.max.toArray()], names,
        material: {
          type: m.type, color: m.color?.getHexString?.() ?? null, roughness: m.roughness ?? null, metalness: m.metalness ?? null,
          emissive: m.emissive?.getHexString?.() ?? null, emissiveIntensity: m.emissiveIntensity ?? null,
          opacity: m.opacity ?? 1, transparent: !!m.transparent, transmission: m.transmission ?? 0, map: avg(m.map), vcolor, name: m.name || null,
        },
      };
      if (o.isInstancedMesh) {
        const mat = new o.matrixWorld.constructor();
        for (let i = 0; i < Math.min(o.count, 200); i++) {
          o.getMatrixAt(i, mat);
          meshes.push({ ...base, matrix: mat.clone().premultiply(o.matrixWorld).toArray() });
        }
      } else meshes.push({ ...base, matrix: o.matrixWorld.toArray() });
    });
  }
  return { how, meshes };
}

const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--disable-gpu"] });
const ctx = await browser.newContext({ viewport: { width: 800, height: 600 }, acceptDownloads: false });
let html = "";
const pages = new Map(); // page -> row html
await ctx.route("**/*", async (route) => {
  const url = new URL(route.request().url());
  try {
    if (url.hostname === "asset.local") {
      return route.fulfill({ contentType: "text/html", body: pages.get(route.request().frame()?.page()) ?? html });
    }
    const m = /^\/(?:npm\/)?three@([\d.]+)\/(.+)$/.exec(url.pathname);
    if ((url.hostname === "cdn.jsdelivr.net" || url.hostname === "unpkg.com") && m) {
      const [, version, file] = m;
      if (file === "build/three.module.js") return route.fulfill({ contentType: "text/javascript", body: SHIM });
      if (/exporters\/GLTFExporter\.js$/.test(file)) return route.fulfill({ contentType: "text/javascript", body: EXPORTER });
      const real = file === "build/three.module.real.js" ? "build/three.module.js" : file;
      return route.fulfill({ contentType: "text/javascript", body: await threeFile(version, real) });
    }
  } catch (e) {
    console.error(`\n  ${url.href}: ${e.message}`);
  }
  return route.abort();
});

const stats = { run: 0, export: 0, scene: 0, none: 0, error: 0, skipped: done.size };
async function one(row) {
  const page = await ctx.newPage();
  pages.set(page, row.html.replace(/^[\s\S]*?(<!DOCTYPE|<html)/i, "$1").replace(/```[\s\S]*$/, ""));
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  let rec = { id: row.id, title: row.title, domain: row.domain, split: row.split, how: "none", meshes: [], errors };
  try {
    await page.goto("http://asset.local/index.html", { waitUntil: "load", timeout: 20_000 });
    await page.waitForTimeout(800);
    const btn = page.locator("button, [role=button], a").filter({ hasText: /export|download|glb/i }).first();
    if (await btn.count()) await btn.click({ timeout: 3000, force: true }).catch(() => {});
    await page.waitForTimeout(300);
    rec = { ...rec, ...(await page.evaluate(walk)) };
  } catch (e) {
    errors.push(String(e.message).split("\n")[0]);
  } finally {
    pages.delete(page);
    await page.close().catch(() => {});
  }
  stats.run++;
  stats[rec.how]++;
  if (!rec.meshes.length) stats.error++;
  rec.errors = errors.slice(0, 3);
  out.write(JSON.stringify(rec) + "\n");
  process.stdout.write(`\r${stats.run}/${rows.length - done.size}  export ${stats.export}  scene ${stats.scene}  empty ${stats.error}   `);
}

const queue = rows.filter((r) => !done.has(r.id));
await Promise.all(Array.from({ length: TABS }, async () => {
  for (let r; (r = queue.shift()); ) await one(r);
}));
out.end();
await browser.close();
console.log(`\n${JSON.stringify(stats)}`);
