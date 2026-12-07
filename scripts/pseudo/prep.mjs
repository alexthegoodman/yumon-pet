// Walk TypeScript repos, convert units to pseudo-code, keep those that fit the context,
// and write a seeded selection mixed across groups for cache_samples (`--kind pseudo-code`).
//
//   node scripts/pseudo/prep.mjs --src D:/projects/ts-code --out training-cache/pseudo-ts --max 16384
//
// Groups: algorithms (TheAlgorithms), utilities (es-toolkit, date-fns), app-self (app code
// whose references are mostly its own names or known globals) and app-glue (the rest).
// Outputs: units.jsonl ({repo, file, line, kind, name, group, tokens, text}), preview.md, stats.json.
import fs from "node:fs";
import path from "node:path";
import { fileUnits } from "./to_pseudo.mjs";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1]]);
  return acc;
}, []));
const SRC = args.src ?? "D:/projects/ts-code";
const OUT = args.out ?? "training-cache/pseudo-ts";
const MAX = Number(args.max ?? 16384);
const CONTEXT = Number(args.context ?? 256);
const MIN_TOKENS = Number(args["min-tokens"] ?? 40);
const PER_FILE = Number(args["per-file"] ?? 6);
const SELF_CONTAINED = Number(args["self-contained"] ?? 0.25);
const SEED = Number(args.seed ?? 4815162342 % 2 ** 32);
const TOKENIZER = args.tokenizer ?? "yumon_bpe/tokenizer.json";
const HYPERFIELD = args.hyperfield ?? "../hyperfield/dist/index.js";
const RAW = "raw" in args && args.raw !== "false";

const REPO_GROUP = { TheAlgorithms_TypeScript: "algorithms", doocs_leetcode: "algorithms", "trekhleb_javascript-algorithms": "algorithms",
  "toss_es-toolkit": "utilities", "date-fns_date-fns": "utilities", remeda_remeda: "utilities", sodiray_radash: "utilities" };
// Plain JavaScript is read only from these curated repos (app repos ship bundles and configs as .js).
const JS_REPOS = new Set(["trekhleb_javascript-algorithms"]);
// Target shares; a group short of its share passes the rest down this list in order.
const SHARES = { algorithms: 0.15, utilities: 0.25, "app-self": 0.4, "app-glue": 0.2 };
const FALLBACK = ["app-self", "utilities", "app-glue", "algorithms"];

const SKIP_DIRS = new Set(["node_modules", ".git", "dist", "build", "out", ".next", ".turbo", "coverage",
  "generated", "__generated__", "vendor", "__snapshots__", "fixtures", "__fixtures__", ".cache", "storybook-static",
  "locale", "benchmarks", "docs", "test", "tests", "__tests__"]);
const SKIP_FILE = /\.d\.ts$|\.min\.|\.gen(erated)?\.ts$|\.(spec|test|bench)\.[jt]s$|\.test-d\.ts$|\.stories\.ts$/;

function* walk(dir, js) {
  let entries;
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
  for (const e of entries) {
    if (e.isSymbolicLink()) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) { if (!SKIP_DIRS.has(e.name)) yield* walk(p, js); }
    else if ((e.name.endsWith(".ts") || (js && e.name.endsWith(".js"))) && !SKIP_FILE.test(e.name)) yield p;
  }
}

function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(SEED);
const shuffle = (xs) => { for (let i = xs.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [xs[i], xs[j]] = [xs[j], xs[i]]; } return xs; };

const hf = await import(path.resolve(HYPERFIELD).replace(/\\/g, "/").replace(/^([A-Za-z]):/, "file:///$1:"));
const tok = hf.text.Tokenizer.fromJSON(fs.readFileSync(TOKENIZER, "utf8"));
const budget = CONTEXT - 2; // BOS + EOS

const stats = { files: 0, parse_errors: 0, units: 0, unsupported: {}, too_long: 0, too_short: 0, fields_only: 0,
  duplicate: 0, odd: 0, kept: 0, candidates: {}, by_group: {}, by_repo: {}, by_kind: {} };
const pools = {}; // group -> repo -> units
const seen = new Set();
const started = Date.now();

for (const repo of fs.readdirSync(SRC, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name)) {
  for (const file of walk(path.join(SRC, repo), JS_REPOS.has(repo))) {
    let source;
    try {
      if (fs.statSync(file).size > 300_000) continue;
      source = fs.readFileSync(file, "utf8");
    } catch { continue; }
    stats.files++;
    let r;
    try { r = fileUnits(file, source); } catch { stats.parse_errors++; continue; }
    for (const [k, n] of Object.entries(r.skipped)) stats.unsupported[k] = (stats.unsupported[k] ?? 0) + n;
    stats.units += r.units.length;
    const fits = (u) => {
      const sample = RAW ? u.source : u.text;
      if (u.tokens === undefined) u.tokens = tok.encode(sample, { addSpecialTokens: false }).length;
      return u.tokens <= budget;
    };
    // A class that fits whole replaces its method units.
    const wholeClasses = new Set(r.units.filter((u) => u.kind === "class" && fits(u)).map((u) => u.name));
    const keep = {};
    for (const u of r.units) {
      if (u.kind === "method" && wholeClasses.has(u.name.split(".")[0])) continue;
      if (u.kind === "class" && !wholeClasses.has(u.name)) { stats.too_long++; continue; }
      if (!fits(u)) { stats.too_long++; continue; }
      // At least two real body lines: one-line wrappers, setters and getters teach little.
      const body = u.text.split("\n").filter((l) => !/^(note: |class |[{}]$|\}|(static |async )*(generator )?function |constructor|(static )?(property|setter) )/.test(l));
      if (u.tokens < MIN_TOKENS || body.length < 2) { stats.too_short++; continue; }
      // A class of bare fields is a list of names, not code.
      if (u.kind === "class" && !/^(static |async )*(generator )?function |^constructor|^(static )?(property|setter) /m.test(u.text)) { stats.fields_only++; continue; }
      // Base64, minified data and non-Latin text are not code worth learning.
      if (/[^\x00-\x7f]{8,}/.test(u.text) || /[A-Za-z0-9+/=]{80,}/.test(u.text)) { stats.odd++; continue; }
      const sample = RAW ? u.source : u.text;
      const key = sample.replace(/\s+/g, " ");
      if (seen.has(key)) { stats.duplicate++; continue; }
      seen.add(key);
      const group = REPO_GROUP[repo] ?? (u.external <= SELF_CONTAINED ? "app-self" : "app-glue");
      (keep[group] ??= []).push({ repo, file: path.relative(SRC, file).replace(/\\/g, "/"), line: u.line, kind: u.kind,
        name: u.name, group, external: Number(u.external.toFixed(3)), tokens: u.tokens, text: sample, source: u.source });
    }
    for (const [group, units] of Object.entries(keep)) {
      ((pools[group] ??= {})[repo] ??= []).push(...shuffle(units).slice(0, PER_FILE));
    }
  }
  console.log(`${repo}: done (${((Date.now() - started) / 1000).toFixed(0)} s, ${stats.files} files so far)`);
}

/** Up to n units of a group, round-robin over its repos so one repo cannot fill it. */
function take(group, n) {
  const queues = Object.values(pools[group] ?? {}).map((q) => shuffle(q));
  const out = [];
  while (out.length < n && queues.some((q) => q.length)) {
    for (const q of queues) if (q.length && out.length < n) out.push(q.shift());
  }
  return out;
}
for (const [g, byRepo] of Object.entries(pools)) stats.candidates[g] = Object.values(byRepo).reduce((a, q) => a + q.length, 0);

const picked = [];
let spare = 0;
for (const g of Object.keys(SHARES)) {
  const got = take(g, Math.round(MAX * SHARES[g]));
  spare += Math.round(MAX * SHARES[g]) - got.length;
  picked.push(...got);
}
for (const g of FALLBACK) {
  if (spare <= 0) break;
  const got = take(g, spare); // take() reads what is left in the pools
  spare -= got.length;
  picked.push(...got);
}
picked.length = Math.min(picked.length, MAX);
shuffle(picked);

for (const u of picked) {
  stats.by_group[u.group] = (stats.by_group[u.group] ?? 0) + 1;
  stats.by_repo[u.repo] = (stats.by_repo[u.repo] ?? 0) + 1;
  stats.by_kind[u.kind] = (stats.by_kind[u.kind] ?? 0) + 1;
}
stats.kept = picked.length;
const toks = picked.map((u) => u.tokens).sort((a, b) => a - b);
stats.tokens = { total: toks.reduce((a, b) => a + b, 0), mean: Math.round(toks.reduce((a, b) => a + b, 0) / toks.length),
  p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) };
stats.seconds = Math.round((Date.now() - started) / 1000);

fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, "units.jsonl"), picked.map(({ source, ...u }) => JSON.stringify(u)).join("\n") + "\n");
fs.writeFileSync(path.join(OUT, "stats.json"), JSON.stringify(stats, null, 2));
// Preview: a few from each group, original TypeScript next to its pseudo-code.
const per = Number(args.preview ?? 6);
const preview = Object.keys(SHARES).flatMap((g) => picked.filter((u) => u.group === g).slice(0, per));
fs.writeFileSync(path.join(OUT, "preview.md"), `# Pseudo-code preview\n\n${preview.map((u, i) =>
  `## ${i + 1}. [${u.group}] ${u.repo}/${u.file}:${u.line} (${u.kind} ${u.name}, ${u.tokens} tokens)\n\n\`\`\`ts\n${u.source}\n\`\`\`\n\n\`\`\`\n${u.text}\n\`\`\`\n`).join("\n")}`);
console.log(JSON.stringify(stats, null, 2));
