// Shared helpers for the procedural Gherkin generator (generate.mjs, creative.mjs, games.mjs,
// and specialist generators: idea.mjs, ml_arch.mjs, short_article.mjs, motion_video.mjs, asset_3d.mjs).
// One seeded stream: call seed() once before generating.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { writeGrammar } from "./grammar.mjs";

function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
let rng = mulberry32(0);
export const seed = (s) => { rng = mulberry32(s); };
export const rand = () => rng();
export const int = (lo, hi) => lo + Math.floor(rand() * (hi - lo + 1));
export const pick = (xs) => xs[Math.floor(rand() * xs.length)];
export const chance = (p) => rand() < p;
export const shuffle = (xs) => { xs = [...xs]; for (let i = xs.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [xs[i], xs[j]] = [xs[j], xs[i]]; } return xs; };
export const two = (xs) => { const [a, b] = shuffle(xs); return [a, b ?? a]; };
export const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
export const an = (w) => (/^[aeiou]/i.test(w) ? "an " : "a ") + w;
// Scenario: title [key, slots], given/when/then step lists, optional second When/Then phase.
export const sc = (title, given, when, then, when2, then2) => ({ title, given, when, then, when2, then2 });
// [key, slots] when cond, else nothing; spread into a step list.
export const maybe = (p, step) => (chance(p) ? [step] : []);

export function parseArgs(argv = process.argv.slice(2)) {
  return Object.fromEntries(argv.reduce((acc, a, i, all) => {
    if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1] ?? "true"]);
    return acc;
  }, []));
}

export async function loadTokenCounter(tokenizerPath = "yumon_bpe/tokenizer.json", hyperfieldPath = "../hyperfield/dist/index.js") {
  const hf = await import(pathToFileURL(path.resolve(hyperfieldPath)).href);
  const tok = hf.text.Tokenizer.fromJSON(fs.readFileSync(tokenizerPath, "utf8"));
  return (text) => tok.encode(text, { addSpecialTokens: false }).length;
}

/**
 * Shared runner for closed-template Gherkin IR generators.
 * Expects `buildFeature(kind, pool, helpers)` -> { domain, head, bg, rules, fixed }.
 */
export async function runGherkinGenerator({
  title,
  repo,
  defaultOut,
  steps,
  kinds,
  pools,
  buildFeature,
}) {
  const args = parseArgs();
  const OUT = args.out ?? defaultOut;
  const COUNT = Number(args.count ?? 10000);
  const CONTEXT = Number(args.context ?? 512);
  const MIN_TOKENS = Number(args["min-tokens"] ?? 128);
  const SEED = Number(args.seed ?? 4815162342 % 2 ** 32);
  const THEMES = args.themes ?? "train";
  if (!pools[THEMES]) throw new Error(`--themes must be ${Object.keys(pools).join(" or ")}`);
  seed(SEED);
  const count = await loadTokenCounter(args.tokenizer, args.hyperfield);
  const budget = CONTEXT - 2;
  const usage = Object.fromEntries(Object.keys(steps).map((k) => [k, 0]));

  const line = (key, slots = {}, record = true) => {
    const tpl = steps[key];
    if (tpl === undefined) throw new Error(`no step template ${key}`);
    if (record) usage[key]++;
    return tpl.replace(/\{(\w+)\}/g, (_, s) => {
      if (slots[s] === undefined) throw new Error(`${key}: slot {${s}} unset`);
      return String(slots[s]);
    });
  };
  const stepLines = (indent, groups) =>
    groups.flatMap(([kw, list]) => list.map((st, i) => `${indent}${i ? "And" : kw} ${line(st[0], st[1])}`));

  const renderFeature = (ft, maxRules) => {
    const fixed = ft.fixed ?? 0;
    const keep = [...ft.rules.slice(0, fixed), ...shuffle(ft.rules.slice(fixed))].slice(0, maxRules);
    const head = ft.head.map((st, i) => (i === 0 ? line(st[0], st[1]) : `  ${line(st[0], st[1])}`));
    const bg = [`  ${line("h.background")}`, ...stepLines("    ", [["Given", ft.bg]])];
    const rules = keep.map((r) => {
      const groups = [];
      if (r.given?.length) groups.push(["Given", r.given]);
      if (r.when?.length) groups.push(["When", r.when]);
      if (r.then?.length) groups.push(["Then", r.then]);
      return [`  ${line(r.title[0], r.title[1])}`, ...stepLines("    ", groups)];
    });
    return [head, bg, ...rules].map((p) => p.join("\n")).join("\n\n");
  };

  const stats = {
    templates: Object.keys(steps).length,
    context: CONTEXT,
    min_tokens: MIN_TOKENS,
    themes: THEMES,
    seed: SEED,
    requested: COUNT,
    attempts: 0,
    duplicate: 0,
    trimmed: 0,
    too_long: 0,
    too_short: 0,
    kept: 0,
    by_kind: {},
  };
  const seen = new Set();
  const units = [];
  while (units.length < COUNT && stats.attempts < COUNT * 25) {
    stats.attempts++;
    const kind = kinds[units.length % kinds.length];
    const ft = buildFeature(kind, pools[THEMES]);
    if (!ft) continue;
    let maxRules = ft.rules.length;
    if (chance(0.25)) maxRules = Math.max((ft.fixed ?? 0) + 1, maxRules - int(0, 1));
    const snapshot = { ...usage };
    let text = renderFeature(ft, maxRules);
    let tokens = count(text);
    while (tokens > budget && maxRules > (ft.fixed ?? 0) + 1) {
      Object.assign(usage, snapshot);
      maxRules--;
      stats.trimmed++;
      text = renderFeature(ft, maxRules);
      tokens = count(text);
    }
    if (tokens > budget) { Object.assign(usage, snapshot); stats.too_long++; continue; }
    if (tokens < MIN_TOKENS) { Object.assign(usage, snapshot); stats.too_short++; continue; }
    const key = text.toLowerCase();
    if (seen.has(key)) { Object.assign(usage, snapshot); stats.duplicate++; continue; }
    seen.add(key);
    stats.by_kind[kind] = (stats.by_kind[kind] ?? 0) + 1;
    units.push({ repo, file: `${kind}/${units.length}`, kind, domain: ft.domain, tokens, text });
  }
  // --import <units.jsonl>[,<units.jsonl>]: units written elsewhere in this generator's grammar
  // (asset_3d_import.mjs) join the dataset, so grammar.json's coverage check covers them too.
  if (args.import) {
    stats.imported = { kept: 0, too_long: 0, duplicate: 0 };
    for (const file of args.import.split(",")) {
      for (const raw of fs.readFileSync(file, "utf8").split("\n").filter(Boolean)) {
        const u = JSON.parse(raw);
        if (u.tokens > budget) { stats.imported.too_long++; continue; }
        const key = u.text.toLowerCase();
        if (seen.has(key)) { stats.imported.duplicate++; continue; }
        seen.add(key);
        stats.imported.kept++;
        stats.by_kind[u.kind] = (stats.by_kind[u.kind] ?? 0) + 1;
        units.push(u);
      }
    }
  }
  stats.kept = units.length;
  const toks = units.map((u) => u.tokens).sort((a, b) => a - b);
  stats.tokens = toks.length
    ? { total: toks.reduce((a, b) => a + b, 0), p10: toks[Math.floor(toks.length * 0.1)], p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) }
    : { total: 0, p10: 0, p50: 0, p90: 0, max: 0 };
  stats.unused_templates = Object.entries(usage).filter(([, n]) => n === 0).map(([k]) => k);
  stats.template_usage = usage;
  fs.mkdirSync(OUT, { recursive: true });
  fs.writeFileSync(path.join(OUT, "units.jsonl"), units.map((u) => JSON.stringify(u)).join("\n") + "\n");
  fs.writeFileSync(path.join(OUT, "stats.json"), JSON.stringify(stats, null, 2) + "\n");
  writeGrammar(OUT, { generator: path.relative(process.cwd(), process.argv[1]).replaceAll("\\", "/"), steps, usage, units });
  const previewKinds = [...kinds, ...Object.keys(stats.by_kind).filter((k) => !kinds.includes(k))];
  const preview = previewKinds.flatMap((k) => units.filter((u) => u.kind === k).slice(0, 2))
    .map((u) => `## ${u.file} (${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n");
  fs.writeFileSync(path.join(OUT, "preview.md"), `# ${title}\n\n${preview}`);
  const { template_usage, ...brief } = stats;
  console.log(JSON.stringify(brief, null, 2));
}
