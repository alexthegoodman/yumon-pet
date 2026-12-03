// Planner dataset for one Gherkin specialist (asset_3d for now; each specialist gets its own planner
// fine-tune): its features cut down to the feature header (Feature line and pitch) plus the
// scenario titles, one per line. The planner writes the titles from the header; the specialist
// then fills each scenario's steps.
//
//   node scripts/gherkin/plan.mjs [--domain asset_3d]
//   cargo run --release --bin cache_samples -- --files training-cache/gherkin-3d-plan/units.jsonl --kind pseudo-code --output training-cache/gherkin-3d-plan/samples.bin --max-seq-len 512 --force
//
// Sources are the specialist's own caches, so plans match what it was trained to fill. The -test
// caches (test themes) are held out to <out>-test, and EVAL_PROMPTS of them become the training
// eval prompts in configs/studio/plan-eval/<domain>.json (stage gherkin-plan-<domain>, read at
// run start and scored by train.rs plan_score).
//
// Outputs: units.jsonl ({repo, file, kind, domain, tokens, text}), stats.json, preview.md,
// grammar.json (the source's header + title templates).
import fs from "node:fs";
import path from "node:path";
import { parseArgs, loadTokenCounter, seed, shuffle } from "./lib.mjs";
import { writeGrammar } from "./grammar.mjs";

const SOURCES = {
  asset_3d: { out: "gherkin-3d-plan", train: ["gherkin-3d-v3"], test: ["gherkin-3d-v3-test", "gherkin-3d-v3-threejs-test"] },
};

const args = parseArgs();
const DOMAIN = args.domain ?? "asset_3d";
const src = SOURCES[DOMAIN];
if (!src) throw new Error(`--domain must be one of ${Object.keys(SOURCES).join(", ")}`);
const CACHE = args.cache ?? "training-cache";
const OUT = args.out ?? path.join(CACHE, src.out);
const TEST_OUT = args["test-out"] ?? `${OUT}-test`;
const EVAL_OUT = args.eval ?? `configs/studio/plan-eval/${DOMAIN}.json`;
const EVAL_PROMPTS = Number(args["eval-prompts"] ?? 12);
const CONTEXT = Number(args.context ?? 512);
seed(Number(args.seed ?? 7));
const count = await loadTokenCounter(args.tokenizer, args.hyperfield);

const readUnits = (dir) => fs.readFileSync(path.join(CACHE, dir, "units.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const norm = (s) => s.trim().replace(/\s+/g, " ").toLowerCase();
const TITLE = /^Scenario:\s*(.+)$/i;

/** { head: header lines as written, titles: scenario titles } of one feature. */
function split(text) {
  const head = [];
  const titles = [];
  let body = false;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (/^Background:$/i.test(line) || TITLE.test(line)) body = true;
    if (!body) {
      if (line) head.push(raw.replace(/\s+$/, ""));
      continue;
    }
    const m = TITLE.exec(line);
    if (m) titles.push(m[1].trim());
  }
  return { head, titles };
}

const render = ({ head, titles }) => `${head.join("\n")}\n\n${titles.map((t) => `  Scenario: ${t}`).join("\n")}`;
/** The eval prompt: the header and the blank line, so the model starts at the first title. */
const prompt = ({ head }) => `${head.join("\n")}\n\n`;
const headKey = (u) => norm(u.plan.head.join("\n"));

const stats = { domain: DOMAIN, context: CONTEXT, train: 0, test: 0, duplicate: 0, too_long: 0, no_titles: 0 };
const train = [];
const test = [];
const seen = new Set();
const take = (u, into, kind, source) => {
  const plan = split(u.text);
  if (!plan.titles.length) return void stats.no_titles++;
  const text = render(plan);
  const key = text.toLowerCase();
  if (seen.has(key)) return void stats.duplicate++;
  const tokens = count(text);
  if (tokens > CONTEXT - 2) return void stats.too_long++;
  seen.add(key);
  stats[kind]++;
  into.push({ repo: "gherkin-plan", file: `${DOMAIN}/${u.file}`, kind: u.kind, domain: DOMAIN, source, tokens, text, plan });
};
for (const dir of src.train) for (const u of readUnits(dir)) take(u, train, "train", dir);
for (const dir of src.test) for (const u of readUnits(dir)) take(u, test, "test", dir);

// Header + title templates of the source grammar.
const templates = {};
for (const dir of src.train) {
  const g = JSON.parse(fs.readFileSync(path.join(CACHE, dir, "grammar.json"), "utf8")).templates;
  for (const [key, text] of Object.entries(g)) if (/^[ht]\./.test(key)) templates[key] = text;
}

// Eval prompts: test units with at least 3 titles, alternating over the test sources, never two
// with the same header. allowed = every title any test unit with that header has.
const allowed = new Map();
for (const u of test) allowed.set(headKey(u), new Set([...(allowed.get(headKey(u)) ?? []), ...u.plan.titles.map(norm)]));
const pools = src.test.map((dir) => shuffle(test.filter((u) => u.source === dir && u.plan.titles.length >= 3)));
const picks = [];
for (let i = 0; picks.length < EVAL_PROMPTS && pools.some((p) => p.length); i++) {
  const u = pools[i % pools.length].shift();
  if (u && !picks.some((p) => headKey(p) === headKey(u))) picks.push(u);
}
const evals = picks.map((u) => ({ domain: DOMAIN, source: `${u.source}/${u.file}`, prompt: prompt(u.plan), expected: u.plan.titles, allowed: [...allowed.get(headKey(u))] }));

const write = (dir, units) => {
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "units.jsonl"), units.map(({ plan, source, ...u }) => JSON.stringify(u)).join("\n") + "\n");
};
write(OUT, shuffle(train));
write(TEST_OUT, test);
const toks = train.map((u) => u.tokens).sort((a, b) => a - b);
stats.eval_prompts = evals.length;
stats.tokens = { total: toks.reduce((a, b) => a + b, 0), p10: toks[Math.floor(toks.length * 0.1)], p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) };
fs.writeFileSync(path.join(OUT, "stats.json"), JSON.stringify(stats, null, 2) + "\n");
fs.writeFileSync(path.join(TEST_OUT, "stats.json"), JSON.stringify(stats, null, 2) + "\n");
writeGrammar(OUT, { generator: "scripts/gherkin/plan.mjs", steps: templates, usage: null, units: train });
fs.writeFileSync(path.join(OUT, "preview.md"), `# ${DOMAIN} plans (header -> scenario titles)\n\n` +
  train.slice(0, 6).map((u) => `## ${u.file} (${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n"));
fs.mkdirSync(path.dirname(EVAL_OUT), { recursive: true });
fs.writeFileSync(EVAL_OUT, JSON.stringify(evals, null, 2) + "\n");
console.log(JSON.stringify(stats, null, 2));
