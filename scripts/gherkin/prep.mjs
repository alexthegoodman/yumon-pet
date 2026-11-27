// Turn data/GivenWhenThen.json into whole-text Gherkin samples for cache_samples
// (`--kind pseudo-code`): feature files only, no step definitions or system code.
//
//   node scripts/gherkin/prep.mjs --in data/GivenWhenThen.json --out training-cache/gherkin
//
// A feature that fits the context is one sample. A longer one is split at scenario
// boundaries: each part repeats the header (Feature, description, Background) and packs
// as many whole scenarios as fit; a scenario too long for the header falls back to the
// bare `Feature:` line, and one too long even alone is dropped. Parts are deduplicated.
// Outputs: units.jsonl ({repo, file, part, tokens, text}), preview.md, stats.json.
import fs from "node:fs";
import path from "node:path";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1]]);
  return acc;
}, []));
const IN = args.in ?? "data/GivenWhenThen.json";
const OUT = args.out ?? "training-cache/gherkin";
const CONTEXT = Number(args.context ?? 256);
const MIN_TOKENS = Number(args["min-tokens"] ?? 24);
const TOKENIZER = args.tokenizer ?? "yumon_bpe/tokenizer.json";
const HYPERFIELD = args.hyperfield ?? "../hyperfield/dist/index.js";

const hf = await import(path.resolve(HYPERFIELD).replace(/\\/g, "/").replace(/^([A-Za-z]):/, "file:///$1:"));
const tok = hf.text.Tokenizer.fromJSON(fs.readFileSync(TOKENIZER, "utf8"));
const budget = CONTEXT - 2; // BOS + EOS
const count = (text) => tok.encode(text, { addSpecialTokens: false }).length;

const SCENARIO = /^\s*(Scenario Outline|Scenario Template|Scenario|Example|Rule):/;
const LEAD = /^\s*(@|#)/; // tags and comments belong to the scenario below them

function normalize(text) {
  return text.replace(/\r\n?/g, "\n").replace(/\t/g, "  ").replace(/^﻿/, "")
    .split("\n").map((l) => l.trimEnd()).join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

/** Header lines and scenario blocks (each with its leading tags/comments). */
function split(text) {
  const lines = text.split("\n");
  const starts = [];
  for (let i = 0; i < lines.length; i++) {
    if (!SCENARIO.test(lines[i])) continue;
    let s = i;
    while (s > 0 && LEAD.test(lines[s - 1]) && !/^\s*#\s*language:/.test(lines[s - 1])) s--;
    starts.push(s);
  }
  if (!starts.length) return { header: text, blocks: [] };
  const header = lines.slice(0, starts[0]).join("\n").trim();
  const blocks = starts.map((s, k) => lines.slice(s, starts[k + 1] ?? lines.length).join("\n").trim());
  return { header, blocks };
}

const stats = { records: 0, duplicate_features: 0, non_english: 0, whole: 0, split: 0, parts: 0,
  scenarios_dropped: 0, header_fallback: 0, too_short: 0, duplicate_parts: 0, kept: 0, by_source: {} };
const data = JSON.parse(fs.readFileSync(IN, "utf8"));
const seenFeature = new Set();
const seenPart = new Set();
const units = [];
const keep = (rec, part, text, tokens) => {
  if (tokens < MIN_TOKENS) { stats.too_short++; return; }
  const key = text.replace(/\s+/g, " ").toLowerCase();
  if (seenPart.has(key)) { stats.duplicate_parts++; return; }
  seenPart.add(key);
  units.push({ repo: rec.repository, file: rec.feature_file, part, tokens, text });
  stats.by_source[rec.language] = (stats.by_source[rec.language] ?? 0) + 1;
};

for (const rec of data) {
  stats.records++;
  const text = normalize(rec.feature_content ?? "");
  const fkey = text.replace(/\s+/g, " ").toLowerCase();
  if (!text || seenFeature.has(fkey)) { stats.duplicate_features++; continue; }
  seenFeature.add(fkey);
  const lang = text.match(/^\s*#\s*language:\s*(\S+)/m)?.[1];
  if ((lang && lang !== "en") || !/^\s*Feature:/m.test(text)) { stats.non_english++; continue; }
  const tokens = count(text);
  if (tokens <= budget) { stats.whole++; keep(rec, 0, text, tokens); continue; }

  stats.split++;
  const { header, blocks } = split(text);
  const bare = header.split("\n").find((l) => /^\s*Feature:/.test(l)) ?? "";
  let part = 0;
  let cur = [];
  const flush = (head) => {
    if (!cur.length) return;
    const t = [head, ...cur].filter(Boolean).join("\n\n");
    keep(rec, part++, t, count(t));
    stats.parts++;
    cur = [];
  };
  for (const b of blocks) {
    if (count([header, ...cur, b].filter(Boolean).join("\n\n")) <= budget) { cur.push(b); continue; }
    flush(header);
    if (count([header, b].filter(Boolean).join("\n\n")) <= budget) { cur.push(b); continue; }
    if (count([bare, b].filter(Boolean).join("\n\n")) <= budget) { stats.header_fallback++; cur.push(b); flush(bare); continue; }
    stats.scenarios_dropped++;
  }
  flush(header);
}

stats.kept = units.length;
const toks = units.map((u) => u.tokens).sort((a, b) => a - b);
stats.tokens = { total: toks.reduce((a, b) => a + b, 0), p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) };
stats.files = new Set(units.map((u) => `${u.repo}/${u.file}`)).size;

fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, "units.jsonl"), units.map((u) => JSON.stringify(u)).join("\n") + "\n");
fs.writeFileSync(path.join(OUT, "stats.json"), JSON.stringify(stats, null, 2) + "\n");
const preview = units.filter((_, i) => i % Math.max(1, Math.floor(units.length / 20)) === 0).slice(0, 20)
  .map((u) => `## ${u.repo}/${u.file} (part ${u.part}, ${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n");
fs.writeFileSync(path.join(OUT, "preview.md"), `# Gherkin samples\n\n${preview}`);
console.log(JSON.stringify(stats, null, 2));
