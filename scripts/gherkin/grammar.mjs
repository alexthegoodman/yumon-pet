// grammar.json: the step templates a Gherkin dataset was actually written with, saved next to its
// units.jsonl so the grammar travels with the data -> checkpoint -> export (export_dec_safetensors
// copies it) -> Hyperfield model dir -> yumon-search models/. Consumers (Studio's repair layer and
// constrained decoding) read it from the model folder, never from these generator sources.
//
// Only templates the dataset used are kept (a crud-api dataset uses 56 of generate.mjs's 571).
// Every line of every unit must match one of them, or nothing is written: that is the check that
// the templates here are the ones the text was made from.
//
// Generators call writeGrammar() after writing units.jsonl. Backfill for an existing dataset
// (only valid if the generator has not changed since; the coverage check refuses otherwise):
//   node scripts/gherkin/grammar.mjs training-cache/gherkin-idea scripts/gherkin/idea.mjs
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { pathToFileURL } from "node:url";

export const GRAMMAR_FORMAT = 1;
const KEYWORD = /^(Given|When|Then|And|But) /;

function compile(templates) {
  return Object.entries(templates).map(([key, template]) => {
    const src = template
      .split(/(\{\w+\})/)
      .map((part) => (/^\{\w+\}$/.test(part) ? ".+?" : part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")))
      .join("");
    // Literal text first, so a bare "{pitch}" only takes what nothing else does.
    return { key, re: new RegExp(`^${src}$`), weight: template.replace(/\{\w+\}/g, "").length };
  }).sort((a, b) => b.weight - a.weight);
}

// Key prefixes by line kind: h.* headers (Feature, story/pitch, Background:), t.* scenario titles,
// g.* Given, w.* When, t_.* Then steps ("And" continues the previous keyword).
const STEP_PREFIX = { Given: "g.", When: "w.", Then: "t_." };

/**
 * Lines of the units that no template matches (first `limit` of them) and the line count. A line
 * only counts as matched by a template of its own kind, and h.* only inside the feature header,
 * so a catch-all like "{pitch}" cannot cover the rest of the file.
 */
export function coverage(units, templates, limit = 10) {
  const compiled = compile(templates);
  const missed = [];
  let lines = 0;
  let unmatched = 0;
  for (const u of units) {
    let inHeader = true;
    let keyword = "";
    for (const raw of u.text.split("\n")) {
      const trimmed = raw.trim();
      if (!trimmed) continue;
      // Inside the header a pitch may start with "When ...": header templates come first there,
      // until a Background: or scenario title ends it.
      if (inHeader && (/^Background:$/.test(trimmed) || compiled.some((t) => t.key.startsWith("t.") && t.re.test(trimmed)))) inHeader = false;
      const header = inHeader && compiled.find((t) => t.key.startsWith("h.") && t.re.test(trimmed));
      if (header) {
        lines++;
        if (header.key === "h.background") inHeader = false;
        continue;
      }
      const kw = KEYWORD.exec(trimmed)?.[1];
      if (kw && kw !== "And" && kw !== "But") keyword = kw;
      const line = trimmed.replace(KEYWORD, "");
      lines++;
      const ok = (key) => {
        if (kw) return key.startsWith(STEP_PREFIX[keyword] ?? "\0");
        if (key.startsWith("t.")) return true;
        return key.startsWith("h.") && (inHeader || key === "h.background");
      };
      const hit = compiled.find((t) => ok(t.key) && t.re.test(line));
      if (!kw && hit && (hit.key === "h.background" || hit.key.startsWith("t."))) inHeader = false;
      if (hit) continue;
      unmatched++;
      if (missed.length < limit) missed.push({ file: u.file, line });
    }
  }
  return { lines, unmatched, missed };
}

/**
 * Writes <out>/grammar.json. `usage` is the template -> count table the generator kept; templates
 * with no uses are left out. Throws (and writes nothing) if any unit line falls outside the grammar.
 */
export function writeGrammar(out, { generator, steps, usage, units, singular }) {
  const keys = Object.keys(steps).filter((k) => !usage || usage[k] > 0);
  const templates = Object.fromEntries(keys.map((k) => [k, steps[k]]));
  // generate.mjs rewrites a template when {n} is 1 ("there is 1 task"): those forms are in the
  // text too, so each gets its own entry, <key>~1.
  for (const k of keys) {
    let one = steps[k];
    if (singular && one.includes("{n}")) for (const [many, single] of singular) one = one.replace(many, single);
    if (one !== steps[k]) templates[`${k}~1`] = one;
  }
  const cov = coverage(units, templates);
  if (cov.unmatched) {
    throw new Error(`${out}: ${cov.unmatched} of ${cov.lines} lines match no template in ${generator}, e.g.\n` +
      cov.missed.map((m) => `  ${m.file}: ${m.line}`).join("\n"));
  }
  const body = { templates, ...(singular ? { singular } : {}) };
  const sha256 = crypto.createHash("sha256").update(JSON.stringify(body)).digest("hex");
  const grammar = {
    format: GRAMMAR_FORMAT,
    generator,
    sha256,
    lines: cov.lines,
    ...body,
    usage: Object.fromEntries(keys.map((k) => [k, usage?.[k] ?? null])),
  };
  fs.writeFileSync(path.join(out, "grammar.json"), JSON.stringify(grammar, null, 2) + "\n");
  console.log(`grammar.json: ${Object.keys(templates).length} templates, ${cov.lines} lines covered, sha256 ${sha256.slice(0, 12)}`);
  return grammar;
}

export function readUnits(dir) {
  return fs.readFileSync(path.join(dir, "units.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
}

/** STEPS without running the generator: game_logic.mjs exports it, the others are scripts. */
async function stepsOf(file) {
  const src = fs.readFileSync(file, "utf8");
  if (/^export const STEPS/m.test(src)) return (await import(pathToFileURL(path.resolve(file)).href)).STEPS;
  const m = /const STEPS = (\{[\s\S]*?\n\});/.exec(src);
  if (!m) throw new Error(`${file}: no STEPS table`);
  const steps = Function(`return ${m[1]}`)();
  // generate.mjs merges creative.mjs and games.mjs into its own table.
  if (/for \(const mod of \[creative, games\]\)/.test(src)) {
    for (const extra of ["creative.mjs", "games.mjs"]) Object.assign(steps, (await import(pathToFileURL(path.resolve(path.dirname(file), extra)).href)).STEPS);
  }
  return steps;
}

async function singularOf(file) {
  const src = fs.readFileSync(file, "utf8");
  if (/^export const SINGULAR/m.test(src)) return (await import(pathToFileURL(path.resolve(file)).href)).SINGULAR;
  const m = /const SINGULAR = (\[[\s\S]*?\]);\n/.exec(fs.readFileSync(file, "utf8"));
  return m ? Function(`return ${m[1]}`)() : undefined;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const [dir, generator] = process.argv.slice(2);
  if (!dir || !generator) {
    console.error("usage: node scripts/gherkin/grammar.mjs <dataset dir> <generator .mjs>");
    process.exit(1);
  }
  const stats = JSON.parse(fs.readFileSync(path.join(dir, "stats.json"), "utf8"));
  writeGrammar(dir, {
    generator: path.relative(process.cwd(), generator).replaceAll("\\", "/"),
    steps: await stepsOf(generator),
    usage: stats.template_usage,
    units: readUnits(dir),
    singular: await singularOf(generator),
  });
}
