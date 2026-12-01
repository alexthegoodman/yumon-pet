// Procedural Non-Gherkin & Router datasets in Yumon's INPUT/TARGET plain-text format.
// Outputs units.jsonl ({repo, file, kind, domain, tokens, text}) for `cache_samples --kind pseudo-code`.
//
//   node scripts/non_gherkin/generate.mjs --task router --out training-cache/ng-router --count 10000
//   node scripts/non_gherkin/generate.mjs --task summarizer --out training-cache/ng-summarizer --count 10000
//   node scripts/non_gherkin/generate.mjs --task extractor --out training-cache/ng-extractor --count 10000
//   node scripts/non_gherkin/generate.mjs --task categorizer --out training-cache/ng-categorizer --count 10000
import fs from "node:fs";
import path from "node:path";
import { seed, int, pick, chance, shuffle, cap, parseArgs, loadTokenCounter } from "../gherkin/lib.mjs";

const args = parseArgs();
const TASK = args.task ?? "router";
const OUT = args.out ?? `training-cache/ng-${TASK}`;
const COUNT = Number(args.count ?? 10000);
const CONTEXT = Number(args.context ?? 512);
const SEED = Number(args.seed ?? 4815162342 % 2 ** 32);
const THEMES = args.themes ?? "train";

seed(SEED);
const count = await loadTokenCounter(args.tokenizer, args.hyperfield);
const budget = CONTEXT - 2;

const asciiClean = (s) => s.replace(/[^\x20-\x7E]/g, " ").replace(/\s+/g, " ").trim();

// ---------------------------------------------------------------------------
// 1. Intelligent Router
const ROUTES = [
  { specialist: "summarizer", format: "text", verbs: ["summarize", "tldr", "give me the gist of", "condense", "boil down"], objs: ["this article", "these notes", "this meeting log", "this story", "this paragraph"] },
  { specialist: "extractor", format: "text", verbs: ["extract", "pull out", "list the", "find the", "parse"], objs: ["names and dates", "key metrics", "contact info", "action items", "price and plan"] },
  { specialist: "categorizer", format: "text", verbs: ["categorize", "tag", "classify", "label", "sort"], objs: ["this support ticket", "this startup idea", "this blog post", "this product note", "this feedback"] },
  { specialist: "idea", format: "gherkin", verbs: ["brainstorm", "pitch", "spec out", "turn into a startup idea", "generate an app idea for"], objs: ["remote teams", "local bakeries", "indie musicians", "home gardeners", "freelance designers"] },
  { specialist: "ml_arch", format: "gherkin", verbs: ["design a neural network for", "build an ml architecture for", "spec a model for", "propose a transformer for", "architect a network for"], objs: ["image classification", "audio denoising", "text generation", "tabular forecasting", "graph node labeling"] },
  { specialist: "game_logic", format: "gherkin", verbs: ["make a 2d game about", "design game rules for", "create a retro game where", "spec a platformer about", "build a survival game with"], objs: ["collecting lanterns", "dodging meteors", "chasing ghosts", "breaking bricks", "escaping a dungeon"] },
  { specialist: "crud_api", format: "gherkin", verbs: ["design a rest api for", "create crud endpoints for", "spec http routes for", "build an api for", "write backend specs for"], objs: ["invoices", "bookings", "orders", "support tickets", "user profiles"] },
  { specialist: "ui_logic", format: "gherkin", verbs: ["design a ui form for", "spec a dashboard list for", "create toolbar interactions for", "build permissions ui for", "write frontend behavior for"], objs: ["project tasks", "customer contacts", "article drafts", "team settings", "product inventory"] },
  { specialist: "short_article", format: "gherkin", verbs: ["write a short article about", "outline a brief essay on", "draft a 400-word guide on", "create a quick explainer on", "write a post about"], objs: ["habit building", "clean apis", "sleep hygiene", "creative focus", "small teams"] },
  { specialist: "motion_video", format: "gherkin", verbs: ["create a motion video for", "design an animated intro for", "storyboard a promo reel for", "make a title sequence for", "plan transitions for"], objs: ["a product launch", "a weekly recap", "a podcast clip", "a feature teaser", "an event invite"] },
  { specialist: "asset_3d", format: "gherkin", verbs: ["model a 3d", "compose a basic 3d", "design a low-poly 3d", "spec 3d geometry for a", "build a 3d prop of a"], objs: ["wooden desk", "treasure chest", "retro radio", "cafe chair", "lantern post"] },
];

function genRouter() {
  const r = pick(ROUTES);
  const verb = pick(r.verbs);
  const obj = pick(r.objs);
  const prefix = pick(["", "please ", "can you ", "yumon, ", "help me "]);
  const suffix = pick(["", " quickly", " in detail", " for my project", ""]);
  const req = `${prefix}${verb} ${obj}${suffix}`.trim();
  return {
    kind: "router",
    domain: r.specialist,
    text: `INPUT: route:\n${req}\nTARGET: specialist: ${r.specialist} | format: ${r.format} | topic: ${obj}`,
  };
}

// ---------------------------------------------------------------------------
// 2. Summarizer (from wiki_extract.txt + notion/*.md)
function loadWikiChunks(limit = 6000) {
  const out = [];
  if (!fs.existsSync("data/wiki_extract.txt")) return out;
  const fd = fs.openSync("data/wiki_extract.txt", "r");
  const buf = Buffer.alloc(1024 * 1024 * 6); // read first 6MB for fast procedural sampling
  const bytes = fs.readSync(fd, buf, 0, buf.length, 0);
  fs.closeSync(fd);
  const lines = buf.toString("utf8", 0, bytes).split(/\r?\n/);
  for (let i = 0; i < lines.length && out.length < limit; i++) {
    const line = asciiClean(lines[i].replace(/thumb\|[^|]+\|/g, "").replace(/''+/g, ""));
    const sents = line.split(/(?<=[.!?])\s+/).filter((x) => x.length > 25 && x.length < 220);
    if (sents.length < 4) continue;
    const body = sents.slice(0, int(4, 7)).join(" ");
    if (body.length < 180 || body.length > 900) continue;
    if ((i % 20 === 0) !== (THEMES === "test")) continue;
    out.push({ lead: sents[0], bullets: sents.slice(0, 3), body });
  }
  return out;
}

const WIKI_CHUNKS = TASK === "summarizer" ? loadWikiChunks() : [];
function genSummarizer() {
  if (!WIKI_CHUNKS.length) {
    const topic = pick(["solar panels", "local bakeries", "bicycle lanes", "sleep cycles"]);
    const body = `${cap(topic)} help communities save resources over time. Studies show steady adoption across small cities. Maintenance costs drop when teams share standard tools.`;
    return { kind: "summarizer", domain: topic, text: `INPUT: summarize (1-sentence):\n${body}\nTARGET: ${cap(topic)} reduce resource waste and maintenance costs when standardized.` };
  }
  const item = pick(WIKI_CHUNKS);
  const style = chance(0.6) ? "1-sentence" : "3-bullets";
  const target = style === "1-sentence" ? item.lead : item.bullets.map((b) => `- ${b}`).join("\n");
  return {
    kind: "summarizer",
    domain: style,
    text: `INPUT: summarize (${style}):\n${item.body}\nTARGET:\n${target}`,
  };
}

// ---------------------------------------------------------------------------
// 3. Extractor (Inverse Rendering: structured -> prose -> exact fields)
const NAMES = ["maya chen", "liam ortega", "priya nair", "noah kim", "elena costa", "samir patel", "claire dubois", "omar hassan"];
const COMPANIES = ["northstar labs", "cedarworks", "brightline", "harbor cloud", "kestrel ai", "oakridge studio"];
const ROLES = ["product lead", "backend engineer", "founder", "operations manager", "design director"];
const CITIES = ["austin", "toronto", "berlin", "seattle", "chicago", "lisbon"];
const PLANS = ["starter", "pro", "team", "enterprise"];

function genExtractor() {
  const mode = pick(["contact", "invoice", "event", "product"]);
  if (mode === "contact") {
    const name = pick(NAMES), role = pick(ROLES), company = pick(COMPANIES), city = pick(CITIES);
    const email = `${name.replace(" ", ".")}@${company.replace(/\s+/g, "")}.com`;
    const prose = pick([
      `${cap(name)} works as ${role} at ${company} in ${cap(city)}. Reach them at ${email}.`,
      `Contact ${cap(name)} (${role}, ${company} - ${cap(city)}) via ${email}.`,
    ]);
    return {
      kind: "extractor",
      domain: mode,
      text: `INPUT: extract (name, role, company, city, email):\n${prose}\nTARGET:\nname: ${name}\nrole: ${role}\ncompany: ${company}\ncity: ${city}\nemail: ${email}`,
    };
  }
  if (mode === "invoice") {
    const id = `INV-${int(100, 999)}`, vendor = pick(COMPANIES), amount = `$${int(45, 950)}`, due = `2026-${int(10, 12)}-${int(10, 28)}`;
    const prose = `Invoice ${id} from ${vendor} for ${amount} is due on ${due}.`;
    return {
      kind: "extractor",
      domain: mode,
      text: `INPUT: extract (invoice_id, vendor, amount, due_date):\n${prose}\nTARGET:\ninvoice_id: ${id}\nvendor: ${vendor}\namount: ${amount}\ndue_date: ${due}`,
    };
  }
  if (mode === "event") {
    const title = pick(["design review", "sprint planning", "launch sync", "user interview"]);
    const host = pick(NAMES), city = pick(CITIES), time = `${int(9, 17)}:00`;
    const prose = `${cap(host)} is hosting ${title} in ${cap(city)} starting at ${time}.`;
    return {
      kind: "extractor",
      domain: mode,
      text: `INPUT: extract (event, host, city, time):\n${prose}\nTARGET:\nevent: ${title}\nhost: ${host}\ncity: ${city}\ntime: ${time}`,
    };
  }
  const plan = pick(PLANS), price = `$${pick([9, 19, 29, 49, 99])}/mo`, seats = int(1, 25);
  const prose = `The ${plan} tier costs ${price} and includes up to ${seats} seats.`;
  return {
    kind: "extractor",
    domain: mode,
    text: `INPUT: extract (plan, price, seats):\n${prose}\nTARGET:\nplan: ${plan}\nprice: ${price}\nseats: ${seats}`,
  };
}

// ---------------------------------------------------------------------------
// 4. Categorizer / Tagger
const CAT_RULES = [
  { cat: "fintech", kw: ["bank", "loan", "finance", "credit", "payment", "invoice", "invest", "money"], tags: ["finance", "payments", "billing"] },
  { cat: "healthcare", kw: ["doctor", "patient", "health", "clinic", "medical", "care", "wellness"], tags: ["health", "medical", "care"] },
  { cat: "edtech", kw: ["student", "course", "teacher", "learn", "school", "mentor", "university"], tags: ["education", "learning", "courses"] },
  { cat: "ecommerce", kw: ["shop", "buy", "sell", "store", "product", "order", "restaurant", "meal"], tags: ["commerce", "retail", "marketplace"] },
  { cat: "devtools", kw: ["api", "software", "developer", "code", "cloud", "data", "analytics", "platform"], tags: ["software", "tools", "engineering"] },
  { cat: "creative", kw: ["design", "music", "video", "art", "photo", "write", "book", "story"], tags: ["media", "creative", "content"] },
  { cat: "productivity", kw: ["team", "remote", "workflow", "manage", "task", "schedule", "meeting", "hr"], tags: ["productivity", "teams", "workflow"] },
];

function loadIdeasForTagging(limit = 10000) {
  if (!fs.existsSync("data/ideas.txt")) return [];
  const lines = fs.readFileSync("data/ideas.txt", "utf8").split(/\r?\n/);
  const out = [];
  for (let i = 0; i < lines.length && out.length < limit; i++) {
    const s = asciiClean(lines[i].replace(/^["'\s]+|["'\s]+$/g, "").replace(/^Idea:\s*/i, ""));
    if (s.length < 30 || s.length > 180) continue;
    if ((i % 20 === 0) !== (THEMES === "test")) continue;
    const lc = s.toLowerCase();
    const matched = CAT_RULES.find((r) => r.kw.some((k) => lc.includes(k)));
    if (!matched) continue;
    out.push({ text: s, cat: matched.cat, tags: matched.tags.slice(0, int(2, 3)) });
  }
  return out;
}

const TAG_ITEMS = TASK === "categorizer" ? loadIdeasForTagging() : [];
function genCategorizer() {
  const item = TAG_ITEMS.length ? pick(TAG_ITEMS) : { text: "A cloud api for managing team invoices and payments", cat: "fintech", tags: ["finance", "payments"] };
  const cats = CAT_RULES.map((r) => r.cat).join(", ");
  return {
    kind: "categorizer",
    domain: item.cat,
    text: `INPUT: categorize (${cats}):\n${item.text}\nTARGET: category: ${item.cat} | tags: ${item.tags.join(", ")}`,
  };
}

const GENERATORS = {
  router: genRouter,
  summarizer: genSummarizer,
  extractor: genExtractor,
  categorizer: genCategorizer,
};
if (!GENERATORS[TASK]) throw new Error(`unknown --task '${TASK}'; expected ${Object.keys(GENERATORS).join(", ")}`);

const seen = new Set();
const units = [];
const stats = { task: TASK, themes: THEMES, context: CONTEXT, requested: COUNT, attempts: 0, duplicate: 0, too_long: 0, kept: 0 };

while (units.length < COUNT && stats.attempts < COUNT * 25) {
  stats.attempts++;
  const sample = GENERATORS[TASK]();
  const tokens = count(sample.text);
  if (tokens > budget) { stats.too_long++; continue; }
  const key = sample.text.toLowerCase();
  if (seen.has(key)) { stats.duplicate++; continue; }
  seen.add(key);
  units.push({ repo: `procedural-${TASK}`, file: `${sample.kind}/${units.length}`, kind: sample.kind, domain: sample.domain, tokens, text: sample.text });
}

stats.kept = units.length;
const toks = units.map((u) => u.tokens).sort((a, b) => a - b);
stats.tokens = toks.length
  ? { total: toks.reduce((a, b) => a + b, 0), p10: toks[Math.floor(toks.length * 0.1)], p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) }
  : { total: 0, p10: 0, p50: 0, p90: 0, max: 0 };

fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, "units.jsonl"), units.map((u) => JSON.stringify(u)).join("\n") + "\n");
fs.writeFileSync(path.join(OUT, "stats.json"), JSON.stringify(stats, null, 2) + "\n");
const preview = units.slice(0, 6).map((u) => `## ${u.file} (${u.tokens} tokens)\n\n\`\`\`text\n${u.text}\n\`\`\`\n`).join("\n");
fs.writeFileSync(path.join(OUT, "preview.md"), `# Procedural ${TASK} samples\n\n${preview}`);
console.log(JSON.stringify(stats, null, 2));
