// Procedural Idea Generator Gherkin IR: turns raw product/startup ideas from data/ideas.txt
// into structured Gherkin IR (audience, problem, platform, monetization, core loop, MVP, moat, growth).
//
//   node scripts/gherkin/idea.mjs --out training-cache/gherkin-idea --count 10000
//   node scripts/gherkin/idea.mjs --out training-cache/gherkin-idea-test --count 400 --themes test --seed 7
import fs from "node:fs";
import { pick, chance, cap, sc, maybe, runGherkinGenerator } from "./lib.mjs";

const STEPS = {
  "h.feature": "Feature: {title}",
  "h.pitch": "{pitch}",
  "h.background": "Background:",
  "t.core_loop": "Scenario: Core user loop",
  "t.mvp": "Scenario: First release scope",
  "t.moat": "Scenario: Why users stay",
  "t.growth": "Scenario: How the product spreads",
  "t.monetize": "Scenario: Revenue model",
  "g.audience": "the target user is {audience}",
  "g.problem": "the user struggles with {problem}",
  "g.channel": "the product runs as {channel}",
  "g.pricing": "the business model is {pricing}",
  "g.stage": "the launch goal is {goal}",
  "g.need": "the user needs {need}",
  "w.open": "the user opens the {surface}",
  "w.trigger": "the user submits {input}",
  "w.share": "the user finishes {milestone}",
  "w.upgrade": "the user hits {limit}",
  "w.return": "the user comes back after {days} days",
  "t_.value": "the system delivers {outcome}",
  "t_.save": "the system saves {artifact} to the workspace",
  "t_.ship": "version one ships with {feature_a} and {feature_b}",
  "t_.defer": "advanced {deferred} waits for version two",
  "t_.lock_in": "accumulated {artifact} makes switching away costly",
  "t_.invite": "the user can share {artifact} with a link",
  "t_.convert": "the user can upgrade to {tier} for {benefit}",
  "t_.remind": "a digest highlights {metric}",
};

function loadIdeas(filePath = "data/ideas.txt") {
  const raw = fs.readFileSync(filePath, "utf8").split(/\r?\n/);
  const train = [];
  const test = [];
  for (let i = 0; i < raw.length && train.length < 40000; i++) {
    let s = raw[i].trim().replace(/^["'\u00a0\s]+|["'\s]+$/g, "").replace(/^Idea:\s*/i, "");
    if (s.length < 28 || s.length > 180) continue;
    if (!/^[A-Za-z0-9]/.test(s) || /[^\x20-\x7E]/.test(s)) continue;
    // Deterministic 95/5 split by index so train and test never overlap.
    if (i % 20 === 0) {
      if (test.length < 2500) test.push(s);
    } else {
      train.push(s);
    }
  }
  return { train, test };
}

function inferSlots(idea) {
  const lc = idea.toLowerCase();
  const audience =
    lc.includes("farmer") ? "a small farm operator" :
    lc.includes("doctor") || lc.includes("patient") || lc.includes("health") ? "a patient or clinic team" :
    lc.includes("teacher") || lc.includes("student") || lc.includes("course") ? "a student or educator" :
    lc.includes("designer") || lc.includes("artist") || lc.includes("music") ? "an independent creator" :
    lc.includes("restaurant") || lc.includes("hotel") ? "a hospitality manager" :
    lc.includes("small business") || lc.includes("company") || lc.includes("employer") ? "a small business team" :
    lc.includes("developer") || lc.includes("software") ? "a software builder" :
    "a busy everyday user";

  const channel =
    lc.includes("mobile") ? "a mobile app" :
    lc.includes("api") ? "a developer api" :
    lc.includes("hardware") || lc.includes("robot") ? "a connected device and companion app" :
    "a focused web app";

  const surface = channel === "a mobile app" ? "mobile screen" : channel === "a developer api" ? "api endpoint" : "main workspace";

  const problem =
    lc.includes("find") || lc.includes("discover") ? "finding trustworthy options quickly" :
    lc.includes("manage") || lc.includes("track") ? "tracking scattered work in spreadsheets" :
    lc.includes("connect") || lc.includes("pair") ? "coordinating with the right people" :
    lc.includes("sell") || lc.includes("buy") || lc.includes("rent") ? "high friction in buying and selling" :
    "slow manual workflows";

  const shortWords = idea.replace(/[^A-Za-z0-9\s-]/g, " ").trim().split(/\s+/).filter((w) => w.length > 2).slice(0, 5);
  const title = cap(shortWords.join(" ")) || "Smart Workflow Tool";

  return {
    title,
    pitch: idea,
    audience,
    problem,
    channel,
    surface,
    pricing: pick(["freemium with a pro tier", "monthly subscription", "usage-based credits", "small transaction fee"]),
    goal: pick(["100 active weekly users", "first 20 paying teams", "a working beta in 4 weeks"]),
    need: pick(["a fast first result", "clear status in one view", "zero setup friction"]),
    input: pick(["a short prompt", "a new record", "a quick search query", "an uploaded file"]),
    milestone: pick(["their first project", "a complete report", "a shared session"]),
    limit: pick(["the free project cap", "the monthly export limit", "team seat limits"]),
    days: pick([3, 7, 14]),
    outcome: pick(["a structured result in seconds", "a ranked list of matches", "an actionable summary"]),
    artifact: pick(["project history", "saved templates", "workspace data", "custom rules"]),
    feature_a: pick(["guided onboarding", "one-click capture", "instant search", "live preview"]),
    feature_b: pick(["clean export", "shareable links", "basic alerts", "activity log"]),
    deferred: pick(["team permissions", "custom integrations", "analytics dashboards", "mobile offline mode"]),
    tier: pick(["pro", "team", "plus"]),
    benefit: pick(["unlimited projects", "shared workspaces", "priority exports"]),
    metric: pick(["weekly progress", "time saved", "top items"]),
  };
}

const { train, test } = loadIdeas();
const KINDS = ["saas", "marketplace", "creator", "workflow"];

await runGherkinGenerator({
  title: "Procedural Idea Generator Gherkin IR",
  repo: "procedural-idea",
  defaultOut: "training-cache/gherkin-idea",
  steps: STEPS,
  kinds: KINDS,
  pools: { train, test },
  buildFeature(kind, pool) {
    const idea = pick(pool);
    const s = inferSlots(idea);
    const bg = [
      ["g.audience", s],
      ["g.problem", s],
      ["g.channel", s],
      ["g.pricing", s],
      ...maybe(0.6, ["g.stage", s]),
    ];
    const rules = [
      sc(["t.core_loop", s], [["g.need", s]], [["w.open", s], ["w.trigger", s]], [["t_.value", s], ["t_.save", s]]),
      sc(["t.mvp", s], [], [["w.open", s]], [["t_.ship", s], ["t_.defer", s]]),
      sc(["t.moat", s], [], [["w.return", s]], [["t_.lock_in", s], ...maybe(0.5, ["t_.remind", s])]),
      sc(["t.growth", s], [], [["w.share", s]], [["t_.invite", s]]),
      sc(["t.monetize", s], [], [["w.upgrade", s]], [["t_.convert", s]]),
    ];
    return {
      domain: `${kind}:${s.title.toLowerCase()}`,
      head: [["h.feature", s], ...(chance(0.95) ? [["h.pitch", s]] : [])],
      bg,
      rules,
      fixed: 2,
    };
  },
});
