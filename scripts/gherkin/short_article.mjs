// Procedural Short Article Gherkin IR (<= 500 tokens): structured article blueprints
// grounded in data/keywords.txt and data/notion/*.md titles/topics.
//
//   node scripts/gherkin/short_article.mjs --out training-cache/gherkin-article --count 10000
//   node scripts/gherkin/short_article.mjs --out training-cache/gherkin-article-test --count 400 --themes test --seed 7
import fs from "node:fs";
import path from "node:path";
import { int, pick, chance, cap, sc, maybe, runGherkinGenerator } from "./lib.mjs";

const STEPS = {
  "h.feature": "Feature: {title}",
  "h.pitch": "{pitch}",
  "h.background": "Background:",
  "t.hook": "Scenario: Opening hook",
  "t.point": "Scenario: Key point {idx} - {heading}",
  "t.example": "Scenario: Concrete example",
  "t.counter": "Scenario: Common pitfall",
  "t.closing": "Scenario: Closing takeaway",
  "g.audience": "the reader is {audience}",
  "g.tone": "the tone is {tone}",
  "g.thesis": "the core thesis is {thesis}",
  "g.budget": "the target length is {words} words",
  "g.format": "the article format is {format}",
  "w.open": "the article begins",
  "w.section": "the reader reaches section {idx}",
  "w.illustrate": "the reader asks for proof",
  "w.warn": "the reader tries to apply the idea",
  "w.end": "the article concludes",
  "t_.lead": "open with {hook_style} about {topic}",
  "t_.state": "state the thesis in one clear sentence",
  "t_.explain": "explain {subtopic} using {device}",
  "t_.support": "back up the claim with {evidence}",
  "t_.case": "walk through a short scenario showing {topic} in practice",
  "t_.pitfall": "warn against {mistake} and show the fix",
  "t_.summary": "restate the main insight in plain words",
  "t_.cta": "end with {closing_action}",
};

function loadTopics() {
  const raw = new Set();
  if (fs.existsSync("data/keywords.txt")) {
    for (const line of fs.readFileSync("data/keywords.txt", "utf8").split(/\r?\n/)) {
      const t = line.trim();
      if (t.length >= 4 && t.length <= 42 && !/[^\x20-\x7E]/.test(t)) raw.add(t.toLowerCase());
    }
  }
  if (fs.existsSync("data/notion")) {
    for (const f of fs.readdirSync("data/notion")) {
      if (!f.endsWith(".md")) continue;
      const clean = f.replace(/\s+[0-9a-f]{32}\.md$/i, "").replace(/\.md$/i, "").trim();
      if (clean.length >= 6 && clean.length <= 55 && !/[^\x20-\x7E]/.test(clean)) raw.add(clean.toLowerCase());
    }
  }
  const all = [...raw];
  const train = [];
  const test = [];
  all.forEach((t, i) => ((i % 20 === 0 ? test : train).push(t)));
  return { train, test };
}

const { train, test } = loadTopics();
const KINDS = ["explainer", "howto", "opinion", "breakdown"];

const HOOKS = ["a relatable question", "a surprising contrast", "a brief scene", "a direct claim"];
const DEVICES = ["a simple analogy", "a step-by-step breakdown", "a before-and-after comparison", "a short checklist"];
const EVIDENCE = ["a concrete number", "an everyday observation", "a real-world workflow", "a mini case study"];
const MISTAKES = ["skipping the basics", "overcomplicating the first step", "ignoring feedback early", "chasing vanity metrics"];
const CLOSINGS = ["one small next step", "a reflection question", "a quick summary checklist"];

await runGherkinGenerator({
  title: "Procedural Short Article Gherkin IR",
  repo: "procedural-article",
  defaultOut: "training-cache/gherkin-article",
  steps: STEPS,
  kinds: KINDS,
  pools: { train, test },
  buildFeature(kind, pool) {
    const topic = pick(pool);
    const titlePrefix =
      kind === "howto" ? `How to approach ${topic}` :
      kind === "explainer" ? `Understanding ${topic}` :
      kind === "opinion" ? `Why ${topic} matters now` :
      `A practical look at ${topic}`;

    const s = {
      title: cap(titlePrefix),
      topic,
      pitch: `A short ${kind} article on ${topic}`,
      audience: pick(["a curious beginner", "a solo builder", "a busy practitioner", "a general reader"]),
      tone: pick(["clear and practical", "conversational", "concise and analytical", "encouraging"]),
      thesis: `${topic} works best when kept simple and repeatable`,
      words: pick([250, 320, 400, 450]),
      format: pick(["short essay", "3-part guide", "micro-case study", "quick briefing"]),
      hook_style: pick(HOOKS),
      device: pick(DEVICES),
      evidence: pick(EVIDENCE),
      mistake: pick(MISTAKES),
      closing_action: pick(CLOSINGS),
    };

    const bg = [
      ["g.audience", s],
      ["g.tone", s],
      ["g.thesis", s],
      ["g.budget", s],
      ...maybe(0.6, ["g.format", s]),
    ];

    const subtopics = [
      `the core idea behind ${topic}`,
      `how ${topic} fits into daily work`,
      `what changes when ${topic} scales`,
    ];

    const rules = [
      sc(["t.hook", s], [], [["w.open", s]], [["t_.lead", s], ["t_.state", s]]),
      sc(["t.point", { idx: 1, heading: "core concept" }], [], [["w.section", { idx: 1 }]], [["t_.explain", { ...s, subtopic: subtopics[0] }], ["t_.support", s]]),
      sc(["t.point", { idx: 2, heading: "practical use" }], [], [["w.section", { idx: 2 }]], [["t_.explain", { ...s, subtopic: subtopics[1] }]]),
      sc(["t.example", s], [], [["w.illustrate", s]], [["t_.case", s]]),
      sc(["t.counter", s], [], [["w.warn", s]], [["t_.pitfall", s]]),
      sc(["t.closing", s], [], [["w.end", s]], [["t_.summary", s], ["t_.cta", s]]),
    ];

    return {
      domain: `${kind}:${topic}`,
      head: [["h.feature", s], ...(chance(0.9) ? [["h.pitch", s]] : [])],
      bg,
      rules,
      fixed: 2,
    };
  },
});
