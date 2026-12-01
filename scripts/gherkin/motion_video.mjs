// Procedural Motion Video Gherkin IR: simple transitions, layouts, and scene beats
// (maps cleanly to HyperFrames / CSS / GSAP timelines).
//
//   node scripts/gherkin/motion_video.mjs --out training-cache/gherkin-motion --count 10000
//   node scripts/gherkin/motion_video.mjs --out training-cache/gherkin-motion-test --count 400 --themes test --seed 7
import { int, pick, chance, cap, sc, maybe, runGherkinGenerator } from "./lib.mjs";

const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "{pitch}",
  "h.background": "Background:",
  "t.intro": "Scenario: Opening title card",
  "t.layout": "Scenario: Arrange scene {idx} layout",
  "t.transition": "Scenario: Transition from scene {a} to scene {b}",
  "t.text": "Scenario: Animate text overlay",
  "t.lower_third": "Scenario: Show lower third badge",
  "t.camera": "Scenario: Camera motion",
  "t.outro": "Scenario: Closing card",
  "g.canvas": "the canvas is {aspect} at {fps} fps",
  "g.duration": "the total duration is {dur} seconds",
  "g.palette": "the background is {bg_color} with {accent} accents",
  "g.font": "typography uses {font}",
  "g.layer": "the scene contains {layer_a} and {layer_b}",
  "w.at": "the playhead reaches {time} seconds",
  "w.scene_end": "scene {a} finishes at {time} seconds",
  "w.beat": "an audio beat hits at {time} seconds",
  "t_.enter": "{layer} enters with {transition} over {ms} ms using {ease}",
  "t_.layout": "place {layer_a} on the {pos_a} and {layer_b} on the {pos_b}",
  "t_.cross": "cross-transition with {transition} over {ms} ms",
  "t_.highlight": "sweep a {accent} highlight behind the headline",
  "t_.zoom": "{zoom_dir} from {z0}x to {z1}x over {ms} ms",
  "t_.exit": "fade out all layers to {bg_color} over {ms} ms",
};

const POOLS = {
  train: {
    subjects: ["product launch", "weekly recap", "feature teaser", "app walkthrough", "podcast clip", "metric highlight", "tutorial intro", "event promo"],
    layers: ["headline text", "product card", "avatar bubble", "chart panel", "logo badge", "caption strip", "screenshot frame"],
    fonts: ["inter sans", "space grotesk", "dm sans", "jetbrains mono"],
  },
  test: {
    subjects: ["annual report", "workshop invite", "changelog reel", "founder note"],
    layers: ["quote card", "timeline bar", "device mockup", "speaker tag"],
    fonts: ["plus jakarta sans", "ibm plex mono"],
  },
};

const KINDS = ["promo", "explainer", "social_reel", "title_sequence"];
const ASPECTS = ["16:9", "9:16", "1:1"];
const TRANSITIONS = ["fade in", "slide from left", "slide from bottom", "wipe right", "scale up", "blur reveal"];
const EASES = ["ease-out", "cubic-bezier", "spring", "linear"];
const COLORS = ["deep navy", "charcoal", "warm cream", "slate", "midnight"];
const ACCENTS = ["coral", "cyan", "amber", "emerald", "violet"];

await runGherkinGenerator({
  title: "Procedural Motion Video Gherkin IR",
  repo: "procedural-motion",
  defaultOut: "training-cache/gherkin-motion",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature(kind, pool) {
    const subj = pick(pool.subjects);
    const dur = pick([8, 12, 15, 20, 30]);
    const layer_a = pick(pool.layers);
    let layer_b = pick(pool.layers);
    if (layer_b === layer_a) layer_b = "subtitle text";

    const s = {
      name: `${cap(subj)} Motion`,
      pitch: `A ${dur}s ${kind.replace("_", " ")} composition for ${subj}`,
      aspect: kind === "social_reel" ? "9:16" : pick(ASPECTS),
      fps: pick([30, 60]),
      dur,
      bg_color: pick(COLORS),
      accent: pick(ACCENTS),
      font: pick(pool.fonts),
      layer_a,
      layer_b,
      layer: layer_a,
      transition: pick(TRANSITIONS),
      ease: pick(EASES),
      ms: pick([300, 450, 600, 800]),
      pos_a: pick(["left half", "top center", "center"]),
      pos_b: pick(["right half", "bottom third", "bottom corner"]),
      zoom_dir: pick(["zoom in", "zoom out"]),
      z0: "1.0",
      z1: pick(["1.08", "1.15"]),
    };

    const bg = [
      ["g.canvas", s],
      ["g.duration", s],
      ["g.palette", s],
      ["g.font", s],
      ["g.layer", s],
    ];

    const t1 = 0;
    const t2 = Math.max(2, Math.floor(dur * 0.25));
    const t3 = Math.max(4, Math.floor(dur * 0.55));
    const t4 = Math.max(6, dur - 2);

    const rules = [
      sc(["t.intro", s], [], [["w.at", { time: t1 }]], [["t_.enter", { ...s, layer: layer_a }]]),
      sc(["t.layout", { idx: 1 }], [], [["w.at", { time: t1 }]], [["t_.layout", s]]),
      sc(["t.text", s], [], [["w.beat", { time: t2 }]], [["t_.highlight", s]]),
      sc(["t.transition", { a: 1, b: 2 }], [], [["w.scene_end", { a: 1, time: t3 }]], [["t_.cross", { ...s, transition: pick(TRANSITIONS) }]]),
      sc(["t.lower_third", s], [], [["w.at", { time: t2 }]], [["t_.enter", { ...s, layer: layer_b, transition: "slide from bottom" }]]),
      sc(["t.camera", s], [], [["w.at", { time: t2 }]], [["t_.zoom", s]]),
      sc(["t.outro", s], [], [["w.at", { time: t4 }]], [["t_.exit", s]]),
    ];

    return {
      domain: `${kind}:${subj}`,
      head: [["h.feature", s], ...(chance(0.9) ? [["h.pitch", s]] : [])],
      bg,
      rules,
      fixed: 2,
    };
  },
});
