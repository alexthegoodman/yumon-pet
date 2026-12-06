// Procedural Storyboard Gherkin IR v4 (missions, cutscenes, boss reveals, dialogue beats).
//
// Run from yumon-pet/:
//   node scripts/gherkin/storyboard.mjs --count 4000 --context 512 --out training-cache/gherkin-storyboard
//   node scripts/gherkin/storyboard.mjs --themes test --count 400 --context 512 --seed 99991 --out training-cache/gherkin-storyboard-test

import { runGherkinGenerator, int, pick, chance, shuffle } from "./lib.mjs";

export const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A 3D game storyboard for {thing}",
  "h.background": "Background:",
  "g.tone": "the sequence tone is {tone}",
  "g.setting": "action takes place in {setting}",
  "g.cast": "key actors are {protagonist} and {counterpart}",
  "g.pacing": "pacing is {pacing} with {camera_style} camera work",
  "t.beat": "Scenario: Beat {idx} - {beat_title}",
  "g.prev": "the previous beat ends on {prev_state}",
  "w.cue": "{cue}",
  "t_.cam": "frame a {shot_type} shot {cam_move}",
  "t_.focus": "focus on {subject} {action}",
  "t_.fx": "trigger {vfx} with {audio_cue}",
  "t_.caption": "display {prompt_type} for {objective}",
  "t_.trans": "transition to next beat via {transition}",
};

const KINDS = [
  "mission_brief",
  "cutscene_intro",
  "boss_reveal",
  "extraction_sequence",
  "dialogue_encounter",
  "tutorial_arc",
];

const TONES = ["tense", "heroic", "mysterious", "urgent", "melancholic", "triumphant", "ominous"];
const PACINGS = ["measured", "steady", "brisk", "relentless", "slow burn"];
const CAMERA_STYLES = ["cinematic", "handheld", "locked tripod", "sweeping drone", "tight tactical"];

const SHOT_TYPES = ["wide establishing", "medium two-shot", "close-up", "over-the-shoulder", "low-angle", "high-angle", "tracking"];
const CAM_MOVES = ["with a slow pan", "dollying in", "orbiting smoothly", "holding steady", "craning upward", "pushing forward", "pulling back"];
const VFX_LIST = ["dust plumes", "spark shower", "light flare", "fog surge", "ember drift", "shockwave ring", "screen vignette"];
const AUDIO_CUES = ["low brass swell", "distant siren", "metallic clang", "wind howl", "heartbeat pulse", "radio static", "chime sting"];
const PROMPT_TYPES = ["subtitle line", "mission objective banner", "choice prompt", "boss title card", "radio callout", "waypoint marker"];
const TRANSITIONS = ["hard cut", "crossfade", "match cut", "whip pan", "fade to black", "iris wipe"];

const PREV_STATES = [
  "an eerie silence",
  "a wide overlook",
  "a sudden blackout",
  "a tense standoff",
  "a shattered doorway",
  "a fading transmission",
];

const CUES = [
  "the player enters the threshold",
  "the countdown timer starts",
  "the boss lets out a warning roar",
  "the dialogue line finishes",
  "the blast door breaches",
  "the relic pedestal activates",
  "the patrol spotlight sweeps past",
  "the extraction flare ignites",
];

const BEAT_WORDS = ["one", "two", "three", "four", "five", "six"];

const POOLS = {
  train: {
    names: [
      "Breach the Foundry", "Signal in the Fog", "Ashen Throne", "Last Shuttle Out",
      "Harbor Ambush", "Gatekeeper Awakens", "Relic Recovery", "Convoy Escort",
      "Tower Ascent", "Broken Truce", "Nightfall Recon", "Reactor Lockdown",
    ],
    pitches: [
      "a high-stakes infiltration mission",
      "an opening cutscene introducing the main threat",
      "a multi-phase boss encounter intro",
      "a timed extraction sequence under fire",
      "a branching field dialogue with a faction leader",
      "a guided first-contact tutorial arc",
    ],
    settings: [
      "the sunken foundry", "a rain-slicked harbor", "the outer barricade",
      "an overgrown shrine", "a subterranean vault", "the canyon bridge",
      "a derelict hangar", "the lantern market",
    ],
    protagonists: ["the vanguard scout", "the field engineer", "the lone courier", "the squad leader"],
    counterparts: ["the iron warden", "the rogue captain", "the archive keeper", "the skywing matriarch"],
    beatTitles: [
      "approach the perimeter", "survey the ruins", "intercept the signal", "spring the trap",
      "confront the sentinel", "secure the core", "hold the ridge", "make the escape",
      "exchange warnings", "open the vault", "trigger the alarm", "claim the artifact",
    ],
    actions: [
      "scanning the horizon", "bracing behind cover", "raising a weapon",
      "unlocking the console", "stepping into the light", "signaling the squad",
      "charging the barrier", "turning toward the camera",
    ],
    objectives: [
      "reach the upper deck", "disable the jamming beacon", "survive the ambush",
      "defeat the guardian", "reach the extraction pad", "choose an alliance",
    ],
  },
  test: {
    names: [
      "Obsidian Gate", "Tidewater Escape", "Frostspire Duel", "Echoes Below",
      "Cinder Convoy", "Starlight Pact",
    ],
    pitches: [
      "a covert night raid across a ruined bridge",
      "a dramatic sanctuary confrontation cutscene",
      "an urgent collapse escape sequence",
    ],
    settings: [
      "the obsidian gate", "a frozen watchtower", "the silver wharf",
      "an ancient bell court", "the basalt trench",
    ],
    protagonists: ["the night stalker", "the relic hunter", "the pathfinder"],
    counterparts: ["the cinder lord", "the harbor marshal", "the blind oracle"],
    beatTitles: [
      "cross the threshold", "spot the ambush", "breach the sanctum",
      "weather the storm", "dash for the pier", "seal the rift",
    ],
    actions: [
      "crouching in shadow", "drawing a blade", "decrypting the lock",
      "leaping the chasm", "holding the flare high",
    ],
    objectives: [
      "cross the broken span", "silence the alarm tower", "escape before collapse",
      "parley with the marshal",
    ],
  },
};

function buildStoryboardFeature(kind, pool) {
  const name = pick(pool.names);
  const pitch = pick(pool.pitches);
  const protagonist = pick(pool.protagonists);
  const counterpart = pick(pool.counterparts);

  const bg = [
    ["g.tone", { tone: pick(TONES) }],
    ["g.setting", { setting: pick(pool.settings) }],
    ["g.cast", { protagonist, counterpart }],
    ["g.pacing", { pacing: pick(PACINGS), camera_style: pick(CAMERA_STYLES) }],
  ];

  const beatCount = int(3, 5);
  const titles = shuffle(pool.beatTitles).slice(0, beatCount);
  const rules = [];

  for (let i = 0; i < beatCount; i++) {
    const subject = i % 2 === 0 ? protagonist : counterpart;
    const given = i > 0 && chance(0.5) ? [["g.prev", { prev_state: pick(PREV_STATES) }]] : [];
    const when = [["w.cue", { cue: pick(CUES) }]];
    const then = [
      ["t_.cam", { shot_type: pick(SHOT_TYPES), cam_move: pick(CAM_MOVES) }],
      ["t_.focus", { subject, action: pick(pool.actions) }],
    ];
    if (chance(0.75)) then.push(["t_.fx", { vfx: pick(VFX_LIST), audio_cue: pick(AUDIO_CUES) }]);
    if (chance(0.65)) then.push(["t_.caption", { prompt_type: pick(PROMPT_TYPES), objective: pick(pool.objectives) }]);
    if (i < beatCount - 1) then.push(["t_.trans", { transition: pick(TRANSITIONS) }]);

    rules.push({
      title: ["t.beat", { idx: BEAT_WORDS[i], beat_title: titles[i] }],
      given,
      when,
      then,
    });
  }

  return {
    domain: kind,
    head: [
      ["h.feature", { name }],
      ["h.pitch", { thing: pitch }],
    ],
    bg,
    fixed: rules.length,
    rules,
  };
}

await runGherkinGenerator({
  title: "Storyboard Gherkin IR v4",
  repo: "yumon-games",
  defaultOut: "training-cache/gherkin-storyboard",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature: buildStoryboardFeature,
});
