// Procedural Background Sounds Gherkin IR v4 (synth patches, drum beats, melodies, adaptive mix).
//
// Run from yumon-pet/:
//   node scripts/gherkin/bg_sound.mjs --count 4000 --context 512 --out training-cache/gherkin-bg-sound
//   node scripts/gherkin/bg_sound.mjs --themes test --count 400 --context 512 --seed 99991 --out training-cache/gherkin-bg-sound-test

import { runGherkinGenerator, int, pick, chance, shuffle } from "./lib.mjs";

export const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A procedural background soundtrack for {thing}",
  "h.background": "Background:",
  "g.tempo": "the track runs at {tempo} tempo in {meter}",
  "g.key": "the key is {root} {scale}",
  "g.mood": "the sonic mood is {mood}",
  "g.space": "master bus uses {reverb} reverb and {warmth} warmth",
  "t.synth": "Scenario: Configure the {layer_name} synth",
  "t.beat": "Scenario: Program the {kit_name} beat",
  "t.melody": "Scenario: Write the {voice_name} line",
  "t.adaptive": "Scenario: Adapt audio on {game_state}",
  "w.state": "{game_state}",
  "t_.osc": "use a {waveform} oscillator with {detune} detune",
  "t_.env": "shape amplitude with {attack} attack, {decay} decay, and {release} release",
  "t_.filt": "apply a {filter_type} filter with {cutoff} cutoff and {resonance} resonance",
  "t_.lfo": "modulate {mod_target} with a {lfo_rate} lfo",
  "t_.kit": "use a {drum_kit} kit",
  "t_.kick": "place kicks on {kick_pattern}",
  "t_.snare": "place snares on {snare_pattern}",
  "t_.hat": "drive hi-hats with {hat_pattern}",
  "t_.role": "assign it to {role}",
  "t_.reg": "play in the {register} register with {density} density",
  "t_.motif": "follow a {contour} contour over {bars} bars",
  "t_.fx": "route through {fx}",
  "t_.mix": "{mix_action} the {layer_name} layer over {fade}",
};

const KINDS = [
  "ambient_drone",
  "synth_pulse",
  "exploration_melody",
  "combat_beat",
  "boss_theme",
  "menu_chill",
  "stealth_tension",
];

const TEMPOS = ["slow", "downtempo", "medium", "driving", "uptempo", "frantic"];
const METERS = ["4/4", "3/4", "6/8", "5/4"];
const ROOTS = ["c", "d", "e", "f", "g", "a", "b"];
const SCALES = ["minor", "major", "dorian", "phrygian", "lydian", "pentatonic"];
const MOODS = ["brooding", "ethereal", "kinetic", "heroic", "melancholic", "eerie", "warm"];
const REVERBS = ["short room", "warm hall", "cavernous", "shimmering", "dry studio"];
const WARMTHS = ["clean digital", "subtle tape", "analog saturation", "lo-fi grit"];

const WAVEFORMS = ["sine", "triangle", "sawtooth", "square", "pulse", "fm bell"];
const DETUNES = ["none", "subtle", "lush", "wide"];
const ATTACKS = ["instant", "soft", "slow swell", "pad"];
const DECAYS = ["short", "medium", "long"];
const RELEASES = ["tight", "medium", "long tail"];
const FILTER_TYPES = ["lowpass", "bandpass", "highpass", "resonant"];
const CUTOFFS = ["dark", "warm", "bright", "open"];
const RESONANCES = ["flat", "gentle", "pronounced", "acid"];
const MOD_TARGETS = ["filter cutoff", "pitch vibrato", "stereo pan", "pulse width"];
const LFO_RATES = ["slow drift", "quarter note", "eighth note", "fast shimmer"];

const DRUM_KITS = ["analog 808", "crisp industrial", "dusty lofi", "cinematic taiko", "glitch perc"];
const KICK_PATTERNS = ["four on the floor", "syncopated half-time", "driving pulse", "sparse downbeat", "breakbeat"];
const SNARE_PATTERNS = ["backbeat", "rimshot offbeat", "snare roll", "gated clap", "sparse crack"];
const HAT_PATTERNS = ["steady eighth", "sixteenth shuffle", "open offbeat", "sparse tick", "none"];

const ROLES = ["lead melody", "arpeggio", "sub bass", "pad chord", "ostinato"];
const REGISTERS = ["sub", "low", "mid", "high"];
const DENSITIES = ["sparse", "steady", "busy", "cascading"];
const CONTOURS = ["ascending", "descending", "call and response", "pendulum", "pedal tone"];
const BARS = ["two", "four", "eight"];
const FX_LIST = ["ping-pong delay", "chorus shimmer", "tape saturation", "stereo widener", "bitcrush"];

const MIX_ACTIONS = ["fade in", "mute", "duck", "open filter on", "boost"];
const FADES = ["immediate snap", "short fade", "medium crossfade", "slow swell"];

const POOLS = {
  train: {
    names: [
      "Foundry Pulse", "Mistwood Ambience", "Starlight Main Menu", "Iron Sentinel Clash",
      "Harbor Night Patrol", "Sunspire Exploration", "Cavern Echoes", "Skyline Chase",
    ],
    pitches: [
      "an adaptive synth and percussion soundtrack",
      "a moody ambient drone with shimmering pads",
      "a driving combat beat with layered bass",
      "a calm exploration melody for open zones",
    ],
    synthLayers: ["warm pad", "sub bass", "glass lead", "brass swell", "drone bed"],
    kits: ["main percussion", "industrial loop", "war drums", "lofi groove"],
    voices: ["main motif", "arp shimmer", "bassline", "counter melody"],
    gameStates: [
      "combat begins",
      "health drops low",
      "the player enters stealth",
      "boss phase two starts",
      "the pause menu opens",
    ],
  },
  test: {
    names: [
      "Obsidian Drift", "Tidewater Skirmish", "Frostspire Theme", "Cinder Stealth",
    ],
    pitches: [
      "a tense stealth underscore with sparse percussion",
      "a fast-paced boss battle synth theme",
    ],
    synthLayers: ["amber pad", "grit bass", "bell pluck", "wind drone"],
    kits: ["tactical perc", "taiko kit", "glitch beat"],
    voices: ["bell motif", "octave arp", "walking bass", "high chime"],
    gameStates: [
      "the alarm triggers",
      "the player reaches cover",
      "extraction countdown starts",
    ],
  },
};

function buildSoundFeature(kind, pool) {
  const synthLayer = pick(pool.synthLayers);
  const rules = [
    {
      title: ["t.synth", { layer_name: synthLayer }],
      then: [
        ["t_.osc", { waveform: pick(WAVEFORMS), detune: pick(DETUNES) }],
        ["t_.env", { attack: pick(ATTACKS), decay: pick(DECAYS), release: pick(RELEASES) }],
        ["t_.filt", { filter_type: pick(FILTER_TYPES), cutoff: pick(CUTOFFS), resonance: pick(RESONANCES) }],
        ...(chance(0.7) ? [["t_.lfo", { mod_target: pick(MOD_TARGETS), lfo_rate: pick(LFO_RATES) }]] : []),
      ],
    },
  ];

  if (kind !== "ambient_drone" || chance(0.4)) {
    rules.push({
      title: ["t.beat", { kit_name: pick(pool.kits) }],
      then: [
        ["t_.kit", { drum_kit: pick(DRUM_KITS) }],
        ["t_.kick", { kick_pattern: pick(KICK_PATTERNS) }],
        ["t_.snare", { snare_pattern: pick(SNARE_PATTERNS) }],
        ["t_.hat", { hat_pattern: pick(HAT_PATTERNS) }],
      ],
    });
  }

  const voiceCount = int(1, 2);
  for (const voice of shuffle(pool.voices).slice(0, voiceCount)) {
    rules.push({
      title: ["t.melody", { voice_name: voice }],
      then: [
        ["t_.role", { role: pick(ROLES) }],
        ["t_.reg", { register: pick(REGISTERS), density: pick(DENSITIES) }],
        ["t_.motif", { contour: pick(CONTOURS), bars: pick(BARS) }],
        ["t_.fx", { fx: pick(FX_LIST) }],
      ],
    });
  }

  const gs = pick(pool.gameStates);
  rules.push({
    title: ["t.adaptive", { game_state: gs }],
    when: [["w.state", { game_state: gs }]],
    then: [
      ["t_.mix", { mix_action: pick(MIX_ACTIONS), layer_name: synthLayer, fade: pick(FADES) }],
    ],
  });

  return {
    domain: kind,
    head: [
      ["h.feature", { name: pick(pool.names) }],
      ["h.pitch", { thing: pick(pool.pitches) }],
    ],
    bg: [
      ["g.tempo", { tempo: pick(TEMPOS), meter: pick(METERS) }],
      ["g.key", { root: pick(ROOTS), scale: pick(SCALES) }],
      ["g.mood", { mood: pick(MOODS) }],
      ["g.space", { reverb: pick(REVERBS), warmth: pick(WARMTHS) }],
    ],
    fixed: 1,
    rules,
  };
}

await runGherkinGenerator({
  title: "Background Sounds Gherkin IR v4",
  repo: "yumon-games",
  defaultOut: "training-cache/gherkin-bg-sound",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature: buildSoundFeature,
});
