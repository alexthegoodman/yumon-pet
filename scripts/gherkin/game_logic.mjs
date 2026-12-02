// Procedural game-logic Gherkin: features that *define* a small 2D game rather than test one.
// The Background sets up the world (arena, view, player, things and how they move), and each
// Scenario is one rule: a trigger (When), optional guards (Given) and effects (Then). Every line
// comes from STEPS, a closed template set that Indie Machine's game compiler
// (indie-machine lib/gherkin-game) turns into TypeScript, so anything Yumon learns here compiles.
//
//   node scripts/gherkin/game_logic.mjs --out training-cache/gherkin-game --count 10000
//   node scripts/gherkin/game_logic.mjs --out training-cache/gherkin-game-test --count 400 --themes test --seed 7
//
// --themes train (default) uses the TRAIN noun and name pools, --themes test the TEST pools,
// which share no nouns or game names with TRAIN (held-out test set and eval prompts).
// Importing this file only defines STEPS / SINGULAR / pluralize / singularize / ARCHETYPES; it
// generates only when run directly. Outputs: units.jsonl ({repo, file, kind, domain, tokens,
// text}), preview.md, stats.json (template usage; every template should be used).
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { seed, int, pick, chance, shuffle, cap, an } from "./lib.mjs";
import { writeGrammar } from "./grammar.mjs";

// ---------------------------------------------------------------------------------------
// Step templates. h. headers, t. scenario titles (free text for the compiler), g. setup and
// guards, w. triggers, t_. effects. Closed slots (compiler): n m (integers), thing/things/
// a_thing (any noun), a_color (a/an + color), shape, place, edge, key, size, strength, dir; quoted sound/text.
export const STEPS = {
  "h.feature": "Feature: {game}",
  "h.pitch": "{pitch}",
  "h.background": "Background:",
  // Titles
  "t.collect": "Scenario: Collect {a_thing}",
  "t.collect_all": "Scenario: Collect every {thing}",
  "t.hurt": "Scenario: Touch {a_thing}",
  "t.no_lives": "Scenario: Run out of lives",
  "t.no_health": "Scenario: Run out of health",
  "t.time_up": "Scenario: Time runs out",
  "t.survive": "Scenario: Survive until the timer runs out",
  "t.spawn": "Scenario: {A_thing} appears every {n} seconds",
  "t.dodged": "Scenario: Dodge {a_thing}",
  "t.missed": "Scenario: Miss {a_thing}",
  "t.shoot": "Scenario: Shoot {a_thing}",
  "t.hit": "Scenario: {A_thing} hits {a_thing2}",
  "t.clear": "Scenario: Clear every {thing}",
  "t.jump": "Scenario: Jump",
  "t.dash": "Scenario: Dash",
  "t.fall": "Scenario: Fall off the bottom",
  "t.goal": "Scenario: Reach the {thing}",
  "t.power": "Scenario: Pick up {a_thing}",
  "t.powered": "Scenario: Touch {a_thing} while powered up",
  "t.unpowered": "Scenario: Touch {a_thing} without a power-up",
  "t.key": "Scenario: Pick up the {thing}",
  "t.locked": "Scenario: Open the {thing} with the {thing2}",
  "t.no_key": "Scenario: The {thing} is locked",
  "t.bounce": "Scenario: The {thing} bounces off the {thing2}",
  "t.score_win": "Scenario: Reach {n} points",
  "t.harder": "Scenario: Things get harder",
  "t.tick": "Scenario: Points for staying alive",
  "t.start": "Scenario: Show the goal",
  "t.bonus": "Scenario: Bonus time",
  "t.heal": "Scenario: Heal with {a_thing}",
  "t.extra_life": "Scenario: Extra life",
  "t.teleport": "Scenario: The {things} move around",
  "t.carry_score": "Scenario: Collect {n} {things}",
  // World setup (Background)
  "g.arena": "the arena is {n} by {m} tiles",
  "g.view_top": "the game is seen from above",
  "g.view_side": "the game is seen from the side",
  "g.gravity": "gravity is {strength}",
  "g.background": "the background is {color}",
  "g.walls": "a wall runs around the edge of the arena",
  "g.walls_open": "walls run along the top and the sides of the arena",
  "g.floor": "a floor runs along the bottom of the arena",
  "g.player_looks": "the player is {a_color} {shape}",
  "g.player_size": "the player is {size}",
  "g.player_start": "the player starts at {place}",
  "g.player_speed": "the player moves at {n} tiles per second",
  "g.keys_arrows": "the player moves with the arrow keys",
  "g.keys_wasd": "the player moves with the \"w\", \"a\", \"s\" and \"d\" keys",
  "g.left_right": "the player can only move left and right",
  "g.jump_height": "the player can jump {n} tiles high",
  "g.lives": "the player has {n} lives",
  "g.health": "the player has {n} health",
  "g.score_start": "the score starts at {n}",
  "g.timer": "a timer counts down from {n} seconds",
  "g.n_random": "there are {n} {things} at random places",
  "g.n_row": "there are {n} {things} in a row along the {edge}",
  "g.n_grid": "there are {n} rows of {m} {things} at the top",
  "g.one_at": "there is {a_thing} at {place}",
  "g.none_yet": "there are no {things} yet",
  "g.looks": "each {thing} is {a_color} {shape}",
  "g.looks_one": "the {thing} is {a_color} {shape}",
  "g.size": "the {things} are {size}",
  "g.still": "the {things} stand still",
  "g.patrol": "the {things} walk left and right at {n} tiles per second",
  "g.patrol_v": "the {things} move up and down at {n} tiles per second",
  "g.chase": "the {things} chase the player at {n} tiles per second",
  "g.flee": "the {things} run away from the player at {n} tiles per second",
  "g.wander": "the {things} wander around at {n} tiles per second",
  "g.fall": "the {things} fall at {n} tiles per second",
  "g.bounce": "the {things} bounce around at {n} tiles per second",
  "g.fly": "the {things} fly at {n} tiles per second",
  "g.solid": "the {things} are solid",
  "g.solid_one": "the {thing} is solid",
  // Guards (Scenario Given)
  "g.carrying": "the player is carrying the {thing}",
  "g.not_carrying": "the player is not carrying the {thing}",
  "g.powered": "the player is powered up",
  "g.not_powered": "the player is not powered up",
  "g.score_least": "the score is at least {n}",
  "g.on_ground": "the player is on the ground",
  // Triggers (When)
  "w.touch": "the player touches {a_thing}",
  "w.hit": "{a_thing} touches {a_thing2}",
  "w.press": "the player presses \"{key}\"",
  "w.every": "{n} seconds pass",
  "w.start": "the game starts",
  "w.timer_out": "the timer runs out",
  "w.score": "the score reaches {n}",
  "w.none_left": "there are no {things} left",
  "w.health_zero": "the player's health reaches 0",
  "w.no_lives": "the player has no lives left",
  "w.edge": "{a_thing} reaches the {edge} edge",
  "w.player_edge": "the player reaches the {edge} edge",
  "w.collected": "the player has collected {n} {things}",
  // Effects (Then)
  "t_.gone": "the {thing} disappears",
  "t_.score_up": "the score goes up by {n}",
  "t_.score_down": "the score goes down by {n}",
  "t_.lose_life": "the player loses a life",
  "t_.gain_life": "the player gains a life",
  "t_.lose_health": "the player loses {n} health",
  "t_.gain_health": "the player gains {n} health",
  "t_.win": "the player wins",
  "t_.over": "the game is over",
  "t_.to_start": "the player goes back to the start",
  "t_.carry": "the player is carrying the {thing}",
  "t_.drop": "the player is no longer carrying the {thing}",
  "t_.power": "the player is powered up for {n} seconds",
  "t_.shoot": "{a_thing} flies {dir} from the player",
  "t_.spawn_random": "{a_thing} appears at a random place",
  "t_.spawn_edge": "{a_thing} appears at the {edge} edge",
  "t_.spawn_at": "{a_thing} appears at {place}",
  "t_.spawn_n": "{n} more {things} appear at random places",
  "t_.jump": "the player jumps",
  "t_.dash": "the player dashes forward",
  "t_.faster": "the {things} get faster",
  "t_.timer_add": "the timer gains {n} seconds",
  "t_.sound": "the \"{sound}\" sound plays",
  "t_.message": "the message \"{text}\" is shown",
  "t_.bounce": "the {thing} bounces back",
  "t_.push": "the player is pushed back",
  "t_.move_random": "the {thing} moves to a random place",
  "t_.shake": "the screen shakes",
};

// When {n} is 1 the noun after it is singular. The compiler builds the same singular variants.
export const SINGULAR = [
  ["there are {n} {things}", "there is {n} {thing}"],
  ["{n} more {things} appear", "{n} more {thing} appears"],
  ["{n} {things}", "{n} {thing}"],
  ["{n} seconds pass", "{n} second passes"],
  ["{n} lives", "{n} life"],
  ["{n} seconds", "{n} second"],
  ["{n} tiles", "{n} tile"],
  ["{n} rows", "{n} row"],
];

// Closed slot values. The compiler accepts exactly these (lowercased).
export const COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "gray", "black", "brown", "cyan"];
export const SHAPES = ["square", "circle", "triangle", "diamond", "star"];
export const PLACES = ["the center", "the top left corner", "the top right corner", "the bottom left corner", "the bottom right corner",
  "the top middle", "the bottom middle", "the left side", "the right side"];
export const EDGES = ["top", "bottom", "left", "right"];
export const KEYS = ["space", "z", "x", "c", "e", "f", "enter", "shift", "up arrow"];
export const SIZES = ["tiny", "small", "big", "wide", "tall"];
export const STRENGTHS = ["weak", "normal", "strong"];
export const DIRS = ["up", "down", "left", "right", "forward"];

// Plurals: regular -s, -y -> -ies, -s/-x/-ch/-sh -> -es, on the last word. Nouns that do not
// round-trip through singularize() are refused when themes load.
export function pluralize(noun) {
  const words = noun.split(" "); const w = words.pop();
  const p = /[^aeiou]y$/.test(w) ? w.slice(0, -1) + "ies" : /(s|x|ch|sh)$/.test(w) ? w + "es" : w + "s";
  return [...words, p].join(" ");
}
export function singularize(noun) {
  const words = noun.split(" "); const w = words.pop();
  const s = /[^aeiou]ies$/.test(w) ? w.slice(0, -3) + "y" : /(s|x|ch|sh)es$/.test(w) ? w.slice(0, -2) : w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w;
  return [...words, s].join(" ");
}

// ---------------------------------------------------------------------------------------
// Themes: noun pools per role. TRAIN and TEST share no nouns and no game names.
const POOLS = {
  train: {
    pickup: ["coin", "gem", "star", "apple", "carrot", "crystal", "shell", "battery", "mushroom", "cherry", "gold coin", "berry", "leaf", "pearl", "orb"],
    hazard: ["ghost", "bat", "slime", "spider", "robot", "mummy", "crab", "wasp", "drone", "shark", "goblin", "skeleton", "snake", "bee", "mole"],
    falling: ["rock", "meteor", "fireball", "snowball", "anvil", "icicle", "boulder", "bomb", "brick", "acid drop"],
    catchable: ["apple", "egg", "raindrop", "cupcake", "melon", "present", "fish", "lemon", "donut", "acorn"],
    shot: ["bullet", "laser", "arrow", "spark", "dart", "bolt"],
    invader: ["alien", "invader", "saucer", "bug", "ufo", "asteroid"],
    brick: ["brick", "block", "crate", "tile", "glass pane"],
    ball: ["ball", "puck", "orb"],
    platform: ["platform", "ledge", "cloud", "log", "girder"],
    goal: ["flag", "portal", "exit", "chest", "trophy", "door"],
    key: ["key", "keycard", "crowbar"],
    gate: ["gate", "door", "vault", "barrier"],
    power: ["power pill", "potion", "shield", "hammer", "star fruit"],
    heal: ["heart", "medkit", "potion", "bandage"],
    names: ["Coin Rush", "Gem Grabber", "Rock Rain", "Meteor Dodge", "Apple Catch", "Star Shooter", "Alien Sweep", "Ghost Chase",
      "Pellet Panic", "Hop Hop", "Cliff Jumper", "Brick Buster", "Block Breaker", "Key Quest", "Vault Runner", "Mummy Night",
      "Last Stand", "Bee Swarm", "Shell Seeker", "Egg Drop", "Snow Day", "Robot Run", "Crystal Cave", "Mushroom Hunt",
      "Space Patrol", "Moon Hop", "Drone Dash", "Crab Beach", "Goblin Woods", "Treasure Hunt", "Bomb Squad", "Berry Picker",
      "Spider Den", "Ufo Attack", "Puck Smash", "Cloud Climber", "Shark Bay", "Lava Run", "Night Market", "Pixel Pop"],
  },
  test: {
    pickup: ["lantern", "ruby", "token", "seed", "feather", "button"],
    hazard: ["beetle", "wolf", "yeti", "hornet", "ninja", "jelly"],
    falling: ["comet", "coconut", "piano", "hailstone"],
    catchable: ["pumpkin", "peach", "muffin", "plum"],
    shot: ["pellet", "beam", "missile"],
    invader: ["martian", "squid", "probe"],
    brick: ["tablet", "panel", "stone"],
    ball: ["marble", "comet"],
    platform: ["shelf", "raft", "branch"],
    goal: ["beacon", "rocket", "nest"],
    key: ["badge", "lever"],
    gate: ["hatch", "fence"],
    power: ["garlic", "magnet"],
    heal: ["soup", "kit"],
    names: ["Lantern Lane", "Comet Catcher", "Wolf Hollow", "Peach Fall", "Martian Mayhem", "Marble Mash", "Hatch Escape",
      "Yeti Peak", "Raft Hopper", "Hornet Hive", "Token Trail", "Beacon Bay"],
  },
};
function checkPools(pools) {
  for (const [role, xs] of Object.entries(pools)) if (role !== "names") for (const x of xs) {
    if (singularize(pluralize(x)) !== x) throw new Error(`noun "${x}" does not round-trip (${pluralize(x)})`);
  }
}
checkPools(POOLS.train); checkPools(POOLS.test);
for (const role of Object.keys(POOLS.train)) for (const x of POOLS.test[role]) {
  const all = Object.values(POOLS.train).flat();
  if (all.includes(x) && role !== "names") throw new Error(`test noun "${x}" is also a train noun`);
}

// Eval openings: TEST nouns and names only. Same list as gherkin_game_eval_prompts() in
// src/brain/train.rs (train_code's eval_stage "gherkin-game").
export const EVAL_PROMPTS = [
  "Feature: Lantern Rush\n  Collect every lantern and keep away from the beetles\n\n  Background:\n    Given",
  "Feature: Comet Catch\n\n  Background:\n    Given the arena is 20 by 14 tiles\n    And the game is seen from above\n    And the player can only move left and right\n    And",
  "Feature: Martian Invasion\n  Shoot down every martian\n\n  Background:\n    Given",
  "Feature: Shelf Hopper\n\n  Background:\n    Given the arena is 24 by 12 tiles\n    And the game is seen from the side\n    And a floor runs along the bottom of the arena\n    And",
  "Feature: Panel Breaker\n  Break every panel without dropping the marble\n\n  Background:\n    Given",
  "Feature: Hatch Escape\n  Find the badge, open the hatch and reach the beacon\n\n  Background:\n    Given",
  "Feature: Yeti Night\n  Stay alive for 60 seconds\n\n  Background:\n    Given",
  "Feature: Wolf Hollow\n\n  Background:\n    Given the arena is 16 by 12 tiles\n    And the game is seen from above\n    And the player starts at the center\n    And the player has 3 lives\n    And there are 12 rubies at random places\n    And there are 2 wolves at random places\n    And the wolves chase the player at 3 tiles per second\n\n  Scenario: Touch a wolf\n    When the player touches a wolf\n    Then",
];

// ---------------------------------------------------------------------------------------
// Builders. A step is [key, slots]; a scenario is { title, given, when, then }.
const S = (key, slots = {}) => [key, slots];
const T = (thing) => ({ thing, things: pluralize(thing), a_thing: an(thing), A_thing: cap(an(thing)) });
const T2 = (thing) => ({ thing2: thing, a_thing2: an(thing) });
const rule = (title, when, then, given = []) => ({ title, given, when, then });
const looks = (thing, one = false) => S(one ? "g.looks_one" : "g.looks", { ...T(thing), a_color: an(pick(COLORS)), shape: pick(SHAPES) });
const sound = () => pick(["ding", "pop", "zap", "boom", "chime", "buzz", "whoosh", "crunch", "blip", "thud"]);
const maybeSound = (p = 0.35) => (chance(p) ? [S("t_.sound", { sound: sound() })] : []);
const maybeShake = (p = 0.2) => (chance(p) ? [S("t_.shake")] : []);
const speed = (lo, hi) => int(lo, hi);
const arena = (view) => (view === "side" ? S("g.arena", { n: int(18, 32), m: int(10, 16) }) : S("g.arena", { n: int(12, 30), m: int(10, 20) }));
const playerLooks = () => S("g.player_looks", { a_color: an(pick(COLORS)), shape: pick(SHAPES) });
const keys = (lr) => (lr ? [S("g.left_right"), ...(chance(0.5) ? [S("g.keys_arrows")] : [])] : [chance(0.65) ? S("g.keys_arrows") : S("g.keys_wasd")]);
const livesOrHealth = () => (chance(0.65) ? { lives: int(1, 5) } : { health: pick([3, 5, 10, 20, 100]) });
const scoreUp = () => S("t_.score_up", { n: pick([1, 5, 10, 25, 50, 100]) });
const ouch = (st, thing) => {
  // Getting hurt: a life or health, often back to the start, sometimes a sound.
  const out = st.lives ? [S("t_.lose_life")] : [S("t_.lose_health", { n: pick([1, 2, 5, 10, 25].filter((x) => x <= st.health)) })];
  if (chance(0.35)) out.push(S("t_.to_start")); else if (chance(0.3)) out.push(S("t_.push"));
  if (chance(0.15)) out.push(S("t_.score_down", { n: pick([5, 10, 50]) }));
  if (chance(0.3)) out.push(S("t_.gone", T(thing)));
  return [...out, ...maybeSound(), ...maybeShake()];
};
const deathRules = (st) => {
  const out = [];
  if (st.health) out.push(rule(S("t.no_health"), [S("w.health_zero")], chance(0.5) ? [S("t_.over")] : [S("t_.lose_life")]));
  if (st.lives || (st.health && out[0]?.then[0][0] === "t_.lose_life")) {
    out.push(rule(S("t.no_lives"), [S("w.no_lives")], [S("t_.over"), ...(chance(0.4) ? [S("t_.message", { text: pick(["game over", "try again", "so close"]) })] : [])]));
  }
  return out;
};
// Background lines for the player, given state st ({lives|health}) and options.
function playerSetup(st, { view, lr = false, start, speedRange = [4, 9] } = {}) {
  const out = [playerLooks()];
  if (chance(0.25)) out.push(S("g.player_size", { size: pick(lr ? ["wide", "small", "big"] : ["small", "big", "tiny"]) }));
  out.push(S("g.player_start", { place: start ?? pick(PLACES) }));
  out.push(S("g.player_speed", { n: speed(...speedRange) }));
  if (view !== "side") out.push(...keys(lr)); else if (chance(0.5)) out.push(S("g.keys_arrows"));
  if (st.lives) out.push(S("g.lives", { n: st.lives }));
  if (st.health) out.push(S("g.health", { n: st.health }));
  return out;
}
const world = (view) => {
  const out = [arena(view), S(view === "side" ? "g.view_side" : "g.view_top")];
  if (view === "side" && chance(0.5)) out.push(S("g.gravity", { strength: pick(STRENGTHS) }));
  if (chance(0.45)) out.push(S("g.background", { color: pick(COLORS) }));
  return out;
};
const pitch = (text) => (chance(0.6) ? text : null);
// Most game names come from the game's own nouns ("Comet Catch"), so a title is a hint; the rest
// come from the pool's fixed names.
const title = (P, noun, words) => (chance(0.7) ? `${noun.split(" ").map(cap).join(" ")} ${pick(words)}` : pick(P.names));

// ---------------------------------------------------------------------------------------
// Archetypes: pools -> { game, kind, pitch, background, rules }. Rules are shuffled (the
// first `fixed` stay first) and a few optional ones are dropped, so features vary.
export const ARCHETYPES = {
  collect(P) {
    const coin = pick(P.pickup); const foe = pick(P.hazard.filter((h) => h !== coin)); const st = livesOrHealth();
    const timed = chance(0.45); const foes = chance(0.75); const n = int(5, 25);
    const bg = [...world("top"), ...(chance(0.5) ? [S("g.walls")] : []), ...playerSetup(st, {}),
      S("g.n_random", { ...T(coin), n }), looks(coin)];
    if (foes) bg.push(S("g.n_random", { ...T(foe), n: int(1, 6) }), looks(foe), pick([
      S("g.chase", { ...T(foe), n: speed(1, 5) }), S("g.wander", { ...T(foe), n: speed(2, 6) }), S("g.patrol", { ...T(foe), n: speed(2, 6) }),
      S("g.patrol_v", { ...T(foe), n: speed(2, 6) }), S("g.bounce", { ...T(foe), n: speed(2, 7) }), S("g.still", T(foe))]));
    if (timed) bg.push(S("g.timer", { n: pick([30, 45, 60, 90, 120]) }));
    if (chance(0.2)) bg.push(S("g.score_start", { n: 0 }));
    const rules = [rule(S("t.collect", T(coin)), [S("w.touch", T(coin))], [S("t_.gone", T(coin)), scoreUp(), ...maybeSound()]),
      chance(0.5) ? rule(S("t.collect_all", T(coin)), [S("w.none_left", T(coin))], [S("t_.win"), ...maybeSound(0.3)])
        : (() => { const k = Math.max(1, n - int(0, 4)); return rule(S("t.carry_score", { ...T(coin), n: k }), [S("w.collected", { ...T(coin), n: k })], [S("t_.win")]); })()];
    if (foes) rules.push(rule(S("t.hurt", T(foe)), [S("w.touch", T(foe))], ouch(st, foe)), ...deathRules(st));
    if (timed) rules.push(rule(S("t.time_up"), [S("w.timer_out")], [S("t_.over")]));
    if (chance(0.3)) rules.push(rule(S("t.start"), [S("w.start")], [S("t_.message", { text: `collect every ${coin}` })]));
    if (chance(0.25) && timed) rules.push(rule(S("t.bonus"), [S("w.score", { n: pick([50, 100, 200]) })], [S("t_.timer_add", { n: pick([5, 10, 15]) })]));
    if (chance(0.25)) rules.push(rule(S("t.teleport", T(coin)), [S("w.every", { n: pick([3, 5, 8]) })], [S("t_.move_random", T(coin))]));
    if (chance(0.2) && foes) rules.push(rule(S("t.harder"), [S("w.every", { n: pick([10, 15, 20]) })], [S("t_.faster", T(foe))]));
    if (chance(0.2)) bg.push(S("g.flee", { ...T(coin), n: speed(1, 3) }));
    if (chance(0.2) && st.lives) rules.push(rule(S("t.extra_life"), [S("w.score", { n: pick([100, 200, 500]) })], [S("t_.gain_life"), ...maybeSound(0.4)]));
    return { kind: "collect", game: title(P, coin, ["Rush", "Hunt", "Grab", "Dash", "Frenzy"]), pitch: pitch(foes ? `collect every ${coin} and keep away from the ${pluralize(foe)}` : `collect every ${coin}`), bg, rules, fixed: 1 };
  },
  dodge(P) {
    const rock = pick(P.falling); const st = livesOrHealth(); const side = chance(0.5); const every = pick([1, 2, 3]);
    const bg = [...world(side ? "side" : "top"), ...(side ? [S("g.floor")] : []), ...playerSetup(st, { view: side ? "side" : "top", lr: true, start: "the bottom middle" }),
      S("g.none_yet", T(rock)), looks(rock), S("g.fall", { ...T(rock), n: speed(3, 10) })];
    if (chance(0.5)) bg.push(S("g.size", { ...T(rock), size: pick(["small", "big", "tiny"]) }));
    const surviveTime = chance(0.6);
    if (surviveTime) bg.push(S("g.timer", { n: pick([30, 45, 60, 90]) }));
    const rules = [rule(S("t.spawn", { ...T(rock), n: every }), [S("w.every", { n: every })], [S("t_.spawn_edge", { ...T(rock), edge: "top" })]),
      rule(S("t.hurt", T(rock)), [S("w.touch", T(rock))], [...ouch(st, rock).filter(([k]) => k !== "t_.to_start")]),
      rule(S("t.dodged", T(rock)), [S("w.edge", { ...T(rock), edge: "bottom" })], [S("t_.gone", T(rock)), ...(chance(0.7) ? [scoreUp()] : [])]),
      ...deathRules(st)];
    if (surviveTime) rules.push(rule(S("t.survive"), [S("w.timer_out")], [S("t_.win"), ...maybeSound()]));
    else { const k = pick([50, 100, 250]); rules.push(rule(S("t.score_win", { n: k }), [S("w.score", { n: k })], [S("t_.win")])); }
    if (chance(0.4)) rules.push(rule(S("t.harder"), [S("w.every", { n: pick([10, 15, 20]) })], [S("t_.faster", T(rock)), ...(chance(0.4) ? [S("t_.spawn_n", { ...T(rock), n: int(1, 3) })] : [])]));
    if (chance(0.3)) rules.push(rule(S("t.tick"), [S("w.every", { n: 1 })], [S("t_.score_up", { n: pick([1, 5]) })]));
    return { kind: "dodge", game: title(P, rock, ["Rain", "Storm", "Dodge", "Drop", "Fall"]), pitch: pitch(`dodge the falling ${pluralize(rock)}`), bg, rules, fixed: 1 };
  },
  catcher(P) {
    const fruit = pick(P.catchable); const bomb = pick(P.falling.filter((x) => x !== fruit)); const st = { lives: int(1, 5) }; const bombs = chance(0.5);
    const bg = [...world("top"), ...playerSetup(st, { lr: true, start: "the bottom middle" }),
      S("g.none_yet", T(fruit)), looks(fruit), S("g.fall", { ...T(fruit), n: speed(2, 7) })];
    if (bombs) bg.push(S("g.none_yet", T(bomb)), looks(bomb), S("g.fall", { ...T(bomb), n: speed(3, 8) }));
    const every = pick([1, 2, 3]);
    const rules = [rule(S("t.spawn", { ...T(fruit), n: every }), [S("w.every", { n: every })], [S("t_.spawn_edge", { ...T(fruit), edge: "top" })]),
      rule(S("t.collect", T(fruit)), [S("w.touch", T(fruit))], [S("t_.gone", T(fruit)), scoreUp(), ...maybeSound()]),
      rule(S("t.missed", T(fruit)), [S("w.edge", { ...T(fruit), edge: "bottom" })], [S("t_.gone", T(fruit)), S("t_.lose_life")]),
      ...deathRules(st), (() => { const k = pick([50, 100, 200, 500]); return rule(S("t.score_win", { n: k }), [S("w.score", { n: k })], [S("t_.win")]); })()];
    if (bombs) {
      const e2 = pick([3, 4, 5]);
      rules.push(rule(S("t.spawn", { ...T(bomb), n: e2 }), [S("w.every", { n: e2 })], [S("t_.spawn_edge", { ...T(bomb), edge: "top" })]),
        rule(S("t.hurt", T(bomb)), [S("w.touch", T(bomb))], chance(0.5) ? [S("t_.gone", T(bomb)), S("t_.lose_life"), ...maybeShake(0.5)] : [S("t_.over")]));
    }
    if (chance(0.3)) rules.push(rule(S("t.harder"), [S("w.score", { n: pick([20, 30, 50]) })], [S("t_.faster", T(fruit))]));
    return { kind: "catcher", game: title(P, fruit, ["Catch", "Catcher", "Drop", "Basket"]), pitch: pitch(`catch the ${pluralize(fruit)} before they hit the ground`), bg, rules, fixed: 2 };
  },
  shooter(P) {
    const alien = pick(P.invader); const shot = pick(P.shot); const zap = pick(P.shot.filter((x) => x !== shot)); const st = { lives: int(1, 5) };
    const grid = chance(0.6); const key = pick(["space", "z", "x", "up arrow", "f"]);
    const bg = [...world("top"), ...playerSetup(st, { lr: true, start: "the bottom middle" }),
      grid ? S("g.n_grid", { ...T(alien), n: int(1, 4), m: int(4, 10) }) : S("g.n_row", { ...T(alien), n: int(4, 10), edge: "top" }),
      looks(alien), pick([S("g.patrol", { ...T(alien), n: speed(1, 4) }), S("g.still", T(alien)), S("g.patrol", { ...T(alien), n: speed(1, 4) })]),
      S("g.none_yet", T(shot)), looks(shot), S("g.fly", { ...T(shot), n: speed(8, 16) })];
    if (chance(0.4)) bg.push(S("g.size", { ...T(shot), size: "tiny" }));
    const fire = chance(0.6);
    if (fire) bg.push(S("g.none_yet", T(zap)), looks(zap), S("g.fall", { ...T(zap), n: speed(3, 8) }));
    const rules = [rule(S("t.shoot", T(alien)), [S("w.press", { key })], [S("t_.shoot", { ...T(shot), dir: "up" }), ...maybeSound(0.4)]),
      rule(S("t.hit", { ...T(shot), ...T2(alien) }), [S("w.hit", { ...T(shot), ...T2(alien) })],
        [S("t_.gone", T(shot)), S("t_.gone", T(alien)), scoreUp(), ...maybeSound(0.3)]),
      rule(S("t.clear", T(alien)), [S("w.none_left", T(alien))], [S("t_.win")]),
      rule(S("t.missed", T(shot)), [S("w.edge", { ...T(shot), edge: "top" })], [S("t_.gone", T(shot))])];
    if (fire) {
      const e = pick([1, 2, 3]);
      rules.push(rule(S("t.spawn", { ...T(zap), n: e }), [S("w.every", { n: e })], [S("t_.spawn_edge", { ...T(zap), edge: "top" })]),
        rule(S("t.hurt", T(zap)), [S("w.touch", T(zap))], [S("t_.gone", T(zap)), S("t_.lose_life"), ...maybeShake(0.4)]), ...deathRules(st));
    }
    if (chance(0.4)) rules.push(rule(S("t.hurt", T(alien)), [S("w.touch", T(alien))], [S("t_.over")]));
    if (chance(0.3)) rules.push(rule(S("t.harder"), [S("w.every", { n: pick([10, 20]) })], [S("t_.faster", T(alien))]));
    return { kind: "shooter", game: title(P, alien, ["Attack", "Invasion", "Sweep", "Blaster", "Defender"]), pitch: pitch(`shoot down every ${alien}`), bg, rules, fixed: 2 };
  },
  chase(P) {
    const dot = pick(P.pickup); const ghost = pick(P.hazard); const pill = pick(P.power.filter((x) => x !== dot)); const st = { lives: int(1, 5) };
    const t = pick([5, 6, 8, 10]);
    const bg = [...world("top"), S("g.walls"), ...playerSetup(st, { speedRange: [4, 8] }),
      S("g.n_random", { ...T(dot), n: int(10, 40) }), looks(dot), ...(chance(0.5) ? [S("g.size", { ...T(dot), size: "tiny" })] : []),
      S("g.n_random", { ...T(ghost), n: int(2, 5) }), looks(ghost), S("g.chase", { ...T(ghost), n: speed(2, 5) }),
      S("g.n_random", { ...T(pill), n: int(1, 4) }), looks(pill)];
    const rules = [rule(S("t.collect", T(dot)), [S("w.touch", T(dot))], [S("t_.gone", T(dot)), scoreUp()]),
      rule(S("t.power", T(pill)), [S("w.touch", T(pill))], [S("t_.gone", T(pill)), S("t_.power", { n: t }), ...maybeSound(0.5)]),
      rule(S("t.powered", T(ghost)), [S("w.touch", T(ghost))], [S("t_.move_random", T(ghost)), S("t_.score_up", { n: pick([100, 200, 500]) })], [S("g.powered")]),
      rule(S("t.unpowered", T(ghost)), [S("w.touch", T(ghost))], [S("t_.lose_life"), S("t_.to_start"), ...maybeSound(0.3)], [S("g.not_powered")]),
      rule(S("t.collect_all", T(dot)), [S("w.none_left", T(dot))], [S("t_.win")]), ...deathRules(st)];
    if (chance(0.3)) rules.push(rule(S("t.harder"), [S("w.every", { n: pick([15, 20, 30]) })], [S("t_.faster", T(ghost))]));
    return { kind: "chase", game: title(P, ghost, ["Chase", "Maze", "Panic", "Hunt"]), pitch: pitch(`eat every ${dot} and turn the tables on the ${pluralize(ghost)}`), bg, rules, fixed: 0 };
  },
  platformer(P) {
    const plat = pick(P.platform); const coin = pick(P.pickup); const foe = pick(P.hazard); const goal = pick(P.goal); const st = livesOrHealth();
    const key = pick(["space", "up arrow", "z"]); const floor = chance(0.75);
    const bg = [...world("side"), ...(floor ? [S("g.floor")] : []), ...playerSetup(st, { view: "side", start: pick(["the left side", "the bottom left corner"]) }),
      S("g.jump_height", { n: int(2, 5) }),
      S("g.n_random", { ...T(plat), n: int(3, 10) }), looks(plat), S("g.size", { ...T(plat), size: "wide" }), S("g.solid", T(plat)),
      S("g.n_random", { ...T(coin), n: int(3, 15) }), looks(coin),
      S("g.one_at", { ...T(goal), place: pick(["the right side", "the top right corner", "the bottom right corner"]) }), looks(goal, true)];
    const foes = chance(0.75);
    if (foes) bg.push(S("g.n_random", { ...T(foe), n: int(1, 5) }), looks(foe), S("g.patrol", { ...T(foe), n: speed(1, 4) }));
    const rules = [rule(S("t.jump"), [S("w.press", { key })], [S("t_.jump"), ...maybeSound(0.3)], chance(0.5) ? [S("g.on_ground")] : []),
      rule(S("t.collect", T(coin)), [S("w.touch", T(coin))], [S("t_.gone", T(coin)), scoreUp(), ...maybeSound()]),
      rule(S("t.goal", T(goal)), [S("w.touch", T(goal))], chance(0.3) ? [S("t_.win")] : [S("t_.win"), S("t_.message", { text: pick(["level complete", "you made it", "well done"]) })],
        chance(0.25) ? [S("g.score_least", { n: pick([10, 30, 50]) })] : [])];
    if (foes) rules.push(rule(S("t.hurt", T(foe)), [S("w.touch", T(foe))], ouch(st, foe)), ...deathRules(st));
    if (!floor) rules.push(rule(S("t.fall"), [S("w.player_edge", { edge: "bottom" })], [st.lives ? S("t_.lose_life") : S("t_.over"), ...(st.lives ? [S("t_.to_start")] : [])]));
    if (!foes) rules.push(...deathRules(st));
    if (chance(0.25)) rules.push(rule(S("t.dash"), [S("w.press", { key: pick(["shift", "x", "c"]) })], [S("t_.dash")]));
    return { kind: "platformer", game: title(P, plat, ["Hopper", "Jumper", "Climb", "Leap"]), pitch: pitch(`jump across the ${pluralize(plat)} to the ${goal}`), bg, rules, fixed: 1 };
  },
  breakout(P) {
    const brick = pick(P.brick); const ball = pick(P.ball.filter((b) => b !== brick)); const st = { lives: int(1, 5) };
    const bg = [...world("top"), S("g.walls_open"), ...playerSetup(st, { lr: true, start: "the bottom middle", speedRange: [6, 12] }).map((x) => x[0] === "g.player_size" ? S("g.player_size", { size: "wide" }) : x),
      S("g.n_grid", { ...T(brick), n: int(2, 6), m: int(5, 12) }), looks(brick), ...(chance(0.6) ? [S("g.size", { ...T(brick), size: "wide" })] : []), S("g.solid", T(brick)),
      S("g.one_at", { ...T(ball), place: "the center" }), looks(ball, true), S("g.bounce", { ...T(ball), n: speed(5, 10) })];
    if (!bg.some((x) => x[0] === "g.player_size")) bg.splice(bg.findIndex((x) => x[0] === "g.player_looks") + 1, 0, S("g.player_size", { size: "wide" }));
    const rules = [rule(S("t.bounce", { ...T(ball), thing2: "player" }), [S("w.touch", T(ball))], [S("t_.bounce", T(ball)), ...maybeSound(0.3)]),
      rule(S("t.hit", { ...T(ball), ...T2(brick) }), [S("w.hit", { ...T(ball), ...T2(brick) })], [S("t_.gone", T(brick)), S("t_.bounce", T(ball)), scoreUp(), ...maybeSound(0.3)]),
      rule(S("t.missed", T(ball)), [S("w.edge", { ...T(ball), edge: "bottom" })], [S("t_.gone", T(ball)), S("t_.lose_life"), S("t_.spawn_at", { ...T(ball), place: "the center" })]),
      rule(S("t.clear", T(brick)), [S("w.none_left", T(brick))], [S("t_.win"), ...maybeSound(0.3)]), ...deathRules(st)];
    if (chance(0.3)) rules.push(rule(S("t.harder"), [S("w.score", { n: pick([50, 100, 200]) })], [S("t_.faster", T(ball))]));
    return { kind: "breakout", game: title(P, brick, ["Breaker", "Buster", "Smash", "Crusher"]), pitch: pitch(`break every ${brick} without dropping the ${ball}`), bg, rules, fixed: 2 };
  },
  keys(P) {
    const key = pick(P.key); const gate = pick(P.gate.filter((g) => g !== key)); const goal = pick(P.goal.filter((g) => g !== gate)); const foe = pick(P.hazard);
    const st = livesOrHealth(); const [kp, gp, tp] = shuffle(PLACES.filter((p) => p !== "the center"));
    const bg = [...world("top"), S("g.walls"), ...playerSetup(st, { start: "the center" }),
      S("g.one_at", { ...T(key), place: kp }), looks(key, true), S("g.one_at", { ...T(gate), place: gp }), looks(gate, true), S("g.solid_one", T(gate)),
      S("g.one_at", { ...T(goal), place: tp }), looks(goal, true)];
    const foes = chance(0.7);
    if (foes) bg.push(S("g.n_random", { ...T(foe), n: int(1, 5) }), looks(foe), pick([S("g.wander", { ...T(foe), n: speed(1, 4) }), S("g.chase", { ...T(foe), n: speed(1, 3) }), S("g.patrol_v", { ...T(foe), n: speed(1, 4) })]));
    if (chance(0.4)) bg.push(S("g.timer", { n: pick([30, 60, 90]) }));
    const rules = [rule(S("t.key", T(key)), [S("w.touch", T(key))], [S("t_.gone", T(key)), S("t_.carry", T(key)), ...maybeSound(0.4)]),
      rule(S("t.locked", { ...T(gate), thing2: key }), [S("w.touch", T(gate))], [S("t_.gone", T(gate)), S("t_.drop", T(key)), ...maybeSound(0.3)], [S("g.carrying", T(key))]),
      ...(chance(0.5) ? [rule(S("t.no_key", T(gate)), [S("w.touch", T(gate))], [S("t_.message", { text: `find the ${key}` })], [S("g.not_carrying", T(key))])] : []),
      rule(S("t.goal", T(goal)), [S("w.touch", T(goal))], [S("t_.win")])];
    if (foes) rules.push(rule(S("t.hurt", T(foe)), [S("w.touch", T(foe))], ouch(st, foe)), ...deathRules(st));
    if (bg.some((x) => x[0] === "g.timer")) rules.push(rule(S("t.time_up"), [S("w.timer_out")], [S("t_.over")]));
    return { kind: "keys", game: title(P, gate, ["Escape", "Quest", "Heist", "Puzzle"]), pitch: pitch(`find the ${key}, open the ${gate} and reach the ${goal}`), bg, rules, fixed: 0 };
  },
  survival(P) {
    const foe = pick(P.hazard); const heal = pick(P.heal); const st = livesOrHealth(); const t = pick([30, 60, 90, 120]);
    const bg = [...world("top"), ...(chance(0.6) ? [S("g.walls")] : []), ...playerSetup(st, { start: "the center", speedRange: [5, 9] }),
      S("g.n_random", { ...T(foe), n: int(1, 4) }), looks(foe), S("g.chase", { ...T(foe), n: speed(2, 5) }), S("g.timer", { n: t })];
    const heals = chance(0.5);
    if (heals) bg.push(S("g.none_yet", T(heal)), looks(heal));
    const e = pick([3, 5, 8, 10]);
    const rules = [rule(S("t.spawn", { ...T(foe), n: e }), [S("w.every", { n: e })], [S("t_.spawn_edge", { ...T(foe), edge: pick(EDGES) })]),
      rule(S("t.hurt", T(foe)), [S("w.touch", T(foe))], ouch(st, foe)), ...deathRules(st),
      rule(S("t.survive"), [S("w.timer_out")], [S("t_.win"), ...maybeSound(0.3)])];
    if (chance(0.5)) rules.push(rule(S("t.tick"), [S("w.every", { n: 1 })], [S("t_.score_up", { n: pick([1, 10]) })]));
    if (chance(0.4)) rules.push(rule(S("t.harder"), [S("w.every", { n: pick([10, 15, 20]) })], [S("t_.faster", T(foe))]));
    if (heals) {
      const h = pick([10, 15, 20]);
      rules.push(rule(S("t.spawn", { ...T(heal), n: h }), [S("w.every", { n: h })], [S("t_.spawn_random", T(heal))]),
        rule(st.lives ? S("t.extra_life") : S("t.heal", T(heal)), [S("w.touch", T(heal))], [S("t_.gone", T(heal)), st.lives ? S("t_.gain_life") : S("t_.gain_health", { n: pick([1, 5, 10, 25].filter((x) => x <= st.health)) })]));
    }
    if (chance(0.2)) rules.push(rule(S("t.dash"), [S("w.press", { key: pick(["space", "shift"]) })], [S("t_.dash")]));
    return { kind: "survival", game: title(P, foe, ["Night", "Siege", "Swarm", "Survival"]), pitch: pitch(`stay alive for ${t} seconds`), bg, rules, fixed: 0 };
  },
};

// ---------------------------------------------------------------------------------------
// Rendering. One feature = header (+ pitch), Background, Scenarios. Keyword by position.
const usage = Object.fromEntries(Object.keys(STEPS).map((k) => [k, 0]));
export function line(key, slots = {}, count = true) {
  let tpl = STEPS[key];
  if (tpl === undefined) throw new Error(`no step template ${key}`);
  if (String(slots.n) === "1") for (const [many, one] of SINGULAR) tpl = tpl.replace(many, one);
  if (count) usage[key]++;
  return tpl.replace(/\{(\w+)\}/g, (_, s) => {
    if (slots[s] === undefined) throw new Error(`${key}: slot {${s}} unset`);
    return String(slots[s]);
  });
}
const steps = (indent, groups) => groups.flatMap(([kw, list]) => list.map((st, i) => `${indent}${i ? "And" : kw} ${line(st[0], st[1])}`));
function renderFeature(ft, maxRules) {
  const keep = [...ft.rules.slice(0, ft.fixed), ...shuffle(ft.rules.slice(ft.fixed))].slice(0, maxRules);
  const head = [line("h.feature", { game: ft.game }), ...(ft.pitch ? [`  ${line("h.pitch", { pitch: cap(ft.pitch) })}`] : [])];
  const bg = [`  ${line("h.background")}`, ...steps("    ", [["Given", ft.bg]])];
  const rules = keep.map((r) => [`  ${line(r.title[0], r.title[1])}`, ...steps("    ", [["Given", r.given], ["When", r.when], ["Then", r.then]])]);
  return [head, bg, ...rules].map((p) => p.join("\n")).join("\n\n");
}

// ---------------------------------------------------------------------------------------
async function main() {
  const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
    if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1]]);
    return acc;
  }, []));
  const OUT = args.out ?? "training-cache/gherkin-game";
  const COUNT = Number(args.count ?? 10000);
  const CONTEXT = Number(args.context ?? 512);
  const SEED = Number(args.seed ?? 4815162342 % 2 ** 32);
  const THEMES = args.themes ?? "train";
  const TOKENIZER = args.tokenizer ?? "yumon_bpe/tokenizer.json";
  const HYPERFIELD = args.hyperfield ?? "../hyperfield/dist/index.js";
  if (!POOLS[THEMES]) throw new Error(`--themes must be train or test`);
  seed(SEED);
  const hf = await import(pathToFileURL(path.resolve(HYPERFIELD)).href);
  const tok = hf.text.Tokenizer.fromJSON(fs.readFileSync(TOKENIZER, "utf8"));
  const count = (text) => tok.encode(text, { addSpecialTokens: false }).length;
  const budget = CONTEXT - 2;
  const kinds = Object.keys(ARCHETYPES);
  const stats = { templates: Object.keys(STEPS).length, context: CONTEXT, themes: THEMES, seed: SEED, requested: COUNT, attempts: 0, duplicate: 0, trimmed: 0, too_long: 0, kept: 0, by_kind: {} };
  const seen = new Set();
  const units = [];
  while (units.length < COUNT && stats.attempts < COUNT * 20) {
    stats.attempts++;
    const kind = kinds[units.length % kinds.length];
    const ft = ARCHETYPES[kind](POOLS[THEMES]);
    // Render with every rule, then drop trailing optional rules until it fits the context.
    let maxRules = ft.rules.length;
    if (chance(0.3)) maxRules = Math.max(ft.fixed + 1, maxRules - int(1, 2));
    const snapshot = { ...usage };
    let text = renderFeature(ft, maxRules);
    let tokens = count(text);
    while (tokens > budget && maxRules > ft.fixed + 1) {
      Object.assign(usage, snapshot); maxRules--; stats.trimmed++;
      text = renderFeature(ft, maxRules); tokens = count(text);
    }
    if (tokens > budget) { Object.assign(usage, snapshot); stats.too_long++; continue; }
    const key = text.toLowerCase();
    if (seen.has(key)) { Object.assign(usage, snapshot); stats.duplicate++; continue; }
    seen.add(key);
    stats.by_kind[kind] = (stats.by_kind[kind] ?? 0) + 1;
    units.push({ repo: "procedural-game", file: `${kind}/${units.length}`, kind, domain: ft.game, tokens, text });
  }
  stats.kept = units.length;
  const toks = units.map((u) => u.tokens).sort((a, b) => a - b);
  stats.tokens = { total: toks.reduce((a, b) => a + b, 0), p10: toks[Math.floor(toks.length * 0.1)], p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) };
  // Titles and headers are counted too; h.pitch is optional, so every key should still be used.
  stats.unused_templates = Object.entries(usage).filter(([, n]) => n === 0).map(([k]) => k);
  stats.template_usage = usage;
  fs.mkdirSync(OUT, { recursive: true });
  fs.writeFileSync(path.join(OUT, "units.jsonl"), units.map((u) => JSON.stringify(u)).join("\n") + "\n");
  fs.writeFileSync(path.join(OUT, "stats.json"), JSON.stringify(stats, null, 2) + "\n");
  writeGrammar(OUT, { generator: path.relative(process.cwd(), process.argv[1]).replaceAll("\\", "/"), steps: STEPS, usage, units, singular: SINGULAR });
  const preview = kinds.flatMap((k) => units.filter((u) => u.kind === k).slice(0, 2))
    .map((u) => `## ${u.file} (${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n");
  fs.writeFileSync(path.join(OUT, "preview.md"), `# Procedural game-logic Gherkin samples\n\n${preview}`);
  const { template_usage, ...brief } = stats;
  console.log(JSON.stringify(brief, null, 2));
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) await main();
