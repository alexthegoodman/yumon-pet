// Procedural 3D Game Logic Gherkin IR v4 (NPC AI, boss phases, 3D controllers, combat, stealth, systems).
//
// Run from yumon-pet/:
//   node scripts/gherkin/game_logic_3d.mjs --count 4000 --context 512 --out training-cache/gherkin-game-3d
//   node scripts/gherkin/game_logic_3d.mjs --themes test --count 400 --context 512 --seed 99991 --out training-cache/gherkin-game-3d-test

import { runGherkinGenerator, int, pick, chance, shuffle } from "./lib.mjs";

export const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A 3D game logic system for {thing}",
  "h.background": "Background:",
  "g.camera": "the 3D camera uses {camera_mode}",
  "g.nav": "movement uses {nav_mode}",
  "g.actor": "define {actor} with {stat_profile}",
  "g.sense": "{actor} perceives targets within a {range} {sense_type}",
  "g.state": "{actor} starts in {initial_state}",
  "t.ai": "Scenario: {actor} {behavior}",
  "t.mech": "Scenario: {mechanic} mechanic",
  "t.sys": "Scenario: {system_event} system",
  "g.cond_state": "the {actor} is in {state}",
  "g.cond_los": "{actor} has clear 3D line of sight to {target}",
  "g.cond_dist": "3D distance to {target} is {dist_cmp}",
  "g.cond_res": "{resource} is {res_cmp}",
  "w.trigger": "{trigger_event}",
  "t_.move3d": "{actor} {move_action} toward {target}",
  "t_.act": "{actor} performs {action}",
  "t_.state": "transition {actor} to {next_state}",
  "t_.sys_fx": "update {system_var} and emit {event_name}",
};

const KINDS = [
  "npc_ai",
  "boss_ai",
  "player_3d_controller",
  "combat_system",
  "stealth_system",
  "quest_world_system",
  "companion_ai",
  "vehicle_physics",
];

const CAMERA_MODES = ["third-person orbit", "first-person", "over-the-shoulder", "isometric 3D", "lock-on chase"];
const NAV_MODES = ["navmesh pathfinding", "ground raycast", "3D flight volume", "spline track", "capsule sweep"];
const STAT_PROFILES = ["light agile", "armored heavy", "ranged sniper", "flying skimmer", "balanced explorer"];
const RANGES = ["short", "medium", "long", "wide"];
const SENSE_TYPES = ["sight cone", "hearing sphere", "aggro radius", "raycast beam", "proximity aura"];
const INITIAL_STATES = ["patrol", "idle", "guard", "hidden", "grounded", "hovering"];

const STATES = ["patrol", "alert", "combat", "flanking", "staggered", "retreating", "airborne", "enraged"];
const DIST_CMPS = ["within melee reach", "inside aggro range", "beyond leash range", "above ground clearance", "inside cover radius"];
const RESOURCES = ["stamina", "shield charge", "ammo reserve", "ability cooldown", "poise meter", "boost fuel"];
const RES_CMPS = ["above threshold", "depleted", "off cooldown", "fully charged"];

const TRIGGERS = [
  "the target enters the 3D sight cone",
  "the player fires a weapon nearby",
  "health drops below half",
  "the AI tick timer fires",
  "a capsule collision impulse exceeds threshold",
  "the player presses the dodge input",
  "the target breaks line of sight behind cover",
  "the lock-on target switches",
];

const MOVE_ACTIONS = [
  "navigates along the navmesh",
  "strafes laterally",
  "flanks around cover",
  "retreats to a cover node",
  "leaps along a ballistic arc",
  "orbits at range",
  "swoops downward",
];

const ACTIONS = [
  "a telegraphed melee cleave",
  "a three-round burst",
  "a directional shield block",
  "an alert callout",
  "a phase shift dash",
  "a grapple pull",
  "a ground slam shockwave",
];

const NEXT_STATES = ["combat", "alert", "patrol", "staggered", "retreating", "phase two", "cooldown"];
const SYSTEM_VARS = ["threat level", "combo counter", "quest progress", "wave budget", "stealth suspicion", "airborne velocity"];
const EVENT_NAMES = ["on_aggro", "on_stagger", "on_cover_found", "on_phase_change", "on_objective_complete", "on_hit_confirm"];

const POOLS = {
  train: {
    names: [
      "Sentinel Patrol AI", "Behemoth Boss Logic", "Third-Person Traversal",
      "Tactical Cover Combat", "Shadow Stealth System", "Outpost Wave Spawner",
      "Drone Companion AI", "Hover Skiff Physics",
    ],
    pitches: [
      "3D enemy patrol, flanking, and cover behavior",
      "multi-phase 3D boss combat and stagger mechanics",
      "responsive 3D movement with vaulting, dashing, and lock-on",
      "line-of-sight stealth detection and alert propagation",
    ],
    actors: ["the iron sentinel", "the skywing", "the squad scout", "the player", "the support drone", "the heavy warden"],
    targets: ["the player", "the nearest cover node", "the active waypoint", "the locked enemy"],
    behaviors: ["spots an intruder", "flanks behind cover", "loses line of sight", "enters phase two", "calls for backup"],
    mechanics: ["vault over obstacle", "airborne dash", "target lock-on", "grapple swing", "slope slide"],
    systemEvents: ["wave escalation", "stealth suspicion", "stamina recovery", "checkpoint sync", "loot drop"],
  },
  test: {
    names: [
      "Obsidian Stalker AI", "Harbor Turret Logic", "Glider Flight Controller",
      "Sanctum Puzzle System",
    ],
    pitches: [
      "3D aerial pursuit and dive-bomb behavior",
      "altitude-aware 3D glider and thermal lift mechanics",
    ],
    actors: ["the cinder stalker", "the harbor drone", "the pathfinder", "the player"],
    targets: ["the player", "the high perch", "the beacon node"],
    behaviors: ["tracks footsteps", "dives from altitude", "breaks off pursuit", "shields allies"],
    mechanics: ["wall kick", "thermal glide", "parry deflect", "ledge climb"],
    systemEvents: ["aggro decay", "shield recharge", "alarm cooldown", "region unlock"],
  },
};

function buildLogic3dFeature(kind, pool) {
  const actor = pick(pool.actors);
  const target = pick(pool.targets);

  const bg = [
    ["g.camera", { camera_mode: pick(CAMERA_MODES) }],
    ["g.nav", { nav_mode: pick(NAV_MODES) }],
    ["g.actor", { actor, stat_profile: pick(STAT_PROFILES) }],
    ["g.sense", { actor, range: pick(RANGES), sense_type: pick(SENSE_TYPES) }],
    ["g.state", { actor, initial_state: pick(INITIAL_STATES) }],
  ];

  const rules = [];
  const aiCount = int(2, 3);
  for (const beh of shuffle(pool.behaviors).slice(0, aiCount)) {
    const given = [
      ["g.cond_state", { actor, state: pick(STATES) }],
      chance(0.5)
        ? ["g.cond_los", { actor, target }]
        : ["g.cond_dist", { target, dist_cmp: pick(DIST_CMPS) }],
    ];
    rules.push({
      title: ["t.ai", { actor, behavior: beh }],
      given,
      when: [["w.trigger", { trigger_event: pick(TRIGGERS) }]],
      then: [
        ["t_.move3d", { actor, move_action: pick(MOVE_ACTIONS), target }],
        ["t_.act", { actor, action: pick(ACTIONS) }],
        ["t_.state", { actor, next_state: pick(NEXT_STATES) }],
      ],
    });
  }

  const mech = pick(pool.mechanics);
  rules.push({
    title: ["t.mech", { mechanic: mech }],
    given: [["g.cond_res", { resource: pick(RESOURCES), res_cmp: pick(RES_CMPS) }]],
    when: [["w.trigger", { trigger_event: pick(TRIGGERS) }]],
    then: [
      ["t_.move3d", { actor, move_action: pick(MOVE_ACTIONS), target }],
      ["t_.act", { actor, action: pick(ACTIONS) }],
    ],
  });

  const sysEv = pick(pool.systemEvents);
  rules.push({
    title: ["t.sys", { system_event: sysEv }],
    when: [["w.trigger", { trigger_event: pick(TRIGGERS) }]],
    then: [
      ["t_.sys_fx", { system_var: pick(SYSTEM_VARS), event_name: pick(EVENT_NAMES) }],
      ["t_.state", { actor, next_state: pick(NEXT_STATES) }],
    ],
  });

  return {
    domain: kind,
    head: [
      ["h.feature", { name: pick(pool.names) }],
      ["h.pitch", { thing: pick(pool.pitches) }],
    ],
    bg,
    fixed: 0,
    rules,
  };
}

await runGherkinGenerator({
  title: "3D Game Logic Gherkin IR v4",
  repo: "yumon-games",
  defaultOut: "training-cache/gherkin-game-3d",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature: buildLogic3dFeature,
});
