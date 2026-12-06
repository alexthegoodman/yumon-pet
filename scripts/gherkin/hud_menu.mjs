// Procedural HUD & Menus Gherkin IR v4 (in-game HUD widgets, main/pause/inventory/shop menus).
//
// Run from yumon-pet/:
//   node scripts/gherkin/hud_menu.mjs --count 4000 --context 512 --out training-cache/gherkin-hud-menu
//   node scripts/gherkin/hud_menu.mjs --themes test --count 400 --context 512 --seed 99991 --out training-cache/gherkin-hud-menu-test

import { runGherkinGenerator, int, pick, chance, shuffle } from "./lib.mjs";

export const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A HUD and menu layout for {thing}",
  "h.background": "Background:",
  "g.style": "the interface uses a {ui_style} theme",
  "g.palette": "primary color is {primary} with {accent} highlights on {surface} panels",
  "g.font": "typography uses {font_pair}",
  "g.input": "navigation supports {input_mode}",
  "t.widget": "Scenario: Add the {widget_name} widget",
  "t.menu": "Scenario: Build the {section_name} menu",
  "t.state": "Scenario: Handle {ui_event}",
  "w.event": "{ui_event}",
  "t_.kind": "render it as a {widget_type}",
  "t_.anchor": "anchor it to the {anchor}",
  "t_.visibility": "show it {visibility}",
  "t_.anim": "animate updates with {anim}",
  "t_.panel": "lay out a {layout} panel at the {anchor}",
  "t_.items": "include actions for {actions}",
  "t_.bind": "bind {action} to {control}",
  "t_.open": "open the {target} with {transition}",
  "t_.feedback": "play {ui_sfx} and highlight the {target}",
};

const KINDS = [
  "combat_hud",
  "exploration_hud",
  "main_menu",
  "pause_menu",
  "inventory_screen",
  "quest_journal",
  "dialogue_overlay",
  "shop_menu",
];

const UI_STYLES = ["minimalist sci-fi", "diegetic amber", "crisp tactical", "fantasy parchment", "neon arcade", "industrial stencil"];
const PRIMARIES = ["warm ivory", "pale cyan", "amber gold", "slate gray", "emerald", "crimson"];
const ACCENTS = ["coral", "electric blue", "burnished brass", "mint", "violet", "bright white"];
const SURFACES = ["frosted dark", "matte charcoal", "translucent obsidian", "aged vellum", "deep navy"];
const FONT_PAIRS = ["space grotesk and jetbrains mono", "inter and ibm plex mono", "cinzel and dm sans", "rajdhani and roboto mono"];
const INPUT_MODES = ["keyboard and mouse", "gamepad", "hybrid keyboard and gamepad"];

const ANCHORS = ["top left", "top right", "top center", "bottom left", "bottom right", "bottom center", "center"];
const VISIBILITIES = ["always visible", "during combat only", "on value change", "while aiming", "on low threshold"];
const ANIMS = ["smooth fill", "pulse on low", "slide in", "fade out", "shake on hit", "scale pop"];

const LAYOUTS = ["centered vertical stack", "split two-column", "tabbed grid", "radial wheel", "bottom action bar"];
const CONTROLS = ["escape key", "tab key", "enter key", "start button", "shoulder bumper", "left click", "face button"];
const TRANSITIONS = ["a fast fade", "a slide from left", "a crisp scale pop", "a blur reveal"];
const UI_SFX = ["soft click", "brass chime", "tactical beep", "paper rustle", "synth confirm"];

const POOLS = {
  train: {
    names: [
      "Vanguard Combat HUD", "Frontier Pause Menu", "Outlander Inventory",
      "Citadel Main Menu", "Field Quest Journal", "Merchant Bazaar Menu",
      "Tactical Squad Overlay", "Starport Loadout",
    ],
    pitches: [
      "a clean 3D action game interface",
      "a diegetic survival HUD and quick wheel",
      "a responsive RPG menu and equipment screen",
      "a fast-paced shooter tactical overlay",
    ],
    widgets: [
      { name: "vitality bar", type: "health bar" },
      { name: "stamina arc", type: "radial stamina meter" },
      { name: "radar minimap", type: "minimap radar" },
      { name: "compass strip", type: "horizontal compass" },
      { name: "ammo counter", type: "ammo and clip readout" },
      { name: "ability hotbar", type: "cooldown skill bar" },
      { name: "objective tracker", type: "quest objective list" },
      { name: "aim reticle", type: "dynamic crosshair" },
      { name: "boss vitality", type: "boss health bar" },
      { name: "loot toast", type: "pickup notification banner" },
    ],
    menus: [
      { section: "title screen", actions: "new game, continue, load save, settings, and quit", bindAction: "continue" },
      { section: "pause overlay", actions: "resume, save game, options, controls, and exit", bindAction: "resume" },
      { section: "gear loadout", actions: "equip weapon, inspect stats, compare gear, and dismantle", bindAction: "equip weapon" },
      { section: "quest log", actions: "track quest, view map, filter active, and read lore", bindAction: "track quest" },
      { section: "vendor counter", actions: "buy item, sell loot, repair gear, and compare", bindAction: "buy item" },
      { section: "audio and video", actions: "graphics preset, fov slider, master volume, and keybinds", bindAction: "apply" },
    ],
    events: [
      { event: "the player presses pause", target: "pause overlay" },
      { event: "the player opens inventory", target: "gear loadout" },
      { event: "health drops below critical", target: "vitality bar" },
      { event: "a new mission starts", target: "objective tracker" },
      { event: "the player interacts with a vendor", target: "vendor counter" },
    ],
  },
  test: {
    names: [
      "Harbor Recon HUD", "Sanctum Title Screen", "Alchemist Satchel",
      "Warden Tactical Menu",
    ],
    pitches: [
      "an atmospheric 3D stealth interface",
      "a streamlined extraction shooter HUD and menu",
    ],
    widgets: [
      { name: "shield gauge", type: "segmented shield bar" },
      { name: "stealth eye", type: "visibility indicator" },
      { name: "waypoint pin", type: "3D objective marker" },
      { name: "battery meter", type: "tool charge bar" },
      { name: "threat ring", type: "directional danger arc" },
    ],
    menus: [
      { section: "mission select", actions: "deploy, briefing, squad gear, and abort", bindAction: "deploy" },
      { section: "crafting bench", actions: "craft mod, upgrade tier, pin recipe, and close", bindAction: "craft mod" },
      { section: "field codex", actions: "browse entries, search tags, mark read, and back", bindAction: "mark read" },
    ],
    events: [
      { event: "the player toggles the map", target: "waypoint pin" },
      { event: "the player enters the crafting bench", target: "crafting bench" },
      { event: "shield energy depletes", target: "shield gauge" },
    ],
  },
};

function buildHudFeature(kind, pool) {
  const isHud = kind === "combat_hud" || kind === "exploration_hud" || kind === "dialogue_overlay";
  const rules = [];

  if (isHud) {
    const wCount = int(3, 5);
    for (const w of shuffle(pool.widgets).slice(0, wCount)) {
      rules.push({
        title: ["t.widget", { widget_name: w.name }],
        then: [
          ["t_.kind", { widget_type: w.type }],
          ["t_.anchor", { anchor: pick(ANCHORS) }],
          ["t_.visibility", { visibility: pick(VISIBILITIES) }],
          ...(chance(0.7) ? [["t_.anim", { anim: pick(ANIMS) }]] : []),
        ],
      });
    }
    if (chance(0.8)) {
      const ev = pick(pool.events);
      rules.push({
        title: ["t.state", { ui_event: ev.event }],
        when: [["w.event", { ui_event: ev.event }]],
        then: [
          ["t_.open", { target: ev.target, transition: pick(TRANSITIONS) }],
          ["t_.feedback", { ui_sfx: pick(UI_SFX), target: ev.target }],
        ],
      });
    }
  } else {
    const mCount = int(2, 3);
    for (const m of shuffle(pool.menus).slice(0, mCount)) {
      rules.push({
        title: ["t.menu", { section_name: m.section }],
        then: [
          ["t_.panel", { layout: pick(LAYOUTS), anchor: pick(ANCHORS) }],
          ["t_.items", { actions: m.actions }],
          ["t_.bind", { action: m.bindAction, control: pick(CONTROLS) }],
        ],
      });
    }
    const ev = pick(pool.events);
    rules.push({
      title: ["t.state", { ui_event: ev.event }],
      when: [["w.event", { ui_event: ev.event }]],
      then: [
        ["t_.open", { target: ev.target, transition: pick(TRANSITIONS) }],
        ["t_.feedback", { ui_sfx: pick(UI_SFX), target: ev.target }],
      ],
    });
  }

  return {
    domain: kind,
    head: [
      ["h.feature", { name: pick(pool.names) }],
      ["h.pitch", { thing: pick(pool.pitches) }],
    ],
    bg: [
      ["g.style", { ui_style: pick(UI_STYLES) }],
      ["g.palette", { primary: pick(PRIMARIES), accent: pick(ACCENTS), surface: pick(SURFACES) }],
      ["g.font", { font_pair: pick(FONT_PAIRS) }],
      ["g.input", { input_mode: pick(INPUT_MODES) }],
    ],
    fixed: 0,
    rules,
  };
}

await runGherkinGenerator({
  title: "HUD & Menus Gherkin IR v4",
  repo: "yumon-games",
  defaultOut: "training-cache/gherkin-hud-menu",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature: buildHudFeature,
});
