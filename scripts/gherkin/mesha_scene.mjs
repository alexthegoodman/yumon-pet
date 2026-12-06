// Procedural Mesha Scene Gherkin generator (Scene + Progressive Parameter Overrides).
// Combines Mesha's SceneDef placement with progressive diff-only ObjectDef parameter/material
// overrides, validated against Mesha's resolveParams() and ruleViolations().
//
// Run from yumon-pet/:
//   node scripts/gherkin/mesha_scene.mjs --count 4000 --context 512 --out training-cache/gherkin-mesha-scene
//   node scripts/gherkin/mesha_scene.mjs --themes test --count 400 --context 512 --seed 99991 --out training-cache/gherkin-mesha-scene-test

import {
  browsableObjects,
  lookupObject,
  resolveParams,
  ruleViolations,
  MATERIAL_BY_ID,
  MATERIALS,
  STUDIO_PRESETS,
} from "./mesha_runtime.mjs";
import { runGherkinGenerator, rand, int, pick, chance, shuffle } from "./lib.mjs";

export const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A 3D scene of {thing}",
  "h.background": "Background:",
  "g.light": "the scene uses {light} lighting",
  "g.theme": "the {slot} finish is {material}",
  "t.place": "Scenario: Place the {item}",
  "t_.kind": "make it a {object}",
  "t_.preset": "make it a {object} using the {preset} preset",
  "t_.center": "place it at the center",
  "t_.on": "put it on the {side} of the {parent}",
  "t_.on1": "put it on the {side} of the {parent}, {align}",
  "t_.near": "put it {dir} the {parent}",
  "t_.near1": "put it {dir} the {parent}, {align}",
  "t_.far": "put it far {dir} the {parent}",
  "t_.far1": "put it far {dir} the {parent}, {align}",
  "t_.turn": "turn it {turn}",
  "t_.scale": "make it {size}",
  "t_.repeat": "repeat it {count} times {dir}, {spacing}",
  "t_.radial": "repeat it {count} times around the {parent}",
  "t_.param": "set {param} to {val}",
  "t_.enable": "enable {param}",
  "t_.disable": "disable {param}",
  "t_.finish": "use {material} for {region}",
};

// Clean singular display names for every browsable Mesha object id.
const OBJECT_NAMES = {
  "people.human": "person",
  "people.combat_armor": "armored trooper",
  "people.warden_garb": "warden",
  "furniture.office_chair": "office chair",
  "furniture.table": "table",
  "furniture.cabinet": "cabinet",
  "furniture.chair": "chair",
  "furniture.sofa": "sofa",
  "furniture.bed": "bed",
  "furniture.shelving": "bookshelf",
  "household.bottle": "bottle",
  "household.mug": "mug",
  "household.dish": "dish",
  "household.book": "book",
  "household.crate": "crate",
  "household.table_lamp": "table lamp",
  "household.coffee_maker": "coffee maker",
  "household.potted_plant": "potted plant",
  "architecture.dome_building": "dome building",
  "architecture.rust_dome": "rust dome",
  "architecture.house": "house",
  "architecture.ruin": "ruined wall",
  "architecture.cave_dwelling": "cave dwelling",
  "architecture.river_shrine": "river shrine",
  "architecture.hab_lodge": "hab lodge",
  "architecture.wasteland_depot": "wasteland depot",
  "architecture.arcane_emporium": "arcane emporium",
  "architecture.city_block": "city block",
  "architecture.window": "window",
  "architecture.door": "door",
  "architecture.facade": "facade",
  "architecture.fence": "fence",
  "architecture.stair": "staircase",
  "transport.street_car": "street car",
  "transport.wreck_car": "wrecked car",
  "transport.gunship": "gunship",
  "transport.container": "shipping container",
  "street.streetlight": "streetlight",
  "street.utility_pole": "utility pole",
  "street.barrel": "barrel",
  "street.barricade": "barricade",
  "street.wasteland_ground": "wasteland ground",
  "mechanical.gear": "gear",
  "mechanical.bolt": "bolt",
  "mechanical.pipe": "pipe",
  "equipment.coil_rifle": "coil rifle",
  "equipment.melee_weapon": "melee weapon",
  "nature.tree": "tree",
  "nature.conifer": "conifer",
  "nature.palm": "palm tree",
  "nature.fern": "fern",
  "nature.shrub": "shrub",
  "nature.grass": "grass patch",
  "nature.flowers": "flowers",
  "nature.rock": "rock",
  "nature.crystal_cluster": "crystal cluster",
  "creature.skywing": "skywing",
  "creature.behemoth": "behemoth",
};

const LIGHTS = STUDIO_PRESETS.map((p) => p.id);
const SIDES_TOP = ["top", "front", "left", "right"];
const DIRS = ["in front of", "behind", "left of", "right of"];
const ALIGNS = ["left", "right", "back", "front", "far left", "far right"];
const TURNS = ["slightly left", "left", "slightly right", "right", "around"];
const SIZES = ["tiny", "small", "large", "huge"];
const COUNTS = ["two", "three", "four", "five", "six"];
const REPEAT_DIRS = ["to the right", "to the left", "forward", "backward"];
const SPACINGS = ["touching", "close together", "apart", "far apart"];

const clean = (s) => s.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
const matLabel = (id) => clean(MATERIAL_BY_ID.get(id)?.label ?? id.replace(".", " "));

// Precompute allowed materials per material parameter using Mesha's family prefixes.
function allowedMaterials(param) {
  const specs = param.materials ?? [];
  const out = [];
  for (const m of MATERIALS) {
    if (specs.some((s) => m.id === s || m.id.startsWith(s + "."))) out.push(m);
  }
  return out.length ? out : MATERIALS;
}

// Snap a numeric param to a small discrete set of clean values so slots stay closed.
function discreteNumericValues(param, current) {
  const lo = typeof param.min === "number" ? param.min : 0.1;
  const hi = typeof param.max === "number" ? param.max : Math.max(lo * 4, 2);
  if (!(hi > lo)) return [];
  const raw = [
    lo,
    lo + (hi - lo) * 0.25,
    lo + (hi - lo) * 0.5,
    lo + (hi - lo) * 0.75,
    hi,
  ];
  const step = param.step ?? (hi - lo > 10 ? 1 : hi - lo > 2 ? 0.5 : 0.05);
  const decimals = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
  const uniq = [];
  for (const v of raw) {
    const snapped = Number((Math.round(v / step) * step).toFixed(decimals));
    if (snapped >= lo && snapped <= hi && Math.abs(snapped - Number(current)) > 1e-4) {
      const s = String(snapped);
      if (!uniq.includes(s)) uniq.push(s);
    }
  }
  return uniq;
}

// Build progressive diff-only parameter/material override steps for an object.
function buildOverrides(objDef, baseValues, themeMaterials, maxOverrides) {
  const resolvedBase = resolveParams(objDef, baseValues);
  const current = { ...resolvedBase };
  const featured = new Set(objDef.featured ?? []);
  const candidates = objDef.params.filter((p) => {
    if (p.type === "seed") return false;
    // Prefer featured params, include non-featured occasionally.
    return featured.has(p.id) || chance(0.2);
  });

  const steps = [];
  for (const p of shuffle(candidates)) {
    if (steps.length >= maxOverrides) break;
    const prev = current[p.id];
    let nextVal;
    let step = null;

    if (p.type === "bool") {
      nextVal = !prev;
      step = [nextVal ? "t_.enable" : "t_.disable", { param: clean(p.label) }];
    } else if (p.type === "enum" && p.options?.length > 1) {
      const alts = p.options.filter((o) => o !== prev);
      if (!alts.length) continue;
      const chosen = pick(alts);
      const idx = p.options.indexOf(chosen);
      const label = p.optionLabels?.[idx] ?? chosen;
      nextVal = chosen;
      step = ["t_.param", { param: clean(p.label), val: clean(label) }];
    } else if (p.type === "int") {
      const lo = typeof p.min === "number" ? p.min : 1;
      const hi = typeof p.max === "number" ? p.max : 6;
      const alts = [];
      for (let v = lo; v <= Math.min(hi, lo + 12); v++) {
        if (v !== prev) alts.push(v);
      }
      if (!alts.length) continue;
      nextVal = pick(alts);
      step = ["t_.param", { param: clean(p.label), val: String(nextVal) }];
    } else if (p.type === "number") {
      const alts = discreteNumericValues(p, prev);
      if (!alts.length) continue;
      const chosenStr = pick(alts);
      nextVal = Number(chosenStr);
      step = ["t_.param", { param: clean(p.label), val: chosenStr }];
    } else if (p.type === "material") {
      const allowed = allowedMaterials(p).filter((m) => m.id !== prev);
      if (!allowed.length) continue;
      // Prefer scene theme materials when compatible for cohesion.
      const themed = allowed.filter((m) => themeMaterials.includes(m.id));
      const chosen = themed.length && chance(0.65) ? pick(themed) : pick(allowed);
      nextVal = chosen.id;
      step = ["t_.finish", { material: matLabel(chosen.id), region: clean(p.label) }];
    }

    if (!step) continue;
    const trial = { ...current, [p.id]: nextVal };
    const validated = resolveParams(objDef, trial);
    if (ruleViolations(objDef, validated).length > 0) continue;
    Object.assign(current, validated);
    steps.push(step);
  }
  return steps;
}

// Scene archetypes: { title, pitch, lights, themes, anchors, satellites }
// Each placement spec: { id, label?, onParent?, repeat?, radial?, scale?, turn? }
const ARCHETYPES = {
  // --- Train archetypes (12) ---
  cafe_patio: {
    names: ["Sidewalk Cafe", "Espresso Patio", "Morning Bistro", "Corner Coffee Bar", "Sunlit Terrace"],
    pitches: ["an outdoor cafe table with espresso service", "a cozy bistro patio corner", "a sunlit coffee bar terrace"],
    lights: ["warm", "daylight", "studio"],
    palettes: [
      { primary: "wood.walnut", accent: "metal.brass" },
      { primary: "wood.oak", accent: "paint.sage" },
      { primary: "paint.black", accent: "metal.copper" },
    ],
    anchors: [{ id: "furniture.table", label: "cafe table" }],
    satellites: [
      { id: "household.coffee_maker", label: "espresso machine", onParent: true },
      { id: "household.mug", label: "coffee cup", onParent: true, repeat: true },
      { id: "household.dish", label: "pastry plate", onParent: true },
      { id: "household.bottle", label: "syrup bottle", onParent: true },
      { id: "furniture.chair", label: "cafe chair", nearParent: true, repeat: true, turn: true },
      { id: "household.potted_plant", label: "patio planter", nearParent: true },
      { id: "architecture.fence", label: "patio railing", farParent: true },
    ],
  },
  living_room: {
    names: ["Evening Lounge", "Quiet Living Room", "Mid-Century Den", "Reading Parlor", "Warm Sitting Room"],
    pitches: ["a furnished living room lounge", "a mid-century sitting room", "a cozy reading parlor"],
    lights: ["warm", "studio", "night"],
    palettes: [
      { primary: "wood.walnut", accent: "fabric.olive" },
      { primary: "wood.oak", accent: "fabric.oatmeal" },
      { primary: "wood.teak", accent: "leather.cognac" },
    ],
    anchors: [
      { id: "furniture.sofa", label: "main sofa" },
      { id: "furniture.table", label: "coffee table", nearParent: true, dir: "in front of" },
    ],
    satellites: [
      { id: "household.table_lamp", label: "reading lamp", onParent: true, parentLabel: "coffee table" },
      { id: "household.book", label: "stack of books", onParent: true, parentLabel: "coffee table" },
      { id: "household.mug", label: "tea mug", onParent: true, parentLabel: "coffee table" },
      { id: "furniture.chair", label: "accent chair", nearParent: true, turn: true },
      { id: "furniture.shelving", label: "bookcase", farParent: true },
      { id: "household.potted_plant", label: "corner plant", nearParent: true },
      { id: "furniture.cabinet", label: "sideboard", farParent: true },
    ],
  },
  study_office: {
    names: ["Architect Study", "Home Office", "Writer Desk", "Studio Workspace", "Late Night Desk"],
    pitches: ["a productive home office desk setup", "an architect study with bookshelves", "a quiet studio workspace"],
    lights: ["studio", "warm", "night"],
    palettes: [
      { primary: "wood.oak", accent: "metal.black" },
      { primary: "wood.walnut", accent: "metal.brass" },
      { primary: "paint.black", accent: "metal.steel" },
    ],
    anchors: [{ id: "furniture.table", label: "work desk" }],
    satellites: [
      { id: "furniture.office_chair", label: "desk chair", nearParent: true, turn: true },
      { id: "household.table_lamp", label: "desk lamp", onParent: true },
      { id: "household.book", label: "reference book", onParent: true },
      { id: "household.mug", label: "desk mug", onParent: true },
      { id: "furniture.shelving", label: "study shelves", nearParent: true },
      { id: "furniture.cabinet", label: "filing cabinet", nearParent: true },
      { id: "household.potted_plant", label: "desk plant", onParent: true },
    ],
  },
  bedroom: {
    names: ["Guest Bedroom", "Farmhouse Loft", "Minimalist Suite", "Attic Bedroom", "Morning Bedroom"],
    pitches: ["a calm furnished bedroom", "a farmhouse bedroom suite", "a minimalist sleeping loft"],
    lights: ["daylight", "warm", "studio"],
    palettes: [
      { primary: "wood.ash", accent: "fabric.oatmeal" },
      { primary: "wood.walnut", accent: "fabric.olive" },
      { primary: "paint.white", accent: "wood.oak" },
    ],
    anchors: [{ id: "furniture.bed", label: "main bed" }],
    satellites: [
      { id: "furniture.cabinet", label: "bedside nightstand", nearParent: true },
      { id: "household.table_lamp", label: "bedside lamp", nearParent: true },
      { id: "household.book", label: "bedside book", onParent: true },
      { id: "furniture.chair", label: "reading chair", nearParent: true, turn: true },
      { id: "household.potted_plant", label: "bedroom plant", nearParent: true },
      { id: "architecture.window", label: "bedroom window", farParent: true },
    ],
  },
  wasteland_checkpoint: {
    names: ["Highway Checkpoint", "Border Barricade", "Tollgate Ruins", "Scrapper Crossing", "Dusty Roadblock"],
    pitches: ["a fortified wasteland highway checkpoint", "an abandoned desert roadblock", "a scrapper container crossing"],
    lights: ["ashen", "toxic", "night"],
    palettes: [
      { primary: "metal.rust", accent: "paint.black" },
      { primary: "concrete.aged", accent: "metal.steel" },
      { primary: "metal.corrugated", accent: "glow.amber" },
    ],
    anchors: [
      { id: "street.wasteland_ground", label: "cracked highway" },
      { id: "transport.container", label: "checkpoint container", onParent: true, turn: true },
    ],
    satellites: [
      { id: "street.barricade", label: "road barrier", nearParent: true, repeat: true },
      { id: "street.barrel", label: "burn barrel", nearParent: true, repeat: true },
      { id: "transport.wreck_car", label: "wrecked car", farParent: true, turn: true },
      { id: "street.utility_pole", label: "leaning pole", farParent: true },
      { id: "street.streetlight", label: "flickering lamp", nearParent: true },
      { id: "household.crate", label: "supply crate", nearParent: true, repeat: true },
      { id: "nature.rock", label: "roadside boulder", farParent: true },
    ],
  },
  rust_sanctuary: {
    names: ["Rust Dome Outpost", "Reactor Yard", "Sanctuary Gate", "Signal Citadel", "Scavenger Yard"],
    pitches: ["a rusting dome outpost in the wasteland", "a scavenger depot beside a signal dome", "an irradiated reactor courtyard"],
    lights: ["ashen", "toxic", "night"],
    palettes: [
      { primary: "metal.rust", accent: "glow.green" },
      { primary: "metal.corrugated", accent: "glow.red" },
      { primary: "concrete.aged", accent: "metal.black" },
    ],
    anchors: [
      { id: "architecture.rust_dome", label: "central dome" },
      { id: "architecture.wasteland_depot", label: "scavenger depot", farParent: true, turn: true },
    ],
    satellites: [
      { id: "street.barrel", label: "fuel drum", nearParent: true, repeat: true },
      { id: "mechanical.pipe", label: "coolant pipe", nearParent: true },
      { id: "street.barricade", label: "perimeter wall", farParent: true },
      { id: "street.utility_pole", label: "power pole", farParent: true },
      { id: "nature.rock", label: "slag rock", farParent: true, repeat: true },
      { id: "nature.grass", label: "dry grass", nearParent: true, repeat: true },
    ],
  },
  forest_clearing: {
    names: ["Pine Clearing", "Woodland Camp", "Forest Glade", "Timber Hollow", "Mossy Trailhead"],
    pitches: ["a quiet forest clearing with camp supplies", "a pine woodland glade", "a mossy trailhead camp"],
    lights: ["daylight", "warm", "studio"],
    palettes: [
      { primary: "wood.oak", accent: "foliage.forest" },
      { primary: "wood.ash", accent: "stone.granite" },
      { primary: "wood.walnut", accent: "foliage.autumn" },
    ],
    anchors: [{ id: "nature.tree", label: "ancient oak" }],
    satellites: [
      { id: "nature.conifer", label: "tall pine", farParent: true, repeat: true },
      { id: "nature.rock", label: "mossy boulder", nearParent: true, repeat: true },
      { id: "nature.fern", label: "woodland fern", nearParent: true, radial: true },
      { id: "nature.shrub", label: "forest shrub", nearParent: true },
      { id: "nature.grass", label: "meadow tuft", nearParent: true, repeat: true },
      { id: "nature.flowers", label: "wildflowers", nearParent: true },
      { id: "household.crate", label: "camp crate", nearParent: true },
      { id: "furniture.chair", label: "camp stool", nearParent: true, turn: true },
    ],
  },
  coastal_palms: {
    names: ["Oasis Shrine", "Palm Cove", "Tropical Grove", "Sunlit Lagoon", "Riverbank Palms"],
    pitches: ["a palm grove beside a stone shrine", "a sunlit tropical oasis", "a riverbank palm clearing"],
    lights: ["daylight", "warm"],
    palettes: [
      { primary: "stone.sandstone", accent: "foliage.palm" },
      { primary: "wood.teak", accent: "glow.cyan" },
    ],
    anchors: [{ id: "architecture.river_shrine", label: "river shrine" }],
    satellites: [
      { id: "nature.palm", label: "palm tree", nearParent: true, repeat: true },
      { id: "nature.rock", label: "river stone", nearParent: true, repeat: true },
      { id: "nature.fern", label: "tropical fern", nearParent: true },
      { id: "nature.flowers", label: "oasis blooms", nearParent: true },
      { id: "nature.crystal_cluster", label: "water crystal", nearParent: true },
      { id: "people.warden_garb", label: "shrine warden", nearParent: true, turn: true },
    ],
  },
  city_street: {
    names: ["Downtown Corner", "Evening Avenue", "Old Main Street", "Suburban Block", "Crosswalk Plaza"],
    pitches: ["a city street corner with parked cars", "an evening urban avenue", "a quiet neighborhood block"],
    lights: ["daylight", "warm", "night"],
    palettes: [
      { primary: "concrete.aged", accent: "metal.black" },
      { primary: "brick.red", accent: "metal.steel" },
      { primary: "paint.navy", accent: "wood.oak" },
    ],
    anchors: [{ id: "architecture.city_block", label: "city block" }],
    satellites: [
      { id: "transport.street_car", label: "parked car", nearParent: true, turn: true },
      { id: "street.streetlight", label: "street lamp", nearParent: true, repeat: true },
      { id: "architecture.fence", label: "sidewalk railing", nearParent: true },
      { id: "nature.tree", label: "street tree", farParent: true },
      { id: "household.potted_plant", label: "stoop planter", nearParent: true },
      { id: "street.barrel", label: "curbside drum", nearParent: true },
      { id: "people.human", label: "pedestrian", nearParent: true, turn: true },
    ],
  },
  workshop_armory: {
    names: ["Tinkerer Bench", "Armory Bay", "Machinist Shop", "Field Workshop", "Gearwright Bench"],
    pitches: ["a mechanical workshop and armory bench", "a machinist workbench with gears and pipes", "a field equipment bay"],
    lights: ["studio", "warm", "night"],
    palettes: [
      { primary: "metal.steel", accent: "wood.oak" },
      { primary: "metal.black", accent: "glow.cyan" },
      { primary: "metal.brass", accent: "wood.walnut" },
    ],
    anchors: [{ id: "furniture.table", label: "workbench" }],
    satellites: [
      { id: "mechanical.gear", label: "machined gear", onParent: true, repeat: true },
      { id: "mechanical.bolt", label: "hex bolt", onParent: true },
      { id: "mechanical.pipe", label: "steam manifold", onParent: true },
      { id: "equipment.coil_rifle", label: "coil rifle", onParent: true },
      { id: "equipment.melee_weapon", label: "warden glaive", nearParent: true },
      { id: "household.crate", label: "parts crate", nearParent: true, repeat: true },
      { id: "furniture.shelving", label: "tool rack", nearParent: true },
      { id: "people.combat_armor", label: "armor stand", nearParent: true },
    ],
  },
  arcane_market: {
    names: ["Arcane Emporium", "Alchemist Stall", "Curio Shopfront", "Crystal Apothecary", "Lantern Bazaar"],
    pitches: ["an arcane curio shopfront with crystals", "an alchemist bazaar stall", "a mystical apothecary storefront"],
    lights: ["warm", "night", "studio"],
    palettes: [
      { primary: "wood.walnut", accent: "glow.amber" },
      { primary: "wood.ebony", accent: "glow.cyan" },
      { primary: "stone.slate", accent: "metal.brass" },
    ],
    anchors: [{ id: "architecture.arcane_emporium", label: "emporium shop" }],
    satellites: [
      { id: "furniture.table", label: "display table", nearParent: true },
      { id: "household.bottle", label: "elixir bottle", onParent: true, repeat: true },
      { id: "household.book", label: "spell tome", onParent: true },
      { id: "nature.crystal_cluster", label: "arcane crystal", nearParent: true },
      { id: "household.table_lamp", label: "shop lantern", onParent: true },
      { id: "people.warden_garb", label: "shopkeeper", nearParent: true, turn: true },
      { id: "household.crate", label: "merchant crate", nearParent: true },
    ],
  },
  expedition_beasts: {
    names: ["Frontier Camp", "Behemoth Crossing", "Skywing Perch", "Outlands Lodge", "Pack Beast Trail"],
    pitches: ["a frontier lodge with pack beasts", "an outlands expedition camp", "a skywing perch beside a hab lodge"],
    lights: ["ashen", "daylight", "warm"],
    palettes: [
      { primary: "wood.oak", accent: "metal.steel" },
      { primary: "stone.granite", accent: "glow.amber" },
    ],
    anchors: [{ id: "architecture.hab_lodge", label: "hab lodge" }],
    satellites: [
      { id: "creature.behemoth", label: "pack behemoth", nearParent: true, turn: true },
      { id: "creature.skywing", label: "perched skywing", farParent: true, turn: true },
      { id: "people.combat_armor", label: "scout trooper", nearParent: true, turn: true },
      { id: "household.crate", label: "expedition crate", nearParent: true, repeat: true },
      { id: "street.barrel", label: "water drum", nearParent: true },
      { id: "nature.rock", label: "trail rock", farParent: true },
      { id: "nature.conifer", label: "ridge pine", farParent: true },
    ],
  },

  // --- Held-out Test archetypes (4) ---
  cottage_garden: {
    names: ["Cottage Garden", "Countryside Porch", "Meadow Homestead", "Stone Cottage Yard"],
    pitches: ["a countryside cottage with a flower garden", "a stone cottage front yard"],
    lights: ["daylight", "warm"],
    palettes: [
      { primary: "wood.oak", accent: "foliage.forest" },
      { primary: "paint.white", accent: "wood.ash" },
    ],
    anchors: [{ id: "architecture.house", label: "country cottage" }],
    satellites: [
      { id: "architecture.fence", label: "garden fence", nearParent: true },
      { id: "nature.tree", label: "apple tree", farParent: true },
      { id: "nature.flowers", label: "flower bed", nearParent: true, repeat: true },
      { id: "nature.shrub", label: "garden hedge", nearParent: true },
      { id: "furniture.chair", label: "porch chair", nearParent: true, turn: true },
      { id: "furniture.table", label: "garden table", nearParent: true },
      { id: "household.potted_plant", label: "porch planter", nearParent: true },
    ],
  },
  cavern_shrine: {
    names: ["Crystal Cavern", "Deep Grotto", "Subterranean Shrine", "Hollow Sanctuary"],
    pitches: ["a subterranean cave dwelling with glowing crystals", "a quiet crystal grotto shrine"],
    lights: ["night", "toxic"],
    palettes: [
      { primary: "stone.slate", accent: "glow.cyan" },
      { primary: "stone.granite", accent: "glow.green" },
    ],
    anchors: [{ id: "architecture.cave_dwelling", label: "cave dwelling" }],
    satellites: [
      { id: "nature.crystal_cluster", label: "glowing crystal", nearParent: true, repeat: true },
      { id: "nature.rock", label: "cavern boulder", nearParent: true, repeat: true },
      { id: "nature.fern", label: "cave fern", nearParent: true },
      { id: "people.warden_garb", label: "cave warden", nearParent: true, turn: true },
      { id: "equipment.melee_weapon", label: "ritual staff", nearParent: true },
      { id: "household.bottle", label: "offering flask", nearParent: true },
    ],
  },
  hangar_bay: {
    names: ["Gunship Pad", "Orbital Hangar", "Dropship Bay", "Flight Deck"],
    pitches: ["a gunship landing pad with cargo containers", "a flight deck repair bay"],
    lights: ["studio", "night", "ashen"],
    palettes: [
      { primary: "metal.steel", accent: "glow.cyan" },
      { primary: "metal.black", accent: "glow.amber" },
    ],
    anchors: [{ id: "transport.gunship", label: "parked gunship" }],
    satellites: [
      { id: "transport.container", label: "cargo container", farParent: true, turn: true },
      { id: "street.barricade", label: "blast barrier", nearParent: true, repeat: true },
      { id: "mechanical.pipe", label: "fueling line", nearParent: true },
      { id: "household.crate", label: "ammo crate", nearParent: true, repeat: true },
      { id: "street.barrel", label: "coolant drum", nearParent: true },
      { id: "people.combat_armor", label: "flight trooper", nearParent: true, turn: true },
      { id: "equipment.coil_rifle", label: "deck rifle", nearParent: true },
    ],
  },
  civic_plaza: {
    names: ["Civic Rotunda", "Senate Forecourt", "Museum Plaza", "Capitol Square"],
    pitches: ["a grand civic dome plaza with steps and lamps", "a sunlit rotunda forecourt"],
    lights: ["daylight", "studio", "warm"],
    palettes: [
      { primary: "stone.marble", accent: "metal.brass" },
      { primary: "stone.sandstone", accent: "metal.black" },
    ],
    anchors: [{ id: "architecture.dome_building", label: "civic rotunda" }],
    satellites: [
      { id: "architecture.stair", label: "plaza steps", nearParent: true },
      { id: "street.streetlight", label: "plaza lamp", nearParent: true, repeat: true },
      { id: "architecture.fence", label: "plaza balustrade", farParent: true },
      { id: "nature.tree", label: "courtyard tree", farParent: true, repeat: true },
      { id: "furniture.chair", label: "plaza bench", nearParent: true, turn: true },
      { id: "people.human", label: "visitor", nearParent: true, turn: true },
    ],
  },
};

const POOLS = {
  train: Object.keys(ARCHETYPES).slice(0, 12),
  test: Object.keys(ARCHETYPES).slice(12),
};
const ALL_KINDS = [...POOLS.train, ...POOLS.test];

// Validate all archetype object IDs at startup so typos fail fast.
for (const [archName, arch] of Object.entries(ARCHETYPES)) {
  for (const spec of [...arch.anchors, ...arch.satellites]) {
    if (!lookupObject(spec.id)) throw new Error(`Archetype ${archName}: unknown object "${spec.id}"`);
  }
}

function buildSceneFeature(kind, allowedKinds) {
  // runGherkinGenerator cycles through `kinds`, so remap to allowedKinds when --themes test.
  const archKey = allowedKinds.includes(kind) ? kind : pick(allowedKinds);
  const arch = ARCHETYPES[archKey];

  const light = pick(arch.lights);
  const palette = pick(arch.palettes);
  const themeMaterials = [palette.primary, palette.accent].filter((id) => MATERIAL_BY_ID.has(id));

  const bg = [["g.light", { light }]];
  if (MATERIAL_BY_ID.has(palette.primary)) {
    bg.push(["g.theme", { slot: "primary", material: matLabel(palette.primary) }]);
  }
  if (MATERIAL_BY_ID.has(palette.accent) && chance(0.8)) {
    bg.push(["g.theme", { slot: "accent", material: matLabel(palette.accent) }]);
  }

  const usedItems = new Set();
  const anchorNames = [];
  const rules = [];

  const placeItem = (spec, isAnchor, anchorIndex) => {
    const objDef = lookupObject(spec.id);
    const objName = OBJECT_NAMES[spec.id] ?? clean(objDef.name);
    let itemLabel = spec.label ?? objName;
    if (usedItems.has(itemLabel)) itemLabel = `${itemLabel} ${usedItems.size + 1}`;
    usedItems.add(itemLabel);

    const presets = objDef.presets ?? [];
    const usePreset = presets.length > 0 && chance(0.55);
    const chosenPreset = usePreset ? pick(presets) : null;

    const then = [];
    if (chosenPreset) {
      then.push(["t_.preset", { object: objName, preset: clean(chosenPreset.name) }]);
    } else {
      then.push(["t_.kind", { object: objName }]);
    }

    // Placement: anchors sit at center (or relative to anchor 0); satellites reference anchors only
    // so shuffling satellites in renderFeature never breaks parent ordering.
    if (isAnchor && anchorIndex === 0) {
      then.push(["t_.center", {}]);
    } else {
      const parent =
        spec.parentLabel && anchorNames.includes(spec.parentLabel)
          ? spec.parentLabel
          : anchorNames[0];
      const dir = spec.dir ?? pick(DIRS);
      if (spec.onParent) {
        then.push(
          chance(0.5)
            ? ["t_.on1", { side: "top", parent, align: pick(ALIGNS) }]
            : ["t_.on", { side: "top", parent }]
        );
      } else if (spec.farParent) {
        then.push(
          chance(0.45)
            ? ["t_.far1", { dir, parent, align: pick(ALIGNS) }]
            : ["t_.far", { dir, parent }]
        );
      } else {
        then.push(
          chance(0.5)
            ? ["t_.near1", { dir, parent, align: pick(ALIGNS) }]
            : ["t_.near", { dir, parent }]
        );
      }
    }

    // Optional turn / scale
    if (spec.turn && chance(0.55)) {
      then.push(["t_.turn", { turn: pick(TURNS) }]);
    }
    if (chance(0.2)) {
      then.push(["t_.scale", { size: pick(SIZES) }]);
    }

    // Optional repeat
    if (spec.radial && chance(0.5)) {
      then.push(["t_.radial", { count: pick(COUNTS), parent: anchorNames[0] }]);
    } else if (spec.repeat && chance(0.45)) {
      then.push([
        "t_.repeat",
        { count: pick(COUNTS), dir: pick(REPEAT_DIRS), spacing: pick(SPACINGS) },
      ]);
    }

    // Progressive diff-only overrides (1-3 altered settings)
    const maxMut = isAnchor ? int(1, 3) : int(0, 2);
    const overrides = buildOverrides(objDef, chosenPreset?.values ?? {}, themeMaterials, maxMut);
    for (const ov of overrides) then.push(ov);

    if (isAnchor) anchorNames.push(itemLabel);
    rules.push({ title: ["t.place", { item: itemLabel }], then });
  };

  // Place anchors first (fixed), then 3-7 shuffled satellites.
  arch.anchors.forEach((a, idx) => placeItem(a, true, idx));
  const satCount = int(3, Math.min(7, arch.satellites.length));
  for (const s of shuffle(arch.satellites).slice(0, satCount)) {
    placeItem(s, false, -1);
  }

  return {
    domain: archKey,
    head: [
      ["h.feature", { name: pick(arch.names) }],
      ["h.pitch", { thing: pick(arch.pitches) }],
    ],
    bg,
    fixed: arch.anchors.length,
    rules,
  };
}

await runGherkinGenerator({
  title: "Mesha Scene Gherkin",
  repo: "mesha-vite",
  defaultOut: "training-cache/gherkin-mesha-scene",
  steps: STEPS,
  kinds: ALL_KINDS,
  pools: POOLS,
  buildFeature: buildSceneFeature,
});
