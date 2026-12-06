// Procedural Visual Map Plan Gherkin IR v4 (terrain settings, regions, POIs, routes).
//
// Run from yumon-pet/:
//   node scripts/gherkin/map_plan.mjs --count 4000 --context 512 --out training-cache/gherkin-map-plan
//   node scripts/gherkin/map_plan.mjs --themes test --count 400 --context 512 --seed 99991 --out training-cache/gherkin-map-plan-test

import { runGherkinGenerator, int, pick, chance, shuffle } from "./lib.mjs";

export const STEPS = {
  "h.feature": "Feature: {name}",
  "h.pitch": "A 3D map plan for {thing}",
  "h.background": "Background:",
  "g.biome": "the map uses a {biome} biome",
  "g.size": "the map spans a {scale} {layout} layout",
  "g.elevation": "terrain relief is {relief} with {slope} slopes",
  "g.water": "water level is {water_type}",
  "g.weather": "atmosphere is {weather} under {light} lighting",
  "g.ground": "the dominant ground surface is {surface}",
  "t.region": "Scenario: Define the {region} region",
  "t.poi": "Scenario: Place the {poi}",
  "t.route": "Scenario: Connect {from_reg} to {to_reg}",
  "t_.reg_kind": "set the region type to {region_type}",
  "t_.reg_pos": "place it in the {quadrant} sector",
  "t_.reg_elev": "set elevation to {elev}",
  "t_.reg_cover": "cover the ground with {cover}",
  "t_.reg_border": "border it with {barrier}",
  "t_.poi_kind": "make it a {poi_type} point of interest",
  "t_.poi_in": "locate it inside the {region}",
  "t_.poi_center": "position it at the heart of the {region}",
  "t_.poi_rel": "position it {dir} the {parent}",
  "t_.poi_vis": "mark it as {visibility}",
  "t_.poi_scene": "pair it with a {scene_archetype} scene",
  "t_.route_type": "link them with a {path_type}",
  "t_.route_gate": "gate passage with {gate}",
};

const KINDS = [
  "open_world",
  "dungeon_hub",
  "island_archipelago",
  "urban_district",
  "canyon_frontier",
  "mountain_pass",
  "ruined_citadel",
  "coastal_valley",
];

const BIOMES = [
  "temperate forest",
  "arid badlands",
  "alpine tundra",
  "volcanic ash",
  "coastal marsh",
  "overgrown ruins",
  "neon metro",
  "crystalline cavern",
];

const SCALES = ["compact", "medium", "broad", "expansive"];
const LAYOUTS = ["valley", "island", "basin", "plateau", "corridor", "ring", "archipelago", "grid"];
const RELIEFS = ["flat", "rolling", "terraced", "rugged", "mountainous", "sunken"];
const SLOPES = ["gentle", "moderate", "steep", "sheer"];
const WATER_TYPES = ["absent", "shallow river", "winding creek", "coastal sea", "flooded basin", "lava fissure"];
const WEATHERS = ["clear sky", "light mist", "rolling fog", "dust haze", "heavy rain", "falling ash", "snow flurries"];
const LIGHTS = ["daylight", "warm", "golden hour", "overcast", "night", "ashen", "toxic"];
const SURFACES = ["packed dirt", "mossy stone", "cracked asphalt", "coarse sand", "snow drift", "basalt slate", "cobblestone"];

const REGION_TYPES = ["safe hub", "wilderness", "hazard zone", "stronghold", "ancient ruins", "market district", "harbor", "boss territory"];
const QUADRANTS = ["center", "north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest"];
const ELEVS = ["sunken", "lowland", "midland", "highland", "ridge", "summit"];
const COVERS = ["dense trees", "sparse scrub", "stone rubble", "tall grass", "crystal veins", "cargo crates", "ash drifts", "shallow pools"];
const BARRIERS = ["cliff wall", "river bank", "broken wall", "dense treeline", "canyon rim", "security fence", "collapsed bridge"];

const POI_TYPES = ["landmark", "fast travel shrine", "boss arena", "vendor camp", "lookout tower", "puzzle altar", "spawn gate", "loot cache"];
const DIRS = ["north of", "south of", "east of", "west of", "above", "below"];
const VISIBILITIES = ["visible from afar", "hidden behind cover", "elevated focal point", "guarded entrance", "sheltered alcove"];
const SCENE_ARCHETYPES = [
  "cafe patio",
  "wasteland checkpoint",
  "rust sanctuary",
  "forest clearing",
  "coastal palms",
  "city street",
  "workshop armory",
  "arcane market",
  "cavern shrine",
  "hangar bay",
  "civic plaza",
];

const PATH_TYPES = ["dirt trail", "stone bridge", "narrow canyon pass", "zipline cable", "subterranean tunnel", "paved road", "wooden boardwalk"];
const GATES = ["open access", "locked gate", "enemy patrol", "environmental hazard", "puzzle switch", "key item"];

const POOLS = {
  train: {
    names: [
      "Ashen Reach", "Emerald Basin", "Ironwood Crossing", "Sunspire Coast",
      "Broken Aqueduct", "Rusthollow Valley", "Glimmer Cavern", "Sunken Foundry",
      "Stormwatch Ridge", "Whispering Pines", "Coppergate District", "Duskfall Flats",
      "Thornwall Keep", "Verdant Caldera", "Driftwood Harbor", "Cobalt Quarry",
    ],
    pitches: [
      "an open exploration zone with layered elevation",
      "a multi-region frontier map with guarded routes",
      "a vertical hub world built around central landmarks",
      "a contested territory linking safe camps and hazard zones",
      "a scenic coastal basin with ruins and lookout points",
    ],
    regions: [
      "ironwood grove", "south harbor", "sunken plaza", "ash ridge",
      "old quarry", "lantern market", "mossy hollow", "north watch",
      "copper yard", "cliffside terrace", "foggy marsh", "shrine courtyard",
      "outer barricade", "crystal trench", "windy plateau", "gatehouse",
    ],
    pois: [
      "watchtower", "waystone shrine", "supply depot", "broken monument",
      "forge camp", "docking pier", "signal mast", "altar stone",
      "tollgate", "guard post", "relic vault", "sunken fountain",
      "cliffside perch", "cargo crane", "bonfire rest", "observation deck",
    ],
  },
  test: {
    names: [
      "Silverpine Reach", "Cindervale", "Obsidian Firth", "Bramble Moor",
      "Starlight Mesa", "Tidewater Bastion", "Hollowspire", "Amber Crossing",
    ],
    pitches: [
      "a rugged frontier sector with elevated landmarks",
      "an interconnected island basin with guarded bridges",
      "a dense ruined district surrounding a central citadel",
    ],
    regions: [
      "amber thicket", "tidal flats", "basalt step", "silver wharf",
      "bramble trench", "mesa rim", "echo hall", "west bastion",
      "lantern wharf", "cinder pit", "frost terrace", "archive court",
    ],
    pois: [
      "beacon spire", "ferry dock", "armory bunker", "sundial plaza",
      "hermit camp", "stone obelisk", "radar dish", "sanctum door",
      "bridgehead", "warden post", "crystal cache", "bell tower",
    ],
  },
};

function buildMapFeature(kind, pool) {
  const name = pick(pool.names);
  const pitch = pick(pool.pitches);

  const bg = [
    ["g.biome", { biome: pick(BIOMES) }],
    ["g.size", { scale: pick(SCALES), layout: pick(LAYOUTS) }],
    ["g.elevation", { relief: pick(RELIEFS), slope: pick(SLOPES) }],
    ["g.water", { water_type: pick(WATER_TYPES) }],
    ["g.weather", { weather: pick(WEATHERS), light: pick(LIGHTS) }],
    ["g.ground", { surface: pick(SURFACES) }],
  ];

  const regCount = int(2, 4);
  const chosenRegs = shuffle(pool.regions).slice(0, regCount);
  const usedQuads = shuffle(QUADRANTS);
  const rules = [];

  // Fixed rules: define regions first so POIs and routes reference valid regions.
  chosenRegs.forEach((reg, idx) => {
    const then = [
      ["t_.reg_kind", { region_type: idx === 0 ? "safe hub" : pick(REGION_TYPES) }],
      ["t_.reg_pos", { quadrant: idx === 0 ? "center" : usedQuads[idx % usedQuads.length] }],
      ["t_.reg_elev", { elev: pick(ELEVS) }],
      ["t_.reg_cover", { cover: pick(COVERS) }],
    ];
    if (chance(0.7)) then.push(["t_.reg_border", { barrier: pick(BARRIERS) }]);
    rules.push({ title: ["t.region", { region: reg }], then });
  });

  // Fixed anchor POI in region 0 so relative POIs always have a valid parent.
  const poiCount = int(3, 5);
  const chosenPois = shuffle(pool.pois).slice(0, poiCount);
  const anchorPoi = chosenPois[0];

  rules.push({
    title: ["t.poi", { poi: anchorPoi }],
    then: [
      ["t_.poi_kind", { poi_type: pick(POI_TYPES) }],
      ["t_.poi_center", { region: chosenRegs[0] }],
      ["t_.poi_vis", { visibility: pick(VISIBILITIES) }],
      ...(chance(0.75) ? [["t_.poi_scene", { scene_archetype: pick(SCENE_ARCHETYPES) }]] : []),
    ],
  });

  const fixed = chosenRegs.length + 1;

  // Remaining POIs (shuffled)
  for (const poi of chosenPois.slice(1)) {
    const reg = pick(chosenRegs);
    const then = [
      ["t_.poi_kind", { poi_type: pick(POI_TYPES) }],
      ["t_.poi_in", { region: reg }],
      chance(0.55)
        ? ["t_.poi_rel", { dir: pick(DIRS), parent: anchorPoi }]
        : ["t_.poi_center", { region: reg }],
      ["t_.poi_vis", { visibility: pick(VISIBILITIES) }],
    ];
    if (chance(0.65)) then.push(["t_.poi_scene", { scene_archetype: pick(SCENE_ARCHETYPES) }]);
    rules.push({ title: ["t.poi", { poi }], then });
  }

  // Routes between regions (shuffled)
  for (let i = 0; i < chosenRegs.length - 1; i++) {
    const from_reg = chosenRegs[i];
    const to_reg = chosenRegs[i + 1];
    const then = [
      ["t_.route_type", { path_type: pick(PATH_TYPES) }],
      ["t_.route_gate", { gate: pick(GATES) }],
    ];
    rules.push({ title: ["t.route", { from_reg, to_reg }], then });
  }

  return {
    domain: kind,
    head: [
      ["h.feature", { name }],
      ["h.pitch", { thing: pitch }],
    ],
    bg,
    fixed,
    rules,
  };
}

await runGherkinGenerator({
  title: "Visual Map Plan Gherkin IR v4",
  repo: "yumon-games",
  defaultOut: "training-cache/gherkin-map-plan",
  steps: STEPS,
  kinds: KINDS,
  pools: POOLS,
  buildFeature: buildMapFeature,
});
