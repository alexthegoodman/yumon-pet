// Game features for generate.mjs: menus, options, saves and achievements for every game, and
// genre recipes (platformer, RPG, farming, match-3, racing, tower defense, cards, online arena)
// gated by each game's `caps`. Games, places and characters are made up.
import { int, pick, chance, shuffle, two, cap, an, sc, maybe } from "./lib.mjs";

export const STEPS = {
  // Headers and user stories
  "h.g_menu": "Feature: Main menu",
  "h.g_pause": "Feature: Pause menu",
  "h.g_options": "Feature: Game options",
  "h.g_saves": "Feature: Save games",
  "h.g_achievements": "Feature: Achievements",
  "h.g_platform": "Feature: Platforming in {game}",
  "h.g_inventory": "Feature: Inventory",
  "h.g_shop": "Feature: Shop and crafting",
  "h.g_quests": "Feature: Quests",
  "h.g_puzzle": "Feature: {game} board",
  "h.g_race": "Feature: Racing",
  "h.g_towers": "Feature: Tower building",
  "h.g_cards": "Feature: Card battles",
  "h.g_lobby": "Feature: Multiplayer lobby",
  "h.as_player": "As a player",
  "h.g_want_options": "I want to change how the game looks, sounds and plays",
  "h.g_so_options": "So that the game feels right to me",
  "h.g_want_saves": "I want to save my progress",
  "h.g_so_saves": "So that I can carry on later",
  "h.g_want_lobby": "I want to play with my friends online",
  "h.g_so_lobby": "So that we can play together from anywhere",
  // Scenario titles
  "t.g_new_game": "Scenario: Start a new game",
  "t.g_continue": "Scenario: Continue from the last save",
  "t.g_no_save": "Scenario: Continue is disabled without a save",
  "t.g_quit": "Scenario: Quit the game",
  "t.g_pause": "Scenario: Pause the game",
  "t.g_resume": "Scenario: Resume the game",
  "t.g_to_menu": "Scenario: Return to the main menu",
  "t.g_volume": "Scenario: Turn down the {setting_lc}",
  "t.g_setting": "Scenario: Change the {setting_lc}",
  "t.g_remap": "Scenario: Change a key binding",
  "t.g_remap_taken": "Scenario: Bind a key that is already used",
  "t.g_defaults": "Scenario: Reset the options to defaults",
  "t.g_save": "Scenario: Save to an empty slot",
  "t.g_overwrite": "Scenario: Overwrite a save",
  "t.g_load": "Scenario: Load a saved game",
  "t.g_delete_save": "Scenario: Delete a save",
  "t.g_autosave": "Scenario: Autosave at a checkpoint",
  "t.g_unlock": "Scenario: Unlock the \"{achievement}\" achievement",
  "t.g_progress": "Scenario: Show progress toward an achievement",
  "t.g_move": "Scenario: Move {hero}",
  "t.g_jump": "Scenario: Jump over a gap",
  "t.g_collect": "Scenario: Collect {a_pickup}",
  "t.g_stomp": "Scenario: Defeat {a_enemy} by jumping on it",
  "t.g_hurt": "Scenario: Take damage from {a_enemy}",
  "t.g_game_over": "Scenario: Lose the last life",
  "t.g_respawn": "Scenario: Respawn at a checkpoint",
  "t.g_level_done": "Scenario: Finish a level",
  "t.g_powerup": "Scenario: A power-up wears off",
  "t.g_pickup": "Scenario: Pick up {a_thing}",
  "t.g_full": "Scenario: Pick up an item with a full inventory",
  "t.g_use": "Scenario: Use {a_thing}",
  "t.g_equip": "Scenario: Equip {a_thing}",
  "t.g_buy": "Scenario: Buy {a_thing}",
  "t.g_poor": "Scenario: Not enough {currency}",
  "t.g_sell": "Scenario: Sell {a_thing}",
  "t.g_craft": "Scenario: Craft {a_thing}",
  "t.g_craft_missing": "Scenario: Craft without the materials",
  "t.g_accept": "Scenario: Accept a quest",
  "t.g_turn_in": "Scenario: Turn in a finished quest",
  "t.g_level_up": "Scenario: Level up",
  "t.g_dialogue": "Scenario: Choose an answer in a conversation",
  "t.g_match": "Scenario: Match three {tiles}",
  "t.g_bad_swap": "Scenario: Swap tiles that do not match",
  "t.g_no_moves": "Scenario: Run out of moves",
  "t.g_lap": "Scenario: Complete a lap",
  "t.g_finish": "Scenario: Finish the race",
  "t.g_place": "Scenario: Build {a_tower}",
  "t.g_path": "Scenario: Cannot build on the path",
  "t.g_upgrade": "Scenario: Upgrade {a_tower}",
  "t.g_leak": "Scenario: An enemy reaches the base",
  "t.g_play_card": "Scenario: Play a card",
  "t.g_no_mana": "Scenario: Play a card without enough mana",
  "t.g_end_turn": "Scenario: End the turn",
  "t.g_lobby": "Scenario: Create a lobby",
  "t.g_join": "Scenario: Join a lobby with a code",
  "t.g_bad_code": "Scenario: Join with a wrong code",
  "t.g_full_lobby": "Scenario: Join a full lobby",
  "t.g_ready": "Scenario: Start the match when everyone is ready",
  "t.g_leaderboard": "Scenario: See my rank on the leaderboard",
  // Context
  "g.g_menu": "I am on the main menu",
  "g.g_playing": "I am playing {level}",
  "g.g_paused": "the game is paused",
  "g.g_no_saves": "there are no saved games",
  "g.g_slot": "save slot {n} holds a game at {level}",
  "g.g_counter": "my {counter} is {n}",
  "g.g_have": "I have {qty} {thing}",
  "g.g_inv_full": "my inventory is full",
  "g.g_near": "I am standing next to {target}",
  "g.g_option": "the {setting_lc} is set to \"{value}\"",
  "g.g_binding": "\"{action}\" is bound to \"{key}\"",
  "g.g_quest": "the quest \"{quest}\" is {state}",
  "g.g_powered": "I have the {power} power-up",
  "g.g_board": "the board has {tiles} at {cells}",
  "g.g_hand": "I have the card \"{card}\" in my hand",
  "g.g_lobby": "I am in a lobby with {n} players",
  "g.g_lap": "I am on lap {n} of {m}",
  "g.g_achievement": "I have {n} of the {m} {thing} needed for \"{achievement}\"",
  // Actions
  "w.g_select": "I select \"{item}\"",
  "w.g_press": "I press \"{key}\" to {action_lc}",
  "w.g_hold": "I hold \"{key}\" for {n} seconds",
  "w.g_slider": "I move the \"{setting}\" slider to {value}",
  "w.g_bind": "I bind \"{action}\" to \"{key}\"",
  "w.g_slot": "I choose save slot {n}",
  "w.g_touch": "I run into {target}",
  "w.g_jump_on": "I jump on {target}",
  "w.g_wait": "{n} seconds pass",
  "w.g_talk": "I talk to {npc}",
  "w.g_answer": "I answer \"{text}\"",
  "w.g_pick": "I pick up {a_thing}",
  "w.g_use": "I use {a_thing}",
  "w.g_buy": "I buy {a_thing} for {n} {currency}",
  "w.g_sell": "I sell {a_thing}",
  "w.g_craft": "I craft {a_thing}",
  "w.g_defeat": "I defeat {a_enemy}",
  "w.g_swap": "I swap the tile at {cell} with the tile at {cell2}",
  "w.g_cross": "I cross the finish line",
  "w.g_place": "I build {a_tower} at {cell}",
  "w.g_card": "I play the card \"{card}\"",
  "w.g_code": "I join the lobby with the code \"{code}\"",
  "w.g_ready": "all {n} players are ready",
  "w.g_reach": "{a_enemy} reaches the end of the path",
  // Outcomes
  "t_.g_screen": "I should see the {screen} screen",
  "t_.g_at": "I should be playing {level}",
  "t_.g_counter": "my {counter} should be {n}",
  "t_.g_moved": "{hero} should move {dir}",
  "t_.g_landed": "{hero} should land on the other side",
  "t_.g_gone": "the {target_one} should disappear",
  "t_.g_sound": "I should hear the \"{sound}\" sound",
  "t_.g_flash": "{hero} should flash for {n} seconds",
  "t_.g_respawn": "{hero} should appear at {place}",
  "t_.g_frozen": "the game should be frozen",
  "t_.g_running": "the game should be running",
  "t_.g_option": "the {setting_lc} should be \"{value}\"",
  "t_.g_binding": "\"{action}\" should be bound to \"{key}\"",
  "t_.g_slot": "save slot {n} should hold a game at {level}",
  "t_.g_slot_empty": "save slot {n} should be empty",
  "t_.g_have": "I should have {qty} {thing}",
  "t_.g_equipped": "the {thing} should be equipped",
  "t_.g_not_inv": "I should not see {a_thing} in my inventory",
  "t_.g_popup": "a popup should say \"{text}\"",
  "t_.g_quest": "the quest \"{quest}\" should be {state}",
  "t_.g_cleared": "the {tiles} should be cleared",
  "t_.g_swapped_back": "the tiles should swap back",
  "t_.g_stars": "I should get {n} stars",
  "t_.g_position": "I should finish in position {n}",
  "t_.g_tower": "I should see {a_tower} at {cell}",
  "t_.g_no_tower": "no tower should be built at {cell}",
  "t_.g_card": "the card \"{card}\" should be on the board",
  "t_.g_turn": "it should be my opponent's turn",
  "t_.g_lobby": "I should see {n} players in the lobby",
  "t_.g_code": "I should see a lobby code to share",
  "t_.g_rank": "I should see my name at rank {n}",
};

// ---------------------------------------------------------------------------------------
// Games. caps: platform, rpg (inventory, shop, crafting, quests), puzzle, race, towers,
// cards, online (lobby, leaderboard).
const GAMES = [
  { game: "Sky Hopper", hero: "the fox", goal: "jump through every level", benefit: "I can beat my best time", caps: ["platform"],
    levels: ["Green Hills", "Crystal Cave", "Cloud Castle"], pickup: ["coin", "coins"], enemies: ["slime", "bat", "spiky snail"],
    places: ["the old well", "the rope bridge", "the tower gate"], power: "star shield", binds: [["Jump", "Space"], ["Dash", "Shift"], ["Move left", "A"]],
    achievement: ["Coin Collector", "coins", 100, ["w.g_pick", { a_thing: "a coin" }]] },
  { game: "Neon Runner", hero: "the robot", goal: "escape the factory", benefit: "the city is safe", caps: ["platform", "online"],
    levels: ["Factory floor", "Rooftops", "Data core"], pickup: ["battery", "batteries"], enemies: ["drone", "laser turret", "spark bug"],
    places: ["the cargo lift", "the vent shaft", "the server room"], power: "magnet", binds: [["Jump", "Space"], ["Slide", "S"], ["Wall run", "Shift"]],
    achievement: ["Overcharged", "batteries", 50, ["w.g_pick", { a_thing: "a battery" }]] },
  { game: "Ember Quest", hero: "Kira", goal: "explore the kingdom", benefit: "I can find out what happened to the old king", caps: ["rpg"],
    levels: ["the Ashen Road", "Willow Village", "the Sunken Mine"], enemies: ["wolf", "skeleton", "cave troll"], currency: "gold",
    npcs: ["the blacksmith", "Old Maren", "the innkeeper"], quests: ["The Lost Ring", "Wolf Trouble", "The Sealed Gate"],
    consumables: ["health potion", "mana potion", "loaf of bread"], gear: ["iron sword", "oak shield", "leather boots"],
    loot: ["silver ring", "wolf pelt", "old map"], crafts: [["iron sword", "iron ore", 3], ["oak shield", "oak plank", 4]],
    places: ["the village well", "the mine entrance"], binds: [["Interact", "E"], ["Open inventory", "I"], ["Open map", "M"]],
    achievement: ["Monster Hunter", "wolves", 20, ["w.g_defeat", { a_enemy: "a wolf" }]], answers: ["I will help you", "Not today", "Tell me more"] },
  { game: "Harvest Hollow", hero: "the farmer", goal: "grow a thriving farm", benefit: "the town has fresh food", caps: ["rpg"],
    levels: ["the farm", "Pine Town", "the beach"], enemies: ["crow", "slug"], currency: "coins",
    npcs: ["Mayor Bell", "the fisherman", "Nana Rose"], quests: ["Fix the Bridge", "A Gift for Nana", "The Big Catch"],
    consumables: ["apple pie", "carrot", "cup of tea"], gear: ["copper hoe", "straw hat", "fishing rod"],
    loot: ["turnip seeds", "seashell", "pumpkin"], crafts: [["scarecrow", "wood", 5], ["fence", "wood", 2]],
    places: ["the farmhouse", "the town square"], binds: [["Use tool", "Left click"], ["Open inventory", "I"], ["Run", "Shift"]],
    achievement: ["Green Thumb", "crops", 200, ["w.g_pick", { a_thing: "a ripe pumpkin" }]], answers: ["Of course", "Maybe later", "What do you need?"] },
  { game: "Gem Cascade", goal: "clear every board", benefit: "I can unlock new worlds", caps: ["puzzle", "online"],
    levels: ["level 4", "level 12", "level 30"], tiles: ["red gem", "blue gem", "green gem", "purple gem"],
    binds: [["Hint", "H"], ["Shuffle", "R"]], achievement: ["Combo Master", "combos", 25, ["w.g_swap", { cell: "C3", cell2: "C4" }]] },
  { game: "Turbo Drift", hero: "my car", goal: "win every race", benefit: "I can unlock faster cars", caps: ["race", "online"],
    levels: ["Harbor Loop", "Desert Canyon", "Snow Pass"], binds: [["Boost", "Space"], ["Brake", "S"], ["Look back", "C"]],
    achievement: ["Speed Demon", "races", 10, ["w.g_cross", {}]] },
  { game: "Bastion Line", goal: "hold the wall against every wave", benefit: "the castle never falls", caps: ["towers"],
    levels: ["Riverside", "the Old Fort", "the Lava Fields"], currency: "gold", towers: [["archer tower", 50], ["cannon", 80], ["frost tower", 65]],
    enemies: ["goblin", "armored orc", "bat swarm"], binds: [["Start wave", "Space"], ["Sell tower", "X"], ["Speed up", "F"]],
    achievement: ["Unbreakable", "waves", 30, ["w.g_press", { key: "Space", action_lc: "start the last wave" }]] },
  { game: "Spellbound Duel", goal: "outsmart other players", benefit: "I climb the ranks", caps: ["cards", "online"],
    levels: ["a ranked match", "the practice arena"], cards: [["Fireball", 3], ["Healing Light", 2], ["Stone Golem", 5], ["Spark", 1]],
    binds: [["End turn", "Space"], ["Show hand", "Tab"]], achievement: ["Archmage", "wins", 50, ["w.g_card", { card: "Fireball" }]] },
  { game: "Star Raiders", hero: "my ship", goal: "battle other pilots", benefit: "I can top the leaderboard", caps: ["online"],
    levels: ["Orbit Station", "the Red Dunes", "the Ice Moon"], enemies: ["raider", "turret"], binds: [["Fire", "Left click"], ["Boost", "Shift"], ["Shield", "Q"]],
    achievement: ["Ace Pilot", "wins", 25, ["w.g_defeat", { a_enemy: "the last raider" }]] },
];
export const DOMAINS = GAMES;
const has = (g, c) => g.caps.includes(c);
const SETTINGS = [["Difficulty", ["Easy", "Normal", "Hard"]], ["Subtitles", ["On", "Off"]], ["Display mode", ["Fullscreen", "Windowed", "Borderless"]],
  ["Language", ["English", "Spanish", "Japanese"]], ["Colorblind mode", ["Off", "Protanopia", "Deuteranopia"]], ["Camera shake", ["On", "Off"]]];
const VOLUMES = ["Music volume", "Sound effects volume", "Voice volume"];
const PLAYERS = ["PixelPanda", "NovaFox", "Captain Byte", "Lumi"];
const cellName = () => `${"ABCDEFGH"[int(0, 7)]}${int(1, 8)}`;
const nextCell = (c) => `${c[0]}${Number(c[1]) === 8 ? 7 : Number(c[1]) + 1}`;
const code = () => Array.from({ length: 5 }, () => "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"[int(0, 31)]).join("");

export function base(g) {
  const level = pick(g.levels);
  const s = { game: g.game, level, goal: g.goal, benefit: g.benefit, hero: g.hero ?? "my character", Hero: cap(g.hero ?? "my character"),
    a_role: "a player", currency: g.currency ?? "coins" };
  if (g.pickup) Object.assign(s, { a_pickup: an(g.pickup[0]) });
  return s;
}
const COUNTABLE = { lives: "life", coins: "coin", batteries: "battery", "moves left": "move left" };
const counted = (name, n) => (COUNTABLE[name] ? { qty: n, thing: n === 1 ? COUNTABLE[name] : name } : { counter: name, n });
const cg = (name, n) => [COUNTABLE[name] ? "g.g_have" : "g.g_counter", counted(name, n)];
const ct = (name, n) => [COUNTABLE[name] ? "t_.g_have" : "t_.g_counter", counted(name, n)];
const enemy = (g) => pick(g.enemies);
const bind = (g) => pick(g.binds);

// ---------------------------------------------------------------------------------------
// Recipes: (g, s) -> scenario or null when the game lacks the capability.
export const RECIPES = {
  // Menus (every game)
  g_new_game(g, s) {
    return sc(["t.g_new_game", s], [["g.g_menu", s]], [["w.g_select", { item: "New game" }], ...maybe(0.5, ["w.g_select", { item: pick(["Easy", "Normal", "Hard"]) }])],
      [["t_.g_at", { level: g.levels[0] }], ...maybe(0.4, ["t_.g_running", s])]);
  },
  g_continue(g, s) {
    return sc(["t.g_continue", s], [["g.g_slot", { n: 1, level: s.level }], ["g.g_menu", s]], [["w.g_select", { item: "Continue" }]], [["t_.g_at", s]]);
  },
  g_no_save(g, s) {
    return sc(["t.g_no_save", s], [["g.g_no_saves", s], ["g.g_menu", s]], [["w.press", { key: "Down arrow" }]],
      [["t_.btn_disabled", { button: "Continue" }], ...maybe(0.5, ["t_.btn_enabled", { button: "New game" }])]);
  },
  g_quit(g, s) {
    const stay = chance(0.4);
    return sc(["t.g_quit", s], [["g.g_menu", s]], [["w.g_select", { item: "Quit" }]], [["t_.dialog", { text: "Quit to desktop?" }]],
      [[stay ? "w.cancel_dialog" : "w.confirm", s]], [stay ? ["t_.g_screen", { screen: "main menu" }] : ["t_.g_screen", { screen: "goodbye" }]]);
  },
  g_pause(g, s) {
    return sc(["t.g_pause", s], [["g.g_playing", s]], [["w.press", { key: "Escape" }]],
      [["t_.g_screen", { screen: "pause menu" }], ["t_.g_frozen", s]].slice(0, int(1, 2)));
  },
  g_resume(g, s) {
    return sc(["t.g_resume", s], [["g.g_playing", s], ["g.g_paused", s]], [[pick(["w.g_select", "w.press"]), { item: "Resume", key: "Escape" }]],
      [["t_.g_running", s], ...maybe(0.5, ["t_.not_see", { text: "Paused" }])]);
  },
  g_to_menu(g, s) {
    return sc(["t.g_to_menu", s], [["g.g_playing", s], ["g.g_paused", s]], [["w.g_select", { item: "Main menu" }]],
      [["t_.dialog", { text: "Unsaved progress will be lost" }]], [["w.confirm", s]], [["t_.g_screen", { screen: "main menu" }]]);
  },
  // Options
  g_volume(g, s) {
    const v = pick(VOLUMES); const x = { setting: v, setting_lc: v.toLowerCase() };
    const [old, nu] = two(["0", "25", "50", "80", "100"]);
    return sc(["t.g_volume", x], [["g.g_option", { ...x, value: old }]], [["w.g_select", { item: "Options" }], ["w.g_slider", { ...x, value: nu }]],
      [["t_.g_option", { ...x, value: nu }], ...maybe(0.4, ["t_.g_sound", { sound: "click" }])]);
  },
  g_setting(g, s) {
    const [name, vals] = pick(SETTINGS); const [old, nu] = two(vals); const x = { setting_lc: name.toLowerCase(), label: name, value: nu };
    return sc(["t.g_setting", x], [["g.g_option", { ...x, value: old }]], [["w.g_select", { item: "Options" }], ["w.select", x], ["w.click_button", { button: "Apply" }]],
      [["t_.g_option", x]]);
  },
  g_remap(g, s) {
    const [action, key] = bind(g); const nu = pick(["J", "K", "F", "Enter"].filter((k) => k !== key));
    return sc(["t.g_remap", s], [["g.g_binding", { action, key }]], [["w.g_select", { item: "Controls" }], ["w.g_bind", { action, key: nu }]],
      [["t_.g_binding", { action, key: nu }]]);
  },
  g_remap_taken(g, s) {
    if (g.binds.length < 2) return null;
    const [[a, ka], [b, kb]] = two(g.binds);
    return sc(["t.g_remap_taken", s], [["g.g_binding", { action: a, key: ka }], ["g.g_binding", { action: b, key: kb }]],
      [["w.g_select", { item: "Controls" }], ["w.g_bind", { action: a, key: kb }]],
      [["t_.dialog", { text: `${kb} is already used by ${b}` }]], [["w.confirm", s]],
      [["t_.g_binding", { action: a, key: kb }], ["t_.g_binding", { action: b, key: "nothing" }]].slice(0, int(1, 2)));
  },
  g_defaults(g, s) {
    const [name, vals] = pick(SETTINGS); const x = { setting_lc: name.toLowerCase() };
    return sc(["t.g_defaults", s], [["g.g_option", { ...x, value: vals.at(-1) }]], [["w.g_select", { item: "Options" }], ["w.click_button", { button: "Reset to defaults" }], ["w.confirm", s]],
      [["t_.g_option", { ...x, value: vals[0] === "Easy" ? "Normal" : vals[0] }]]);
  },
  // Saves
  g_save(g, s) {
    const n = int(1, 3);
    return sc(["t.g_save", s], [["g.g_playing", s], ["g.g_paused", s]], [["w.g_select", { item: "Save" }], ["w.g_slot", { n }]],
      [["t_.g_slot", { n, level: s.level }], ...maybe(0.5, ["t_.message", { text: "Game saved" }])]);
  },
  g_overwrite(g, s) {
    const n = int(1, 3); const [old] = g.levels.filter((l) => l !== s.level);
    return sc(["t.g_overwrite", s], [["g.g_slot", { n, level: old ?? s.level }], ["g.g_playing", s], ["g.g_paused", s]], [["w.g_select", { item: "Save" }], ["w.g_slot", { n }]],
      [["t_.dialog", { text: `Overwrite save slot ${n}?` }]], [["w.confirm", s]], [["t_.g_slot", { n, level: s.level }]]);
  },
  g_load(g, s) {
    const n = int(1, 3);
    return sc(["t.g_load", s], [["g.g_slot", { n, level: s.level }], ["g.g_menu", s]], [["w.g_select", { item: "Load game" }], ["w.g_slot", { n }]],
      [["t_.g_screen", { screen: "loading" }], ["t_.g_at", s]].slice(int(0, 1)));
  },
  g_delete_save(g, s) {
    const n = int(1, 3);
    return sc(["t.g_delete_save", s], [["g.g_slot", { n, level: s.level }], ["g.g_menu", s]], [["w.g_select", { item: "Load game" }], ["w.g_slot", { n }], ["w.click_button", { button: "Delete" }], ["w.confirm", s]],
      [["t_.g_slot_empty", { n }]]);
  },
  g_autosave(g, s) {
    if (!g.places) return null;
    const place = pick(g.places);
    return sc(["t.g_autosave", s], [["g.g_playing", s]], [["w.g_touch", { target: `the checkpoint at ${place}` }]],
      [["t_.see", { text: "Saving..." }], ...maybe(0.6, ["t_.g_slot", { n: "A", level: s.level }])]);
  },
  // Achievements
  g_unlock(g, s) {
    const [name, thing, m, step] = g.achievement;
    return sc(["t.g_unlock", { achievement: name }], [["g.g_achievement", { n: m - 1, m, thing, achievement: name }]], [step],
      [["t_.g_popup", { text: `Achievement unlocked: ${name}` }], ...maybe(0.4, ["t_.g_sound", { sound: "fanfare" }])]);
  },
  g_progress(g, s) {
    const [name, thing, m] = g.achievement; const n = int(1, m - 1);
    return sc(["t.g_progress", s], [["g.g_achievement", { n, m, thing, achievement: name }], ["g.g_menu", s]], [["w.g_select", { item: "Achievements" }]],
      [["t_.see", { text: `${name} ${n}/${m}` }]]);
  },
  // Platformer
  g_move(g, s) {
    if (!has(g, "platform")) return null;
    const [key, dir] = pick([["D", "right"], ["A", "left"], ["Right arrow", "right"], ["Left arrow", "left"]]);
    return sc(["t.g_move", s], [], [["w.g_hold", { key, n: int(2, 3) }]], [["t_.g_moved", { hero: s.hero, dir }]]);
  },
  g_jump(g, s) {
    if (!has(g, "platform")) return null;
    const jump = g.binds.find((b) => b[0] === "Jump");
    return sc(["t.g_jump", s], [["g.g_near", { target: "a gap" }]], [["w.g_press", { key: jump[1], action_lc: "jump" }]],
      [["t_.g_landed", s], ...maybe(0.4, ["t_.g_sound", { sound: "jump" }])]);
  },
  g_collect(g, s) {
    if (!g.pickup) return null;
    const n = int(0, 40); const [one] = g.pickup;
    return sc(["t.g_collect", s], [cg(g.pickup[1], n)], [["w.g_touch", { target: an(one) }]],
      [ct(g.pickup[1], n + 1), ["t_.g_gone", { target_one: one }], ...maybe(0.4, ["t_.g_sound", { sound: one }])].slice(0, int(2, 3)));
  },
  g_stomp(g, s) {
    if (!has(g, "platform")) return null;
    const e = enemy(g); const n = int(0, 50) * 10;
    return sc(["t.g_stomp", { a_enemy: an(e) }], [["g.g_near", { target: an(e) }], ...maybe(0.5, cg("score", n))],
      [["w.g_jump_on", { target: `the ${e}` }]], [["t_.g_gone", { target_one: e }], ct("score", n + 100)]);
  },
  g_hurt(g, s) {
    if (!has(g, "platform")) return null;
    const e = enemy(g); const hp = pick([3, 4, 5]);
    return sc(["t.g_hurt", { a_enemy: an(e) }], [cg("health", hp)], [["w.g_touch", { target: `the ${e}` }]],
      [ct("health", hp - 1), ...maybe(0.6, ["t_.g_flash", { hero: s.hero, n: 2 }])]);
  },
  g_game_over(g, s) {
    if (!has(g, "platform")) return null;
    return sc(["t.g_game_over", s], [cg("lives", 1), cg("health", 1)], [["w.g_touch", { target: "the spikes" }]],
      [ct("lives", 0), ["t_.g_screen", { screen: "game over" }]], ...(chance(0.5) ? [[["w.g_select", { item: "Try again" }]], [["t_.g_at", s]]] : []));
  },
  g_respawn(g, s) {
    if (!has(g, "platform")) return null;
    const place = pick(g.places); const lives = int(2, 4);
    return sc(["t.g_respawn", s], [cg("lives", lives), ["g.g_near", { target: "a deep pit" }]], [["w.g_touch", { target: `the checkpoint at ${place}` }], ["w.g_touch", { target: "the pit" }]],
      [["t_.g_respawn", { hero: s.hero, place }], ct("lives", lives - 1)]);
  },
  g_level_done(g, s) {
    if (!has(g, "platform")) return null;
    const i = g.levels.indexOf(s.level); const next = g.levels[i + 1];
    return sc(["t.g_level_done", s], [], [["w.g_touch", { target: "the goal flag" }]], [["t_.g_screen", { screen: "level complete" }], ...maybe(0.5, ["t_.g_stars", { n: int(1, 3) }])],
      ...(next ? [[["w.g_select", { item: "Next level" }]], [["t_.g_at", { level: next }]]] : []));
  },
  g_powerup(g, s) {
    if (!has(g, "platform")) return null;
    const n = pick([10, 15, 20]);
    return sc(["t.g_powerup", s], [["g.g_powered", { power: g.power }]], [["w.g_wait", { n }]], [["t_.not_see", { text: cap(g.power) }], ...maybe(0.5, ["t_.g_sound", { sound: "power down" }])]);
  },
  // RPG and farming
  g_pickup(g, s) {
    if (!has(g, "rpg")) return null;
    const t = pick(g.loot);
    return sc(["t.g_pickup", { a_thing: an(t) }], [["g.g_near", { target: an(t) }]], [["w.g_pick", { a_thing: `the ${t}` }]], [["t_.g_have", { qty: 1, thing: t }]]);
  },
  g_full(g, s) {
    if (!has(g, "rpg")) return null;
    const t = pick(g.loot);
    return sc(["t.g_full", s], [["g.g_inv_full", s], ["g.g_near", { target: an(t) }]], [["w.g_pick", { a_thing: `the ${t}` }]],
      [["t_.message", { text: "Your inventory is full" }], ["t_.g_not_inv", { a_thing: an(t) }]]);
  },
  g_use(g, s) {
    if (!has(g, "rpg")) return null;
    const t = pick(g.consumables); const q = int(1, 4); const hp = int(10, 60);
    return sc(["t.g_use", { a_thing: an(t) }], [["g.g_have", { qty: q, thing: q === 1 ? t : `${t}s` }], cg("health", hp)],
      [["w.g_use", { a_thing: an(t) }]], [ct("health", hp + 30), ["t_.g_have", { qty: q - 1, thing: q - 1 === 1 ? t : `${t}s` }]]);
  },
  g_equip(g, s) {
    if (!has(g, "rpg")) return null;
    const t = pick(g.gear);
    return sc(["t.g_equip", { a_thing: an(t) }], [["g.g_have", { qty: 1, thing: t }]], [["w.press", { key: "I" }], ["w.g_select", { item: cap(t) }], ["w.g_select", { item: "Equip" }]],
      [["t_.g_equipped", { thing: t }]]);
  },
  g_buy(g, s) {
    if (!has(g, "rpg")) return null;
    const t = pick(g.consumables); const price = pick([5, 10, 25]); const have = price + int(0, 90);
    return sc(["t.g_buy", { a_thing: an(t) }], [cg(g.currency, have), ["g.g_near", { target: pick(g.npcs) }]],
      [["w.g_buy", { a_thing: an(t), n: price, currency: g.currency }]], [ct(g.currency, have - price), ["t_.g_have", { qty: 1, thing: t }]]);
  },
  g_poor(g, s) {
    if (!has(g, "rpg")) return null;
    const t = pick(g.gear); const price = pick([120, 200, 350]);
    return sc(["t.g_poor", s], [cg(g.currency, int(0, price - 1))], [["w.g_buy", { a_thing: an(t), n: price, currency: g.currency }]],
      [["t_.message", { text: `You need more ${g.currency}` }], ["t_.g_not_inv", { a_thing: an(t) }]].slice(0, int(1, 2)));
  },
  g_sell(g, s) {
    if (!has(g, "rpg")) return null;
    const t = pick(g.loot); const have = int(0, 100); const price = pick([4, 12, 30]);
    return sc(["t.g_sell", { a_thing: an(t) }], [["g.g_have", { qty: 1, thing: t }], cg(g.currency, have)], [["w.g_talk", { npc: pick(g.npcs) }], ["w.g_sell", { a_thing: `the ${t}` }]],
      [ct(g.currency, have + price), ["t_.g_not_inv", { a_thing: an(t) }]]);
  },
  g_craft(g, s) {
    if (!has(g, "rpg")) return null;
    const [t, mat, n] = pick(g.crafts);
    return sc(["t.g_craft", { a_thing: an(t) }], [["g.g_have", { qty: n + int(0, 3), thing: mat }]], [["w.g_craft", { a_thing: an(t) }]],
      [["t_.g_have", { qty: 1, thing: t }], ...maybe(0.5, ["t_.g_sound", { sound: "craft" }])]);
  },
  g_craft_missing(g, s) {
    if (!has(g, "rpg")) return null;
    const [t, mat, n] = pick(g.crafts);
    return sc(["t.g_craft_missing", s], [["g.g_have", { qty: n - 1, thing: mat }]], [["w.g_craft", { a_thing: an(t) }]],
      [["t_.message", { text: `You need ${n} ${mat}` }], ["t_.g_have", { qty: n - 1, thing: mat }]].slice(0, int(1, 2)));
  },
  g_accept(g, s) {
    if (!has(g, "rpg")) return null;
    const q = pick(g.quests);
    return sc(["t.g_accept", s], [["g.g_quest", { quest: q, state: "not started" }], ["g.g_near", { target: pick(g.npcs) }]],
      [["w.press", { key: "E" }], ["w.g_select", { item: "Accept" }]], [["t_.g_quest", { quest: q, state: "active" }], ...maybe(0.5, ["t_.g_popup", { text: `New quest: ${q}` }])]);
  },
  g_turn_in(g, s) {
    if (!has(g, "rpg")) return null;
    const q = pick(g.quests); const npc = pick(g.npcs); const have = int(0, 80); const reward = pick([25, 50, 100]);
    return sc(["t.g_turn_in", s], [["g.g_quest", { quest: q, state: "ready to turn in" }], cg(g.currency, have)], [["w.g_talk", { npc }]],
      [["t_.g_quest", { quest: q, state: "complete" }], ct(g.currency, have + reward)]);
  },
  g_level_up(g, s) {
    if (!has(g, "rpg")) return null;
    const lvl = int(1, 9); const e = enemy(g);
    return sc(["t.g_level_up", s], [cg("level", lvl), cg("experience", 95)], [["w.g_defeat", { a_enemy: an(e) }]],
      [ct("level", lvl + 1), ["t_.g_popup", { text: "Level up!" }]].slice(0, int(1, 2)));
  },
  g_dialogue(g, s) {
    if (!has(g, "rpg")) return null;
    const npc = pick(g.npcs); const text = pick(g.answers); const q = pick(g.quests);
    return sc(["t.g_dialogue", s], [["g.g_near", { target: npc }]], [["w.g_talk", { npc }], ["w.g_answer", { text }]],
      text === g.answers[0] ? [["t_.g_quest", { quest: q, state: "active" }]] : [["t_.not_see", { text: `New quest: ${q}` }]]);
  },
  // Match-3
  g_match(g, s) {
    if (!has(g, "puzzle")) return null;
    const t = pick(g.tiles); const row = int(0, 6); const col = int(1, 5); const score = int(0, 90) * 10;
    const at = (r, c) => `${"ABCDEFGH"[r]}${c}`;
    return sc(["t.g_match", { tiles: `${t}s` }], [["g.g_board", { tiles: `${t}s`, cells: `${at(row, col)}, ${at(row, col + 1)} and ${at(row + 1, col + 2)}` }],
      ...maybe(0.6, cg("score", score))],
      [["w.g_swap", { cell: at(row + 1, col + 2), cell2: at(row, col + 2) }]], [["t_.g_cleared", { tiles: `${t}s` }], ct("score", score + 30)]);
  },
  g_bad_swap(g, s) {
    if (!has(g, "puzzle")) return null;
    const c = cellName(); const m = int(2, 20);
    return sc(["t.g_bad_swap", s], [cg("moves left", m)], [["w.g_swap", { cell: c, cell2: nextCell(c) }]],
      [["t_.g_swapped_back", s], ct("moves left", m)]);
  },
  g_no_moves(g, s) {
    if (!has(g, "puzzle")) return null;
    const c = cellName();
    return sc(["t.g_no_moves", s], [cg("moves left", 1)], [["w.g_swap", { cell: c, cell2: nextCell(c) }]],
      [["t_.g_screen", { screen: "out of moves" }], ...maybe(0.5, ["t_.btn_visible", { button: "Try again" }])]);
  },
  // Racing
  g_lap(g, s) {
    if (!has(g, "race")) return null;
    const m = pick([3, 5]); const n = int(1, m - 1);
    return sc(["t.g_lap", s], [["g.g_lap", { n, m }]], [["w.g_cross", s]], [["t_.see", { text: `Lap ${n + 1}/${m}` }], ...maybe(0.4, ["t_.g_sound", { sound: "lap bell" }])]);
  },
  g_finish(g, s) {
    if (!has(g, "race")) return null;
    const m = pick([3, 5]); const pos = int(1, 8);
    return sc(["t.g_finish", s], [["g.g_lap", { n: m, m }], cg("race position", pos)], [["w.g_cross", s]],
      [["t_.g_position", { n: pos }], ["t_.g_screen", { screen: "race results" }]]);
  },
  // Tower defense
  g_place(g, s) {
    if (!has(g, "towers")) return null;
    const [t, cost] = pick(g.towers); const gold = cost + int(0, 100); const c = cellName();
    return sc(["t.g_place", { a_tower: an(t) }], [cg("gold", gold)], [["w.g_place", { a_tower: an(t), cell: c }]],
      [["t_.g_tower", { a_tower: an(t), cell: c }], ct("gold", gold - cost)]);
  },
  g_path(g, s) {
    if (!has(g, "towers")) return null;
    const [t] = pick(g.towers); const c = cellName();
    return sc(["t.g_path", s], [cg("gold", 200)], [["w.g_place", { a_tower: an(t), cell: `${c} on the path` }]],
      [["t_.g_no_tower", { cell: c }], ct("gold", 200)]);
  },
  g_upgrade(g, s) {
    if (!has(g, "towers")) return null;
    const [t, cost] = pick(g.towers); const c = cellName(); const gold = cost * 2 + int(0, 50);
    return sc(["t.g_upgrade", { a_tower: an(t) }], [cg("gold", gold)], [["w.g_place", { a_tower: an(t), cell: c }], ["w.click_button", { button: "Upgrade" }]],
      [["t_.g_tower", { a_tower: `a level 2 ${t}`, cell: c }], ct("gold", gold - cost * 2)]);
  },
  g_leak(g, s) {
    if (!has(g, "towers")) return null;
    const lives = int(2, 20); const e = enemy(g);
    return sc(["t.g_leak", s], [cg("lives", lives)], [["w.g_reach", { a_enemy: an(e) }]],
      [ct("lives", lives - 1), ...maybe(0.5, ["t_.g_sound", { sound: "alarm" }])]);
  },
  // Cards
  g_play_card(g, s) {
    if (!has(g, "cards")) return null;
    const [c, cost] = pick(g.cards); const mana = cost + int(0, 4);
    return sc(["t.g_play_card", s], [["g.g_hand", { card: c }], cg("mana", mana)], [["w.g_card", { card: c }]],
      [["t_.g_card", { card: c }], ct("mana", mana - cost)]);
  },
  g_no_mana(g, s) {
    if (!has(g, "cards")) return null;
    const [c, cost] = pick(g.cards.filter((x) => x[1] > 1));
    return sc(["t.g_no_mana", s], [["g.g_hand", { card: c }], cg("mana", cost - 1)], [["w.g_card", { card: c }]],
      [["t_.message", { text: "Not enough mana" }], ct("mana", cost - 1)].slice(0, int(1, 2)));
  },
  g_end_turn(g, s) {
    if (!has(g, "cards")) return null;
    return sc(["t.g_end_turn", s], [], [["w.click_button", { button: "End turn" }]], [["t_.g_turn", s], ...maybe(0.5, ["t_.btn_disabled", { button: "End turn" }])]);
  },
  // Online
  g_lobby(g, s) {
    if (!has(g, "online")) return null;
    return sc(["t.g_lobby", s], [["g.g_menu", s]], [["w.g_select", { item: "Multiplayer" }], ["w.g_select", { item: "Create lobby" }]],
      [["t_.g_code", s], ...maybe(0.5, ["t_.g_lobby", { n: 1 }])]);
  },
  g_join(g, s) {
    if (!has(g, "online")) return null;
    const c = code(); const n = int(1, 3);
    return sc(["t.g_join", s], [["g.g_menu", s]], [["w.g_select", { item: "Multiplayer" }], ["w.g_code", { code: c }]], [["t_.g_lobby", { n: n + 1 }]]);
  },
  g_bad_code(g, s) {
    if (!has(g, "online")) return null;
    return sc(["t.g_bad_code", s], [["g.g_menu", s]], [["w.g_select", { item: "Multiplayer" }], ["w.g_code", { code: "ZZZZZ" }]],
      [["t_.message", { text: "No lobby found with that code" }]]);
  },
  g_full_lobby(g, s) {
    if (!has(g, "online")) return null;
    const max = pick([2, 4, 8]);
    return sc(["t.g_full_lobby", s], [["g.g_menu", s]], [["w.g_select", { item: "Multiplayer" }], ["w.g_code", { code: code() }]],
      [["t_.message", { text: `This lobby is full (${max}/${max})` }]]);
  },
  g_ready(g, s) {
    if (!has(g, "online")) return null;
    const n = pick([2, 4]);
    return sc(["t.g_ready", s], [["g.g_lobby", { n }]], [["w.g_ready", { n }]], [["t_.see", { text: "Match starting in 3" }], ["t_.g_at", s]].slice(int(0, 1)));
  },
  g_leaderboard(g, s) {
    if (!has(g, "online")) return null;
    const n = int(1, 50);
    return sc(["t.g_leaderboard", s], [cg("rank", n), ["g.g_menu", s]], [["w.g_select", { item: "Leaderboard" }]],
      [["t_.g_rank", { n }], ...maybe(0.4, ["t_.see", { text: pick(PLAYERS) }])]);
  },
};
const ALL = Object.keys(RECIPES);
const MENU = ["g_new_game", "g_continue", "g_no_save", "g_quit", "g_to_menu"];
const OPTIONS = ["g_volume", "g_setting", "g_remap", "g_remap_taken", "g_defaults"];
const SAVES = ["g_save", "g_overwrite", "g_load", "g_delete_save", "g_autosave", "g_continue", "g_no_save"];
const ACHIEVE = ["g_unlock", "g_progress"];
const PLATFORM = ["g_move", "g_jump", "g_collect", "g_stomp", "g_hurt", "g_game_over", "g_respawn", "g_level_done", "g_powerup", "g_autosave"];
const INVENTORY = ["g_pickup", "g_full", "g_use", "g_equip"];
const SHOP = ["g_buy", "g_poor", "g_sell", "g_craft", "g_craft_missing"];
const QUESTS = ["g_accept", "g_turn_in", "g_level_up", "g_dialogue"];
const PUZZLE = ["g_match", "g_bad_swap", "g_no_moves"];
const RACE = ["g_lap", "g_finish"];
const TOWERS = ["g_place", "g_path", "g_upgrade", "g_leak"];
const CARDS = ["g_play_card", "g_no_mana", "g_end_turn"];
const LOBBY = ["g_lobby", "g_join", "g_bad_code", "g_full_lobby", "g_ready", "g_leaderboard"];
// Context: menus and options start on the main menu inside each recipe; play kinds share
// "I am playing <level>".
const ctxNone = () => [];
const ctxPlaying = (g, s) => [["g.g_playing", s]];
const play = (caps) => (g) => caps.some((c) => has(g, c));
const INGAME = ["g_pause", "g_resume", "g_save", "g_overwrite", "g_unlock", ...OPTIONS];
const genre = [...PLATFORM, ...INVENTORY, ...SHOP, ...QUESTS, ...PUZZLE, ...RACE, ...TOWERS, ...CARDS];
export const KINDS = {
  g_menu: { w: 1, head: "h.g_menu", recipes: MENU, more: [...SAVES, ...OPTIONS, ...ACHIEVE, ...LOBBY], ctx: ctxNone, story: ["h.as_player", "h.want", "h.so"] },
  g_pause: { w: 1, head: "h.g_pause", recipes: ["g_pause", "g_resume", "g_to_menu", "g_save", "g_overwrite"], more: genre, ctx: ctxNone, story: ["h.as_player", "h.want", "h.so"] },
  g_options: { w: 1, head: "h.g_options", recipes: OPTIONS, more: MENU, ctx: ctxNone, story: ["h.as_player", "h.g_want_options", "h.g_so_options"] },
  g_saves: { w: 1, head: "h.g_saves", recipes: SAVES, more: MENU, ctx: ctxNone, story: ["h.as_player", "h.g_want_saves", "h.g_so_saves"] },
  g_achievements: { w: 1, head: "h.g_achievements", recipes: ACHIEVE, more: [...genre, ...SAVES], ctx: ctxNone, story: ["h.as_player", "h.want", "h.so"] },
  g_platform: { w: 2, head: "h.g_platform", recipes: PLATFORM, more: INGAME, ctx: ctxPlaying, needs: play(["platform"]), story: ["h.as_player", "h.want", "h.so"] },
  g_inventory: { w: 1, head: "h.g_inventory", recipes: INVENTORY, more: [...SHOP, ...QUESTS, ...INGAME], ctx: ctxPlaying, needs: play(["rpg"]), story: ["h.as_player", "h.want", "h.so"] },
  g_shop: { w: 1, head: "h.g_shop", recipes: SHOP, more: [...INVENTORY, ...QUESTS, ...INGAME], ctx: ctxPlaying, needs: play(["rpg"]), story: ["h.as_player", "h.want", "h.so"] },
  g_quests: { w: 1, head: "h.g_quests", recipes: QUESTS, more: [...INVENTORY, ...SHOP, ...INGAME], ctx: ctxPlaying, needs: play(["rpg"]), story: ["h.as_player", "h.want", "h.so"] },
  g_puzzle: { w: 1, head: "h.g_puzzle", recipes: PUZZLE, more: [...INGAME, "g_leaderboard"], ctx: ctxPlaying, needs: play(["puzzle"]), story: ["h.as_player", "h.want", "h.so"] },
  g_race: { w: 1, head: "h.g_race", recipes: RACE, more: [...INGAME, "g_to_menu", "g_leaderboard"], ctx: ctxPlaying, needs: play(["race"]), story: ["h.as_player", "h.want", "h.so"] },
  g_towers: { w: 1, head: "h.g_towers", recipes: TOWERS, more: [...INGAME, "g_to_menu"], ctx: ctxPlaying, needs: play(["towers"]), story: ["h.as_player", "h.want", "h.so"] },
  g_cards: { w: 1, head: "h.g_cards", recipes: CARDS, more: [...INGAME, "g_leaderboard"], ctx: ctxPlaying, needs: play(["cards"]), story: ["h.as_player", "h.want", "h.so"] },
  g_lobby: { w: 1, head: "h.g_lobby", recipes: LOBBY, more: MENU, ctx: ctxNone, needs: play(["online"]), story: ["h.as_player", "h.g_want_lobby", "h.g_so_lobby"] },
};
export const ALL_RECIPES = ALL;
