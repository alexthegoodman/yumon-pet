// Creative-app features for generate.mjs: drawing, photo, music, video, 3D, sprite, writing,
// slides and level editors. Each app has a document noun, a part noun (layer, track, clip,
// object, frame, chapter, slide) and capabilities (`caps`) that gate the recipes.
import { int, pick, chance, shuffle, two, cap, an, sc, maybe } from "./lib.mjs";

export const STEPS = {
  // Headers and user stories
  "h.c_files": "Feature: {Doc} files",
  "h.c_items": "Feature: {Item} panel",
  "h.c_tools": "Feature: {app} tools",
  "h.c_canvas": "Feature: Working on the {canvas}",
  "h.c_playback": "Feature: {Doc} playback",
  "h.c_share": "Feature: Share {docs}",
  "h.c_studio": "Feature: {app} editor",
  "h.c_want_files": "I want to save, open and export my {docs}",
  "h.c_so_files": "So that I never lose my work",
  "h.c_want_items": "I want to split my {doc} into {items}",
  "h.c_so_items": "So that I can change one part without touching the rest",
  "h.c_want_play": "I want to play back my {doc} while I edit it",
  "h.c_so_play": "So that I can check my changes right away",
  "h.c_want_share": "I want to share my {docs} with other people",
  "h.c_so_share": "So that we can work on them together",
  // Scenario titles
  "t.c_new": "Scenario: Create a new {doc}",
  "t.c_template": "Scenario: Start {a_doc} from a template",
  "t.c_recent": "Scenario: Open a recent {doc}",
  "t.c_save_as": "Scenario: Save a copy under a new name",
  "t.c_recover": "Scenario: Recover work after a crash",
  "t.c_export": "Scenario: Export {a_doc} as {format}",
  "t.c_close": "Scenario: Close {a_doc} with unsaved changes",
  "t.c_trash": "Scenario: Restore {a_doc} from the trash",
  "t.c_import": "Scenario: Import a file",
  "t.c_import_bad": "Scenario: Import an unsupported file",
  "t.c_add_item": "Scenario: Add {a_item}",
  "t.c_rename_item": "Scenario: Rename {a_item}",
  "t.c_delete_item": "Scenario: Delete {a_item}",
  "t.c_reorder": "Scenario: Reorder {items}",
  "t.c_hide": "Scenario: Hide {a_item}",
  "t.c_lock": "Scenario: A locked {item} cannot be changed",
  "t.c_dup_item": "Scenario: Duplicate {a_item}",
  "t.c_prop": "Scenario: Change the {prop_lc} of {a_item}",
  "t.c_tool": "Scenario: Pick the {tool_lc} tool",
  "t.c_tool_key": "Scenario: Switch tools with a shortcut",
  "t.c_tool_size": "Scenario: Change the {size_lc}",
  "t.c_draw": "Scenario: Draw on {a_item}",
  "t.c_color": "Scenario: Choose a color by its hex code",
  "t.c_zoom": "Scenario: Zoom in and out",
  "t.c_fit": "Scenario: Fit the {canvas} to the window",
  "t.c_snap": "Scenario: Snap to the grid",
  "t.c_undo": "Scenario: Undo several changes",
  "t.c_history": "Scenario: Jump back in the history",
  "t.c_paste": "Scenario: Copy and paste {a_item}",
  "t.c_crop": "Scenario: Crop the {canvas}",
  "t.c_flip": "Scenario: Flip {a_item}",
  "t.c_effect": "Scenario: Apply the {effect_lc} effect",
  "t.c_effect_cancel": "Scenario: Cancel an effect before applying it",
  "t.c_play": "Scenario: Play and pause the {doc}",
  "t.c_stop": "Scenario: Stop goes back to the start",
  "t.c_loop": "Scenario: Loop a section",
  "t.c_tempo": "Scenario: Change the tempo",
  "t.c_mute": "Scenario: Mute {a_item}",
  "t.c_solo": "Scenario: Solo {a_item}",
  "t.c_record": "Scenario: Record without microphone access",
  "t.c_split": "Scenario: Split {a_item} at the playhead",
  "t.c_transition": "Scenario: Add a transition between {items}",
  "t.c_share": "Scenario: Share {a_doc} with a friend",
  "t.c_comment": "Scenario: Leave a comment on the {canvas}",
  "t.c_words": "Scenario: Count the words in {a_item}",
  "t.c_present": "Scenario: Present the slides",
  "t.c_playtest": "Scenario: Playtest the level",
  // Context
  "g.c_app": "I have opened {app}",
  "g.c_open": "I have {a_doc} \"{name}\" open",
  "g.c_items": "the {doc} has the {items} {list}",
  "g.c_item": "the {doc} has {a_item} \"{item_name}\"",
  "g.c_item_prop": "the {item} \"{item_name}\" has {prop_lc} \"{value}\"",
  "g.c_locked": "the {item} \"{item_name}\" is locked",
  "g.c_selected": "the {item} \"{item_name}\" is selected",
  "g.c_tool": "the {tool_lc} tool is selected",
  "g.c_zoom": "the zoom level is {zoom}",
  "g.c_snap": "snap to grid is turned on",
  "g.c_changes": "I have made {n} changes",
  "g.c_recent": "I worked on the {doc} \"{name}\" yesterday",
  "g.c_crashed": "{app} closed unexpectedly while \"{name}\" had unsaved changes",
  "g.c_trash": "the {doc} \"{name}\" is in the trash",
  "g.c_playhead": "the playhead is at {time}",
  "g.c_tempo": "the tempo is {bpm} BPM",
  "g.c_mic": "microphone access is blocked",
  "g.c_size": "the {canvas} is {w} by {h}",
  "g.c_file": "I have a file named \"{file}\"",
  // Actions
  "w.c_menu": "I choose \"{item}\" from the \"{menu}\" menu",
  "w.c_size": "I set the size to {w} by {h}",
  "w.c_template": "I pick the \"{template}\" template",
  "w.c_name": "I name it \"{name}\"",
  "w.c_recent": "I open \"{name}\" from the recent files",
  "w.c_save_as": "I save it as \"{name}\"",
  "w.c_close": "I close the {doc}",
  "w.c_reopen": "I open {app} again",
  "w.c_add_item": "I add a new {item}",
  "w.c_rename": "I rename the {item} \"{item_name}\" to \"{new_name}\"",
  "w.c_delete": "I delete the {item} \"{item_name}\"",
  "w.c_drag": "I drag the {item} \"{item_name}\" above \"{other}\"",
  "w.c_eye": "I click the eye icon next to \"{item_name}\"",
  "w.c_select": "I select the {item} \"{item_name}\"",
  "w.c_dup": "I duplicate the {item} \"{item_name}\"",
  "w.c_set": "I set the {prop_lc} to \"{value}\"",
  "w.c_tool": "I click the {tool_lc} tool",
  "w.c_draw": "I draw a line across the {canvas}",
  "w.c_hex": "I enter \"{hex}\" in the color picker",
  "w.c_zoom_in": "I zoom in {n} times",
  "w.c_zoom_out": "I zoom out",
  "w.c_drag_near": "I drag the {item} \"{item_name}\" close to a grid line",
  "w.c_undo": "I undo {n} times",
  "w.c_history": "I click step {n} in the history panel",
  "w.c_crop": "I crop the {canvas} to {w} by {h}",
  "w.c_flip": "I flip the {item} \"{item_name}\" horizontally",
  "w.c_effect": "I choose the \"{effect}\" effect",
  "w.c_amount": "I set the amount to {amount}",
  "w.c_playhead": "I move the playhead to {time}",
  "w.c_loop": "I set a loop from {time} to {time2}",
  "w.c_tempo": "I change the tempo to {bpm} BPM",
  "w.c_toggle": "I click \"{button}\" on the {item} \"{item_name}\"",
  "w.c_transition": "I drag the \"{transition}\" transition between \"{item_name}\" and \"{other}\"",
  "w.c_share": "I share the {doc} with \"{email}\" as {access}",
  "w.c_comment": "I add the comment \"{text}\" on the {canvas}",
  "w.c_import": "I import the file \"{file}\"",
  "w.c_type": "I type {n} words in the {item} \"{item_name}\"",
  // Outcomes
  "t_.c_title": "the window title should be \"{name} - {app}\"",
  "t_.c_size": "the {canvas} should be {w} by {h}",
  "t_.c_saved": "the {doc} should be saved as \"{name}\"",
  "t_.c_open": "the {doc} \"{name}\" should be open",
  "t_.c_dirty": "the {doc} \"{name}\" should still have unsaved changes",
  "t_.c_items": "the {doc} should have {n} {items}",
  "t_.c_item": "I should see the {item} \"{item_name}\" in the {items} panel",
  "t_.c_no_item": "I should not see the {item} \"{item_name}\" in the {items} panel",
  "t_.c_order": "the {item} \"{item_name}\" should be above \"{other}\"",
  "t_.c_hidden": "the {item} \"{item_name}\" should be hidden on the {canvas}",
  "t_.c_unchanged": "the {item} \"{item_name}\" should not change",
  "t_.c_prop": "the {item} \"{item_name}\" should have {prop_lc} \"{value}\"",
  "t_.c_selected": "the {item} \"{item_name}\" should be selected",
  "t_.c_tool": "the {tool_lc} tool should be selected",
  "t_.c_stroke": "I should see a new line on the {item} \"{item_name}\"",
  "t_.c_color": "the current color should be \"{hex}\"",
  "t_.c_zoom": "the zoom level should be {zoom}",
  "t_.c_whole": "I should see the whole {canvas}",
  "t_.c_snapped": "the {item} \"{item_name}\" should line up with the grid",
  "t_.c_steps": "the history panel should list {n} steps",
  "t_.c_copy": "I should see the {item} \"{item_name} copy\" in the {items} panel",
  "t_.c_mirrored": "the {item} \"{item_name}\" should be mirrored",
  "t_.c_preview": "I should see a preview of the \"{effect}\" effect",
  "t_.c_applied": "the \"{effect}\" effect should be applied to the {item} \"{item_name}\"",
  "t_.c_playing": "the {doc} should be playing",
  "t_.c_stopped": "playback should stop",
  "t_.c_playhead": "the playhead should be at {time}",
  "t_.c_looping": "playback should repeat from {time} to {time2}",
  "t_.c_tempo": "the tempo should be {bpm} BPM",
  "t_.c_silent": "the {item} \"{item_name}\" should be silent",
  "t_.c_only": "only the {item} \"{item_name}\" should be heard",
  "t_.c_split": "I should see the {items} \"{item_name}\" and \"{item_name} 2\"",
  "t_.c_transition": "I should see a \"{transition}\" transition between \"{item_name}\" and \"{other}\"",
  "t_.c_access": "\"{email}\" should be listed as {access}",
  "t_.c_comment": "I should see the comment \"{text}\" on the {canvas}",
  "t_.c_asset": "I should see \"{file}\" in the assets panel",
  "t_.c_exported": "a file named \"{file}\" should be exported",
  "t_.c_words": "the word count should be {n}",
  "t_.c_fullscreen": "the slide \"{item_name}\" should fill the screen",
  "t_.c_test": "the level \"{name}\" should start in a test window",
};

// ---------------------------------------------------------------------------------------
// Apps. caps: draw (strokes on the canvas), color, crop, grid, effects, play (timeline
// playback), audio (mute/solo/tempo/record), video (transitions), words, present, playtest.
const APPS = [
  { app: "Sketchpad", doc: "drawing", docs: "drawings", canvas: "canvas", item: "layer", items: "layers", role: "illustrator",
    goal: "paint ideas quickly", benefit: "I can share finished art", names: ["Mountain sunset", "Cat portrait", "Logo ideas", "Forest map"],
    parts: ["Background", "Sketch", "Ink", "Colors", "Shading"], tools: [["Brush", "B"], ["Eraser", "E"], ["Fill", "G"], ["Lasso", "L"]],
    size: ["Brush size", ["4", "12", "32"]], prop: ["Opacity", ["100%", "60%", "25%"]], formats: ["PNG", "JPEG", "SVG"],
    effects: ["Blur", "Sharpen", "Grayscale"], templates: ["Poster", "Comic page", "Phone wallpaper"], file: ["reference.jpg", "notes.docx"],
    sizes: [["1920", "1080"], ["2480", "3508"], ["1080", "1080"]], caps: ["draw", "color", "crop", "grid", "effects"] },
  { app: "Lumen", doc: "photo", docs: "photos", canvas: "canvas", item: "layer", items: "layers", role: "photographer",
    goal: "touch up my photos", benefit: "they look their best", names: ["Beach trip", "Wedding portrait", "Product shot"],
    parts: ["Original", "Exposure fix", "Text overlay", "Vignette"], tools: [["Crop", "C"], ["Healing brush", "J"], ["Clone stamp", "S"], ["Text", "T"]],
    size: ["Brush size", ["8", "20", "64"]], prop: ["Opacity", ["100%", "75%", "40%"]], formats: ["JPEG", "PNG", "TIFF"],
    effects: ["Black and white", "Sepia", "Vignette", "Sharpen"], templates: ["Instagram post", "Passport photo", "Postcard"], file: ["holiday.jpg", "song.mp3"],
    sizes: [["4000", "3000"], ["1080", "1350"], ["1200", "800"]], caps: ["draw", "color", "crop", "effects"] },
  { app: "Beatlab", doc: "song", docs: "songs", canvas: "arrangement", item: "track", items: "tracks", role: "music producer",
    goal: "make songs", benefit: "I can release my music", names: ["Summer demo", "Lo-fi beat", "Theme song"],
    parts: ["Drums", "Bass", "Piano", "Vocals", "Strings"], tools: [["Pencil", "P"], ["Cut", "C"], ["Select", "V"]],
    prop: ["Volume", ["0 dB", "-6 dB", "-12 dB"]], formats: ["WAV", "MP3", "FLAC"],
    effects: ["Reverb", "Delay", "Compressor"], templates: ["Hip hop", "Ambient", "Rock band"], file: ["drum-loop.wav", "cover.psd"],
    caps: ["play", "audio", "effects"] },
  { app: "Cutline", doc: "video project", docs: "video projects", canvas: "timeline", item: "clip", items: "clips", role: "video editor",
    goal: "edit videos", benefit: "my audience sees a polished story", names: ["Travel vlog", "Product teaser", "Wedding highlights"],
    parts: ["Intro", "Interview", "B-roll", "Outro"], tools: [["Razor", "C"], ["Select", "V"], ["Slip", "Y"]],
    prop: ["Speed", ["1x", "2x", "0.5x"]], formats: ["MP4", "MOV", "GIF"],
    effects: ["Fade in", "Color boost", "Stabilize"], templates: ["YouTube intro", "Short vertical video", "Slideshow"], file: ["interview.mp4", "budget.xlsx"],
    sizes: [["1920", "1080"], ["1080", "1920"], ["3840", "2160"]], caps: ["play", "video", "effects"] },
  { app: "Polyforge", doc: "scene", docs: "scenes", canvas: "viewport", item: "object", items: "objects", role: "3D artist",
    goal: "build 3D models", benefit: "they are ready for games and prints", names: ["Living room", "Robot arm", "Chess set"],
    parts: ["Cube", "Sphere", "Lamp", "Camera", "Floor"], tools: [["Move", "G"], ["Rotate", "R"], ["Scale", "S"]],
    prop: ["Material", ["Wood", "Metal", "Glass"]], formats: ["GLB", "OBJ", "STL"],
    effects: ["Subdivide", "Smooth", "Mirror"], templates: ["Empty room", "Product turntable", "Low poly island"], file: ["chair.obj", "invoice.pdf"],
    caps: ["grid", "effects"] },
  { app: "Pixel Patch", doc: "sprite", docs: "sprites", canvas: "canvas", item: "frame", items: "frames", role: "game artist",
    goal: "draw animated sprites", benefit: "my game characters come alive", names: ["Hero walk", "Coin spin", "Slime idle"],
    parts: ["Frame 1", "Frame 2", "Frame 3", "Frame 4"], tools: [["Pencil", "P"], ["Eraser", "E"], ["Fill", "G"], ["Picker", "I"]],
    size: ["Pencil size", ["1", "2", "4"]], prop: ["Duration", ["100 ms", "150 ms", "200 ms"]], formats: ["PNG", "GIF"],
    effects: ["Outline", "Drop shadow"], templates: ["16 by 16 icon", "Character sheet", "Tile set"], file: ["palette.png", "song.wav"],
    sizes: [["16", "16"], ["32", "32"], ["64", "64"]], caps: ["draw", "color", "crop", "grid", "play", "effects"] },
  { app: "Inkwell", doc: "story", docs: "stories", canvas: "page", item: "chapter", items: "chapters", role: "novelist",
    goal: "write long stories", benefit: "my book stays organized", names: ["The lighthouse keeper", "Winter garden", "Night train"],
    parts: ["Prologue", "The storm", "Homecoming", "Epilogue"], prop: ["Status", ["Draft", "Revised", "Final"]], formats: ["PDF", "EPUB", "DOCX"],
    templates: ["Novel", "Screenplay", "Short story"], file: ["outline.txt", "photo.raw"], caps: ["words"] },
  { app: "Deckhand", doc: "presentation", docs: "presentations", canvas: "slide", item: "slide", items: "slides", role: "presenter",
    goal: "build clear slides", benefit: "my talks are easy to follow", names: ["Quarterly review", "Team kickoff", "Science fair"],
    parts: ["Title", "Agenda", "Results", "Questions"], tools: [["Text", "T"], ["Shape", "S"], ["Image", "I"]],
    prop: ["Transition", ["None", "Fade", "Push"]], formats: ["PDF", "PPTX", "PNG"],
    templates: ["Pitch deck", "Lesson plan", "Photo album"], file: ["chart.png", "setup.exe"], caps: ["grid", "present"] },
  { app: "Tilecraft", doc: "level", docs: "levels", canvas: "map", item: "layer", items: "layers", role: "level designer",
    goal: "build game levels", benefit: "players get fun maps to explore", names: ["Forest path", "Ice cave", "Boss arena"],
    parts: ["Ground", "Walls", "Decor", "Collision"], tools: [["Paint", "B"], ["Erase", "E"], ["Bucket", "G"], ["Spawn point", "P"]],
    prop: ["Opacity", ["100%", "50%", "20%"]], formats: ["JSON", "TMX", "PNG"],
    templates: ["Dungeon", "Side scroller", "Top down town"], file: ["tiles.png", "letter.doc"],
    sizes: [["64", "32"], ["128", "64"], ["40", "40"]], caps: ["draw", "grid", "playtest"] },
];
export const DOMAINS = APPS;
const has = (a, c) => a.caps.includes(c);
const EMAILS = ["mia@example.com", "jon@example.com", "lee@example.com"];
const COMMENTS = ["Can we make this brighter?", "Love this part", "Move this a bit to the left", "Is this the final version?"];
const COLORS = ["#ff6600", "#1e90ff", "#22aa55", "#333333", "#f5d742"];
const TRANSITIONS = ["Cross dissolve", "Dip to black", "Wipe"];
const quoteList = (xs) => xs.length === 1 ? `"${xs[0]}"` : `${xs.slice(0, -1).map((x) => `"${x}"`).join(", ")} and "${xs.at(-1)}"`;
const clock = (sec) => `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
const ext = (f) => f.split(".").pop().toUpperCase();
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-");

export function base(a) {
  const s = { app: a.app, doc: a.doc, docs: a.docs, Doc: cap(a.doc), a_doc: an(a.doc), canvas: a.canvas, item: a.item, items: a.items,
    Item: cap(a.item), a_item: an(a.item), role: a.role, a_role: an(a.role), goal: a.goal, benefit: a.benefit, name: pick(a.names) };
  if (a.prop) Object.assign(s, { prop_lc: a.prop[0].toLowerCase() });
  return s;
}
const nItems = (s, n) => ({ ...s, n, items: n === 1 ? s.item : s.items });
const part = (a) => pick(a.parts);
const pair = (a) => two(a.parts);
const prop = (s, a, value) => ({ ...s, prop_lc: a.prop[0].toLowerCase(), value });

// ---------------------------------------------------------------------------------------
// Recipes: (a, s) -> scenario or null when the app lacks the capability.
export const RECIPES = {
  c_new(a, s) {
    const n = pick(a.names.filter((x) => x !== s.name)) ?? s.name; const sz = a.sizes && pick(a.sizes);
    return sc(["t.c_new", s], [], [["w.c_menu", { item: "New", menu: "File" }], ...(sz ? [["w.c_size", { w: sz[0], h: sz[1] }]] : []),
      ["w.c_name", { name: n }], ["w.click_button", { button: "Create" }]],
      [["t_.c_title", { ...s, name: n }], ...(sz ? [["t_.c_size", { ...s, w: sz[0], h: sz[1] }]] : []), ...maybe(0.5, ["t_.c_items", nItems(s, 1)])]);
  },
  c_template(a, s) {
    const t = pick(a.templates);
    return sc(["t.c_template", s], [], [["w.c_menu", { item: "New from template", menu: "File" }], ["w.c_template", { template: t }], ["w.click_button", { button: "Create" }]],
      [["t_.c_title", { ...s, name: `Untitled ${a.doc}` }], ["t_.see", { text: t }]]);
  },
  c_recent(a, s) {
    return { ownCtx: true, ...sc(["t.c_recent", s], [["g.c_recent", s], ["g.c_app", s]], [["w.c_recent", s]],
      [["t_.c_open", s], ...maybe(0.5, ["t_.c_title", s])]) };
  },
  c_save_as(a, s) {
    const n = `${s.name} v2`;
    return sc(["t.c_save_as", s], [["g.c_open", s], ...maybe(0.5, ["g.c_changes", { n: int(2, 9) }])],
      [["w.c_menu", { item: "Save as", menu: "File" }], ["w.c_save_as", { name: n }]],
      [["t_.c_saved", { ...s, name: n }], ...maybe(0.6, ["t_.c_title", { ...s, name: n }])]);
  },
  c_recover(a, s) {
    return { ownCtx: true, ...sc(["t.c_recover", s], [["g.c_crashed", s]], [["w.c_reopen", s]],
      [["t_.dialog", { text: "Restore unsaved work?" }]], [["w.click_button", { button: "Restore" }]],
      [["t_.c_open", s], ["t_.c_dirty", s]]) };
  },
  c_export(a, s) {
    const fmt = pick(a.formats);
    return sc(["t.c_export", { ...s, format: fmt }], [["g.c_open", s]], [["w.c_menu", { item: "Export", menu: "File" }], ["w.select", { label: "Format", value: fmt }],
      ["w.click_button", { button: "Export" }]], [["t_.c_exported", { file: `${slug(s.name)}.${fmt.toLowerCase()}` }], ...maybe(0.4, ["t_.message", { text: "Export finished" }])]);
  },
  c_close(a, s) {
    const save = chance(0.5);
    return sc(["t.c_close", s], [["g.c_open", s], ["g.c_changes", { n: int(1, 6) }]], [["w.c_close", s]],
      [["t_.dialog", { text: `Save changes to ${s.name}?` }]], [["w.click_button", { button: save ? "Save" : "Cancel" }]],
      save ? [["t_.c_saved", s]] : [["t_.c_open", s], ["t_.c_dirty", s]]);
  },
  c_trash(a, s) {
    return sc(["t.c_trash", s], [["g.c_trash", s]], [["w.c_menu", { item: "Trash", menu: "File" }], ["w.click_link", { link: s.name }], ["w.click_button", { button: "Restore" }]],
      [["t_.message", { text: `${cap(a.doc)} restored` }]], ...(chance(0.5) ? [[["w.c_recent", s]], [["t_.c_open", s]]] : []));
  },
  c_import(a, s) {
    const file = a.file[0];
    return sc(["t.c_import", s], [["g.c_open", s], ["g.c_file", { file }]], [["w.c_import", { file }]], [["t_.c_asset", { file }], ...maybe(0.3, ["t_.no_errors", s])]);
  },
  c_import_bad(a, s) {
    const file = a.file[1];
    return sc(["t.c_import_bad", s], [["g.c_open", s], ["g.c_file", { file }]], [["w.c_import", { file }]],
      [["t_.message", { text: `${a.app} cannot open ${ext(file)} files` }], ["t_.not_see", { text: file }]]);
  },
  c_add_item(a, s) {
    const n = int(1, a.parts.length - 1);
    return sc(["t.c_add_item", s], [["g.c_items", { ...nItems(s, n), list: quoteList(a.parts.slice(0, n)) }]], [["w.c_add_item", s]],
      [["t_.c_items", nItems(s, n + 1)], ["t_.c_item", { ...s, item_name: `${a.item === "frame" ? "Frame" : cap(a.item)} ${n + 1}` }],
        ...maybe(0.4, ["t_.c_selected", { ...s, item_name: `${a.item === "frame" ? "Frame" : cap(a.item)} ${n + 1}` }])]);
  },
  c_rename_item(a, s) {
    const p = part(a); const nu = pick(["Main", "Extra", "Final", "Rough"]) + " " + a.item;
    return sc(["t.c_rename_item", s], [["g.c_item", { ...s, item_name: p }]], [["w.c_rename", { ...s, item_name: p, new_name: nu }]],
      [["t_.c_item", { ...s, item_name: nu }], ...maybe(0.6, ["t_.c_no_item", { ...s, item_name: p }])]);
  },
  c_delete_item(a, s) {
    const [p, q] = pair(a);
    return sc(["t.c_delete_item", s], [["g.c_items", { ...s, list: quoteList([p, q]) }]], [["w.c_delete", { ...s, item_name: p }]],
      [["t_.c_no_item", { ...s, item_name: p }], ["t_.c_items", nItems(s, 1)]], ...(chance(0.4) ? [[["w.c_undo", { n: 1 }]], [["t_.c_item", { ...s, item_name: p }]]] : []));
  },
  c_reorder(a, s) {
    const [p, q] = pair(a);
    return sc(["t.c_reorder", s], [["g.c_items", { ...s, list: quoteList([q, p]) }]], [["w.c_drag", { ...s, item_name: p, other: q }]],
      [["t_.c_order", { ...s, item_name: p, other: q }]]);
  },
  c_hide(a, s) {
    if (!has(a, "draw") && !has(a, "grid")) return null;
    const p = part(a);
    return sc(["t.c_hide", s], [["g.c_item", { ...s, item_name: p }]], [["w.c_eye", { item_name: p }]],
      [["t_.c_hidden", { ...s, item_name: p }], ...maybe(0.5, ["t_.c_item", { ...s, item_name: p }])]);
  },
  c_lock(a, s) {
    if (!has(a, "draw")) return null;
    const p = part(a);
    return sc(["t.c_lock", s], [["g.c_item", { ...s, item_name: p }], ["g.c_locked", { ...s, item_name: p }], ["g.c_selected", { ...s, item_name: p }]],
      [["w.c_draw", s]], [["t_.c_unchanged", { ...s, item_name: p }], ...maybe(0.6, ["t_.message", { text: `The ${a.item} "${p}" is locked` }])]);
  },
  c_dup_item(a, s) {
    const p = part(a);
    return sc(["t.c_dup_item", s], [["g.c_item", { ...s, item_name: p }]], [["w.c_dup", { ...s, item_name: p }]],
      [["t_.c_copy", { ...s, item_name: p }], ...maybe(0.5, ["t_.c_item", { ...s, item_name: p }])]);
  },
  c_prop(a, s) {
    if (!a.prop) return null;
    const p = part(a); const [old, nu] = two(a.prop[1]);
    return sc(["t.c_prop", prop(s, a, nu)], [["g.c_item_prop", { ...prop(s, a, old), item_name: p }]],
      [["w.c_select", { ...s, item_name: p }], ["w.c_set", prop(s, a, nu)]], [["t_.c_prop", { ...prop(s, a, nu), item_name: p }]]);
  },
  c_tool(a, s) {
    if (!a.tools) return null;
    const [[t], [u]] = two(a.tools);
    return sc(["t.c_tool", { tool_lc: t.toLowerCase() }], [["g.c_tool", { tool_lc: u.toLowerCase() }]], [["w.c_tool", { tool_lc: t.toLowerCase() }]],
      [["t_.c_tool", { tool_lc: t.toLowerCase() }]], ...(has(a, "draw") && chance(0.4) ? [[["w.c_draw", s]], [["t_.c_steps", { n: 1 }]]] : []));
  },
  c_tool_key(a, s) {
    if (!a.tools) return null;
    const [[t, k], [u]] = two(a.tools);
    return sc(["t.c_tool_key", s], [["g.c_tool", { tool_lc: u.toLowerCase() }]], [["w.press", { key: k }]], [["t_.c_tool", { tool_lc: t.toLowerCase() }]]);
  },
  c_tool_size(a, s) {
    if (!a.size) return null;
    const [old, nu] = two(a.size[1]); const x = { prop_lc: a.size[0].toLowerCase(), size_lc: a.size[0].toLowerCase() };
    return sc(["t.c_tool_size", x], [["g.c_tool", { tool_lc: a.tools[0][0].toLowerCase() }]], [["w.c_set", { ...x, value: nu }]],
      [["t_.field_value", { label: a.size[0], value: nu }]]);
  },
  c_draw(a, s) {
    if (!has(a, "draw")) return null;
    const p = part(a);
    return sc(["t.c_draw", s], [["g.c_item", { ...s, item_name: p }], ["g.c_selected", { ...s, item_name: p }], ["g.c_tool", { tool_lc: a.tools[0][0].toLowerCase() }]],
      [["w.c_draw", s]], [["t_.c_stroke", { ...s, item_name: p }], ...maybe(0.5, ["t_.c_steps", { n: 1 }])]);
  },
  c_color(a, s) {
    if (!has(a, "color")) return null;
    const [old, nu] = two(COLORS);
    return sc(["t.c_color", s], [["g.c_tool", { tool_lc: a.tools[0][0].toLowerCase() }]], [["w.c_hex", { hex: nu }], ["w.press", { key: "Enter" }]],
      [["t_.c_color", { hex: nu }], ...maybe(0.3, ["t_.not_see", { text: old }])]);
  },
  c_zoom(a, s) {
    if (!has(a, "draw") && !has(a, "grid") && !has(a, "video")) return null;
    const n = int(1, 2);
    return sc(["t.c_zoom", s], [["g.c_zoom", { zoom: "100%" }]], [["w.c_zoom_in", { n }]], [["t_.c_zoom", { zoom: `${100 * 2 ** n}%` }]],
      [["w.c_zoom_out", s]], [["t_.c_zoom", { zoom: `${100 * 2 ** (n - 1)}%` }]]);
  },
  c_fit(a, s) {
    if (!has(a, "draw") && !has(a, "grid")) return null;
    return sc(["t.c_fit", s], [["g.c_zoom", { zoom: pick(["400%", "800%", "25%"]) }]], [["w.c_menu", { item: "Fit to window", menu: "View" }]],
      [["t_.c_whole", s]]);
  },
  c_snap(a, s) {
    if (!has(a, "grid")) return null;
    const p = part(a);
    return sc(["t.c_snap", s], [["g.c_item", { ...s, item_name: p }], ["g.c_snap", s]], [["w.c_drag_near", { ...s, item_name: p }]],
      [["t_.c_snapped", { ...s, item_name: p }]]);
  },
  c_undo(a, s) {
    const n = int(3, 8); const k = int(1, n - 1);
    return sc(["t.c_undo", s], [["g.c_changes", { n }]], [["w.c_undo", { n: k }]], [["t_.c_steps", { n: n - k }], ...maybe(0.5, ["t_.c_dirty", s])],
      ...(chance(0.4) ? [[["w.press", { key: "Ctrl+Shift+Z" }]], [["t_.c_steps", { n: n - k + 1 }]]] : []));
  },
  c_history(a, s) {
    const n = int(4, 9); const k = int(1, n - 1);
    return sc(["t.c_history", s], [["g.c_changes", { n }]], [["w.c_history", { n: k }]], [["t_.c_steps", { n: k }], ...maybe(0.4, ["t_.c_dirty", s])]);
  },
  c_paste(a, s) {
    if (a.item === "chapter") return null;
    const p = part(a);
    return sc(["t.c_paste", s], [["g.c_item", { ...s, item_name: p }], ["g.c_selected", { ...s, item_name: p }]],
      [["w.press", { key: "Ctrl+C" }], ["w.press", { key: "Ctrl+V" }]], [["t_.c_copy", { ...s, item_name: p }], ...maybe(0.4, ["t_.c_selected", { ...s, item_name: `${p} copy` }])]);
  },
  c_crop(a, s) {
    if (!has(a, "crop")) return null;
    const [w, h] = a.sizes[0]; const cw = String(Math.round(Number(w) / 2)); const ch = String(Math.round(Number(h) / 2));
    return sc(["t.c_crop", s], [["g.c_size", { ...s, w, h }]], [["w.c_crop", { ...s, w: cw, h: ch }]],
      [["t_.c_size", { ...s, w: cw, h: ch }], ...maybe(0.4, ["t_.c_steps", { n: 1 }])]);
  },
  c_flip(a, s) {
    if (has(a, "present") || (!has(a, "draw") && !has(a, "grid"))) return null;
    const p = part(a);
    return sc(["t.c_flip", s], [["g.c_item", { ...s, item_name: p }]], [["w.c_flip", { ...s, item_name: p }]], [["t_.c_mirrored", { ...s, item_name: p }]]);
  },
  c_effect(a, s) {
    if (!has(a, "effects")) return null;
    const e = pick(a.effects); const p = part(a); const amount = pick([10, 25, 50, 80]);
    return sc(["t.c_effect", { effect_lc: e.toLowerCase() }], [["g.c_item", { ...s, item_name: p }], ["g.c_selected", { ...s, item_name: p }]],
      [["w.c_effect", { effect: e }], ...maybe(0.6, ["w.c_amount", { amount }])], [["t_.c_preview", { effect: e }]],
      [["w.click_button", { button: "Apply" }]], [["t_.c_applied", { ...s, effect: e, item_name: p }]]);
  },
  c_effect_cancel(a, s) {
    if (!has(a, "effects")) return null;
    const e = pick(a.effects); const p = part(a);
    return sc(["t.c_effect_cancel", s], [["g.c_selected", { ...s, item_name: p }]], [["w.c_effect", { effect: e }], ["w.click_button", { button: "Cancel" }]],
      [["t_.c_unchanged", { ...s, item_name: p }], ...maybe(0.5, ["t_.dialog_closed", s])]);
  },
  c_play(a, s) {
    if (!has(a, "play")) return null;
    const t = clock(int(3, 90));
    return sc(["t.c_play", s], [["g.c_playhead", { time: "0:00" }]], [["w.press", { key: "Space" }]], [["t_.c_playing", s]],
      [["w.c_playhead", { time: t }], ["w.press", { key: "Space" }]], [["t_.c_stopped", s], ["t_.c_playhead", { time: t }]].slice(0, int(1, 2)));
  },
  c_stop(a, s) {
    if (!has(a, "play")) return null;
    return sc(["t.c_stop", s], [["g.c_playhead", { time: clock(int(10, 120)) }]], [["w.click_button", { button: "Play" }], ["w.click_button", { button: "Stop" }]],
      [["t_.c_stopped", s], ["t_.c_playhead", { time: "0:00" }]]);
  },
  c_loop(a, s) {
    if (!has(a, "play")) return null;
    const t = int(4, 60); const t2 = t + pick([4, 8, 16]);
    return sc(["t.c_loop", s], [], [["w.c_loop", { time: clock(t), time2: clock(t2) }], ["w.click_button", { button: "Play" }]],
      [["t_.c_looping", { time: clock(t), time2: clock(t2) }]]);
  },
  c_tempo(a, s) {
    if (!has(a, "audio")) return null;
    const [old, nu] = two([90, 100, 120, 128, 140]);
    return sc(["t.c_tempo", s], [["g.c_tempo", { bpm: old }]], [["w.c_tempo", { bpm: nu }]],
      [["t_.c_tempo", { bpm: nu }], ...maybe(0.4, ["t_.c_dirty", s])]);
  },
  c_mute(a, s) {
    if (!has(a, "audio") && !has(a, "video")) return null;
    const p = part(a);
    return sc(["t.c_mute", s], [["g.c_item", { ...s, item_name: p }]], [["w.c_toggle", { ...s, button: "Mute", item_name: p }], ["w.click_button", { button: "Play" }]],
      [["t_.c_silent", { ...s, item_name: p }]]);
  },
  c_solo(a, s) {
    if (!has(a, "audio")) return null;
    const [p, q] = pair(a);
    return sc(["t.c_solo", s], [["g.c_items", { ...s, list: quoteList([p, q]) }]], [["w.c_toggle", { ...s, button: "Solo", item_name: p }], ["w.click_button", { button: "Play" }]],
      [["t_.c_only", { ...s, item_name: p }], ...maybe(0.5, ["t_.c_silent", { ...s, item_name: q }])]);
  },
  c_record(a, s) {
    if (!has(a, "audio")) return null;
    return sc(["t.c_record", s], [["g.c_mic", s]], [["w.click_button", { button: "Record" }]],
      [["t_.message", { text: "Allow microphone access to record" }], ...maybe(0.5, ["t_.not_see", { text: "Recording" }])]);
  },
  c_split(a, s) {
    if (!has(a, "video") && !has(a, "audio")) return null;
    const p = part(a); const t = clock(int(2, 40));
    return sc(["t.c_split", s], [["g.c_item", { ...s, item_name: p }], ["g.c_playhead", { time: t }]], [["w.c_select", { ...s, item_name: p }], ["w.press", { key: "S" }]],
      [["t_.c_split", { ...s, item_name: p }]]);
  },
  c_transition(a, s) {
    if (!has(a, "video")) return null;
    const [p, q] = pair(a); const tr = pick(TRANSITIONS);
    return sc(["t.c_transition", s], [["g.c_items", { ...s, list: quoteList([p, q]) }]], [["w.c_transition", { transition: tr, item_name: p, other: q }]],
      [["t_.c_transition", { transition: tr, item_name: p, other: q }]]);
  },
  c_share(a, s) {
    const email = pick(EMAILS); const access = pick(["an editor", "a viewer", "a commenter"]);
    return sc(["t.c_share", s], [], [["w.click_button", { button: "Share" }], ["w.c_share", { ...s, email, access }]],
      [["t_.c_access", { email, access }], ...maybe(0.6, ["t_.email_sent", { email }])]);
  },
  c_comment(a, s) {
    const text = pick(COMMENTS);
    return sc(["t.c_comment", s], [], [["w.c_comment", { ...s, text }]], [["t_.c_comment", { ...s, text }]],
      ...(chance(0.4) ? [[["w.click_button", { button: "Resolve" }]], [["t_.not_see", { text }]]] : []));
  },
  c_words(a, s) {
    if (!has(a, "words")) return null;
    const p = part(a); const n = int(50, 900);
    return sc(["t.c_words", s], [["g.c_item", { ...s, item_name: p }]], [["w.c_type", { ...s, n, item_name: p }]], [["t_.c_words", { n }]]);
  },
  c_present(a, s) {
    if (!has(a, "present")) return null;
    const [p, q] = a.parts;
    return sc(["t.c_present", s], [["g.c_items", { ...s, list: quoteList(a.parts.slice(0, 3)) }]], [["w.click_button", { button: "Present" }]],
      [["t_.c_fullscreen", { item_name: p }]], [["w.press", { key: "Right arrow" }]], [["t_.c_fullscreen", { item_name: q }]]);
  },
  c_playtest(a, s) {
    if (!has(a, "playtest")) return null;
    return sc(["t.c_playtest", s], [["g.c_item", { ...s, item_name: "Ground" }]], [["w.click_button", { button: "Playtest" }]],
      [["t_.c_test", s]], ...(chance(0.5) ? [[["w.press", { key: "Escape" }]], [["t_.c_open", s]]] : []));
  },
};
const ALL = Object.keys(RECIPES);
const FILES = ["c_new", "c_template", "c_recent", "c_save_as", "c_recover", "c_export", "c_close", "c_trash", "c_import", "c_import_bad"];
const ITEMS = ["c_add_item", "c_rename_item", "c_delete_item", "c_reorder", "c_hide", "c_lock", "c_dup_item", "c_prop", "c_paste", "c_words"];
const TOOLS = ["c_tool", "c_tool_key", "c_tool_size", "c_draw", "c_color", "c_lock", "c_undo", "c_effect"];
const CANVAS = ["c_zoom", "c_fit", "c_snap", "c_undo", "c_history", "c_paste", "c_crop", "c_flip", "c_effect", "c_effect_cancel", "c_draw", "c_present", "c_playtest"];
const PLAYBACK = ["c_play", "c_stop", "c_loop", "c_tempo", "c_mute", "c_solo", "c_record", "c_split", "c_transition"];
const SHARE = ["c_share", "c_comment", "c_export", "c_save_as"];
// Context: the app is open (files) or a document is open (everything else). Recipes marked
// ownCtx (recent files, crash recovery) set up their own and rule out a Background.
const ctxOpen = (a, s) => [["g.c_open", s]];
const ctxApp = (a, s) => [["g.c_app", s]];
export const KINDS = {
  c_files: { w: 2, head: "h.c_files", recipes: FILES, more: ALL, ctx: ctxApp, story: ["h.as", "h.c_want_files", "h.c_so_files"] },
  c_items: { w: 2, head: "h.c_items", recipes: ITEMS, more: ALL, ctx: ctxOpen, story: ["h.as", "h.c_want_items", "h.c_so_items"] },
  c_tools: { w: 1, head: "h.c_tools", recipes: TOOLS, more: ALL, ctx: ctxOpen, needs: (a) => a.tools },
  c_canvas: { w: 1, head: "h.c_canvas", recipes: CANVAS, more: ALL, ctx: ctxOpen },
  c_playback: { w: 2, head: "h.c_playback", recipes: PLAYBACK, more: ALL, ctx: ctxOpen, needs: (a) => has(a, "play"), story: ["h.as", "h.c_want_play", "h.c_so_play"] },
  c_share: { w: 1, head: "h.c_share", recipes: SHARE, more: ALL, ctx: ctxOpen, story: ["h.as", "h.c_want_share", "h.c_so_share"] },
  c_studio: { w: 2, head: "h.c_studio", recipes: ALL, more: [], ctx: ctxOpen },
};
