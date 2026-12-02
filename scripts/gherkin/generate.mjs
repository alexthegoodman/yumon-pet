// Procedural Gherkin: features built from a closed set of step templates (STEPS), a few
// domains (DOMAINS) and scenario recipes (UI forms, lists, toolbars, permissions, sign in,
// and CRUD API endpoints here; creative apps in creative.mjs; games in games.mjs). No tables,
// outlines, tags or doc strings: Feature, user story, optional Background, Scenarios,
// Given/When/Then/And. Writes the same units.jsonl format as prep.mjs for
// `cache_samples --kind pseudo-code`.
//
//   node scripts/gherkin/generate.mjs --out training-cache/gherkin-proc-1024 --count 12000
//
// Each feature gets a target length drawn uniformly from [--min-tokens, --context - 2] and
// takes scenarios (its kind's recipes, then the kind's `more` pool) until it reaches it.
// Outputs: units.jsonl ({repo, file, kind, domain, tokens, text}), preview.md, stats.json
// (template usage included; every template should be used).
import fs from "node:fs";
import path from "node:path";
import { seed, int, pick, chance, shuffle, two, cap, an, sc } from "./lib.mjs";
import * as creative from "./creative.mjs";
import * as games from "./games.mjs";
import { writeGrammar } from "./grammar.mjs";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1]]);
  return acc;
}, []));
const OUT = args.out ?? "training-cache/gherkin-proc";
const COUNT = Number(args.count ?? 12000);
const CONTEXT = Number(args.context ?? 1024);
const MIN_TOKENS = Number(args["min-tokens"] ?? 256);
const MAX_SCENARIOS = Number(args["max-scenarios"] ?? 24);
const SEED = Number(args.seed ?? 4815162342 % 2 ** 32);
const MODE = args.mode ?? "all"; // all | api | ui
const TOKENIZER = args.tokenizer ?? "yumon_bpe/tokenizer.json";
const HYPERFIELD = args.hyperfield ?? "../hyperfield/dist/index.js";

seed(SEED);

// ---------------------------------------------------------------------------------------
// Step templates. Keys are stable names; text is the line without its keyword. `{slot}`s are
// filled per scenario. Headers and scenario titles are templates too.
const STEPS = {
  // Feature headers and user stories
  "h.manage": "Feature: Manage {many}",
  "h.form": "Feature: {One} form",
  "h.list": "Feature: {One} list",
  "h.toolbar": "Feature: {One} toolbar",
  "h.editor": "Feature: {One} editor",
  "h.perm": "Feature: {One} permissions",
  "h.api": "Feature: {Many} API",
  "h.auth": "Feature: Sign in",
  "h.as": "As {a_role}",
  "h.as_api": "As an API client",
  "h.as_user": "As a registered user",
  "h.want": "I want to {goal}",
  "h.want_api": "I want to create, read, update and delete {many} over HTTP",
  "h.want_tb": "I want quick actions for my {many}",
  "h.want_auth": "I want to sign in to my account",
  "h.want_perm": "I want each role to see only the actions it is allowed to use",
  "h.so": "So that {benefit}",
  "h.so_api": "So that other systems can work with {many}",
  "h.so_auth": "So that only I can see my data",
  "h.so_perm": "So that nobody changes {many} by mistake",
  "h.background": "Background:",
  // Scenario titles
  "t.create": "Scenario: Create {a_one} with valid details",
  "t.create2": "Scenario: Add a new {one}",
  "t.required": "Scenario: {Label} is required",
  "t.invalid": "Scenario: Reject an invalid {label_lc}",
  "t.edit": "Scenario: Edit {a_one}",
  "t.cancel_form": "Scenario: Cancel the {one} form",
  "t.upload": "Scenario: Attach a file to {a_one}",
  "t.unsaved": "Scenario: Warn about unsaved changes",
  "t.unsaved_stay": "Scenario: Stay on the page with unsaved changes",
  "t.submit_disabled": "Scenario: Save is disabled until the form is valid",
  "t.search": "Scenario: Search {many}",
  "t.search_none": "Scenario: Search with no results",
  "t.filter": "Scenario: Filter {many} by {label_lc}",
  "t.sort": "Scenario: Sort {many} by {label_lc}",
  "t.paginate": "Scenario: Page through {many}",
  "t.empty": "Scenario: Show an empty list",
  "t.delete": "Scenario: Delete {a_one}",
  "t.delete_cancel": "Scenario: Cancel deleting {a_one}",
  "t.open": "Scenario: Open {a_one} from the list",
  "t.tb_save": "Scenario: Save from the toolbar",
  "t.tb_undo": "Scenario: Undo a change",
  "t.tb_redo": "Scenario: Redo a change",
  "t.tb_disabled": "Scenario: Toolbar actions need a selection",
  "t.tb_bulk": "Scenario: Delete several {many} at once",
  "t.tb_export": "Scenario: Export {many}",
  "t.tb_tooltip": "Scenario: Show a tooltip on a toolbar button",
  "t.tb_shortcut": "Scenario: Save with a keyboard shortcut",
  "t.tb_format": "Scenario: Format text from the toolbar",
  "t.tb_link": "Scenario: Insert a link",
  "t.tb_overflow": "Scenario: Toolbar overflow menu on a narrow window",
  "t.tb_archive": "Scenario: Archive {a_one}",
  "t.tb_duplicate": "Scenario: Duplicate {a_one}",
  "t.tb_refresh": "Scenario: Refresh the list",
  "t.perm_viewer": "Scenario: A viewer cannot change {many}",
  "t.perm_editor": "Scenario: An editor can change {many}",
  "t.perm_direct": "Scenario: A viewer cannot open the edit page directly",
  "t.login": "Scenario: Sign in with valid credentials",
  "t.login_wrong": "Scenario: Sign in with a wrong password",
  "t.login_empty": "Scenario: Sign in with empty fields",
  "t.logout": "Scenario: Sign out",
  "t.expired": "Scenario: Session expires",
  "t.redirect": "Scenario: Return to the requested page after signing in",
  "t.locked": "Scenario: Lock the account after too many attempts",
  "t.api_create": "Scenario: Create {a_one}",
  "t.api_create_missing": "Scenario: Create {a_one} without {a_label}",
  "t.api_create_invalid": "Scenario: Create {a_one} with an invalid {label_lc}",
  "t.api_duplicate": "Scenario: Create {a_one} with a duplicate {label_lc}",
  "t.api_get": "Scenario: Get {a_one} by id",
  "t.api_get_missing": "Scenario: Get {a_one} that does not exist",
  "t.api_list": "Scenario: List {many}",
  "t.api_page": "Scenario: List {many} one page at a time",
  "t.api_filter": "Scenario: Filter {many} by {label_lc}",
  "t.api_put": "Scenario: Replace {a_one}",
  "t.api_patch": "Scenario: Update one field of {a_one}",
  "t.api_delete": "Scenario: Delete {a_one}",
  "t.api_delete_missing": "Scenario: Delete {a_one} that does not exist",
  "t.api_unauth": "Scenario: Reject requests without a token",
  "t.api_forbidden": "Scenario: A viewer cannot delete {many}",
  // Context
  "g.logged_in": "I am logged in as {a_role}",
  "g.logged_in_viewer": "I am logged in as a viewer",
  "g.logged_in_editor": "I am logged in as an editor",
  "g.not_logged_in": "I am not logged in",
  "g.on_page": "I am on the {page} page",
  "g.on_new": "I am on the new {one} page",
  "g.on_signin": "I am on the sign in page",
  "g.n_exist": "there are {n} {many}",
  "g.none_exist": "there are no {many}",
  "g.exists": "{a_one} \"{name}\" exists",
  "g.exists_field": "{a_one} \"{name}\" exists with {label_lc} \"{value}\"",
  "g.editing": "I am editing the {one} \"{name}\"",
  "g.selected": "I have selected the {one} \"{name}\"",
  "g.none_selected": "no {many} are selected",
  "g.unsaved": "I have unsaved changes",
  "g.narrow": "the window is {n} pixels wide",
  "g.user": "a user \"{email}\" exists with password \"{password}\"",
  "g.failed_n": "I have entered a wrong password {n} times",
  "g.session_expired": "my session has expired",
  "g.api_running": "the API is running",
  "g.api_auth": "I am authenticated as {a_role}",
  "g.api_viewer": "I am authenticated as a viewer",
  "g.api_unauth": "I am not authenticated",
  "g.api_exists": "{a_one} exists with id {id}",
  "g.api_exists_field": "{a_one} exists with id {id} and \"{key}\" set to \"{value}\"",
  "g.api_missing": "no {one} exists with id {id}",
  "g.body_set": "the request body has \"{key}\" set to \"{value}\"",
  // Actions
  "w.go_page": "I go to the {page} page",
  "w.go_url": "I visit \"{url}\"",
  "w.click_button": "I click the \"{button}\" button",
  "w.click_link": "I click the \"{link}\" link",
  "w.open": "I open the {one} \"{name}\"",
  "w.fill": "I fill in \"{label}\" with \"{value}\"",
  "w.leave_empty": "I leave \"{label}\" empty",
  "w.clear": "I clear the \"{label}\" field",
  "w.select": "I select \"{value}\" from \"{label}\"",
  "w.check": "I check \"{label}\"",
  "w.uncheck": "I uncheck \"{label}\"",
  "w.date": "I choose the date \"{value}\" for \"{label}\"",
  "w.attach": "I attach the file \"{file}\" to \"{label}\"",
  "w.submit": "I submit the form",
  "w.search": "I search for \"{q}\"",
  "w.filter": "I filter by \"{label}\" \"{value}\"",
  "w.sort": "I sort by \"{label}\"",
  "w.sort_desc": "I sort by \"{label}\" in descending order",
  "w.page_n": "I go to page {n}",
  "w.next_page": "I click the \"Next\" button",
  "w.select_row": "I select the {one} \"{name}\"",
  "w.select_all": "I select all {many}",
  "w.confirm": "I confirm the dialog",
  "w.cancel_dialog": "I cancel the dialog",
  "w.leave_page": "I try to leave the page",
  "w.tb_click": "I click \"{button}\" in the toolbar",
  "w.tb_hover": "I hover over \"{button}\" in the toolbar",
  "w.tb_menu": "I open the toolbar overflow menu",
  "w.menu_choose": "I choose \"{item}\" from the menu",
  "w.press": "I press \"{key}\"",
  "w.change": "I change \"{label}\" to \"{value}\"",
  "w.type_editor": "I type \"{text}\" in the editor",
  "w.select_text": "I select the text \"{word}\"",
  "w.link_url": "I enter the link \"{url}\"",
  "w.signin_as": "I sign in as \"{email}\" with password \"{password}\"",
  "w.signin_empty": "I click the \"Sign in\" button without entering anything",
  "w.signout": "I click \"Sign out\" in the user menu",
  "w.reload": "I reload the page",
  "w.get": "I send a GET request to \"{path}\"",
  "w.post": "I send a POST request to \"{path}\"",
  "w.put": "I send a PUT request to \"{path}\"",
  "w.patch": "I send a PATCH request to \"{path}\"",
  "w.delete": "I send a DELETE request to \"{path}\"",
  // Outcomes
  "t_.on_page": "I should be on the {page} page",
  "t_.on_one": "I should be on the page for the {one} \"{name}\"",
  "t_.heading": "I should see the heading \"{text}\"",
  "t_.see": "I should see \"{text}\"",
  "t_.not_see": "I should not see \"{text}\"",
  "t_.message": "I should see the message \"{text}\"",
  "t_.field_error": "I should see the error \"{text}\" under \"{label}\"",
  "t_.no_errors": "I should not see any errors",
  "t_.highlighted": "the \"{label}\" field should be highlighted",
  "t_.field_value": "the \"{label}\" field should contain \"{value}\"",
  "t_.field_empty": "the \"{label}\" field should be empty",
  "t_.focus": "the \"{label}\" field should have focus",
  "t_.btn_disabled": "the \"{button}\" button should be disabled",
  "t_.btn_enabled": "the \"{button}\" button should be enabled",
  "t_.btn_hidden": "I should not see the \"{button}\" button",
  "t_.btn_visible": "I should see the \"{button}\" button",
  "t_.not_saved": "the {one} should not be saved",
  "t_.in_list": "I should see the {one} \"{name}\" in the list",
  "t_.not_in_list": "I should not see the {one} \"{name}\" in the list",
  "t_.n_in_list": "I should see {n} {many} in the list",
  "t_.first_in_list": "the first {one} in the list should be \"{name}\"",
  "t_.all_have": "every {one} in the list should have {label_lc} \"{value}\"",
  "t_.empty_state": "I should see \"No {many} yet\"",
  "t_.page_of": "I should see \"Page {n} of {m}\"",
  "t_.no_results": "I should see \"No {many} match your search\"",
  "t_.dialog": "I should see a dialog saying \"{text}\"",
  "t_.dialog_closed": "the dialog should be closed",
  "t_.file_listed": "I should see \"{file}\" in the attachments",
  "t_.tb_disabled": "\"{button}\" in the toolbar should be disabled",
  "t_.tb_enabled": "\"{button}\" in the toolbar should be enabled",
  "t_.tooltip": "I should see the tooltip \"{text}\"",
  "t_.in_menu": "I should see \"{item}\" in the menu",
  "t_.not_in_toolbar": "I should not see \"{item}\" in the toolbar",
  "t_.downloaded": "a file named \"{file}\" should be downloaded",
  "t_.bold": "the text \"{word}\" should be bold",
  "t_.italic": "the text \"{word}\" should be italic",
  "t_.underlined": "the text \"{word}\" should be underlined",
  "t_.linked": "the text \"{word}\" should link to \"{url}\"",
  "t_.status_badge": "the {one} \"{name}\" should be marked \"{value}\"",
  "t_.signed_in": "I should see \"Signed in as {email}\"",
  "t_.signed_out": "I should see the \"Sign in\" button",
  "t_.denied": "I should see \"You do not have permission to do that\"",
  "t_.status": "the response status should be {status}",
  "t_.body_field": "the response body should have \"{key}\" set to \"{value}\"",
  "t_.body_key": "the response body should contain \"{key}\"",
  "t_.body_list": "the response body should be a list of {n} {many}",
  "t_.body_error": "the response body should have the error \"{text}\"",
  "t_.body_total": "the response body should have \"total\" set to \"{n}\"",
  "t_.header_location": "the response header \"Location\" should start with \"{path}/\"",
  "t_.header_json": "the response header \"Content-Type\" should be \"application/json\"",
  "t_.store_field": "the {one} with id {id} should have \"{key}\" set to \"{value}\"",
  "t_.store_unchanged": "the {one} with id {id} should still have \"{key}\" set to \"{value}\"",
  "t_.store_gone": "no {one} should exist with id {id}",
  "t_.store_still": "{a_one} should still exist with id {id}",
  "t_.store_count": "there should be {n} {many}",
  // Navigation, settings, sign up and password reset
  "h.nav": "Feature: Navigation",
  "h.settings": "Feature: Account settings",
  "h.signup": "Feature: Sign up",
  "h.reset": "Feature: Reset password",
  "h.want_nav": "I want to move around the app easily",
  "h.so_nav": "So that I can find what I need",
  "h.want_settings": "I want to change my account settings",
  "h.so_settings": "So that the app works the way I like",
  "h.as_visitor": "As a visitor",
  "h.want_signup": "I want to create an account",
  "h.want_reset": "I want to reset a forgotten password",
  "h.so_reset": "So that I can get back into my account",
  "t.clear": "Scenario: Clear a field",
  "t.focus": "Scenario: Move between fields with the keyboard",
  "t.status": "Scenario: Mark {a_one} as {value}",
  "t.api_put_invalid": "Scenario: Reject an invalid update",
  "t.api_bad_token": "Scenario: Reject an invalid token",
  "t.api_sort": "Scenario: Sort {many} by {label_lc}",
  "t.api_rate": "Scenario: Limit too many requests",
  "t.nav_sidebar": "Scenario: Open a section from the sidebar",
  "t.nav_breadcrumb": "Scenario: Go back with the breadcrumb",
  "t.nav_missing": "Scenario: Show a page not found message",
  "t.nav_mobile": "Scenario: Use the menu on a small screen",
  "t.nav_dismiss": "Scenario: Dismiss a message",
  "t.set_password": "Scenario: Change my password",
  "t.set_password_wrong": "Scenario: Change my password with the wrong current password",
  "t.set_toggle": "Scenario: Turn off email notifications",
  "t.set_theme": "Scenario: Switch to the dark theme",
  "t.signup": "Scenario: Sign up with valid details",
  "t.signup_short": "Scenario: Sign up with a short password",
  "t.signup_taken": "Scenario: Sign up with an email that is already used",
  "t.signup_mismatch": "Scenario: Passwords do not match",
  "t.reset_request": "Scenario: Request a reset link",
  "t.reset_new": "Scenario: Choose a new password",
  "g.on_settings": "I am on the settings page",
  "g.on_signup": "I am on the sign up page",
  "g.toggle_on": "\"{label}\" is turned on",
  "g.reset_email": "I have received a password reset email",
  "g.message_shown": "I see the message \"{text}\"",
  "g.api_token": "the request header \"Authorization\" is \"Bearer {token}\"",
  "g.api_sent": "I have sent {n} requests in the last minute",
  "w.sidebar": "I click \"{item}\" in the sidebar",
  "w.breadcrumb": "I click \"{text}\" in the breadcrumb",
  "w.open_menu": "I open the main menu",
  "w.toggle_off": "I turn off \"{label}\"",
  "w.toggle_theme": "I choose the \"Dark\" theme",
  "w.open_reset": "I open the link in the email",
  "w.dismiss": "I close the message",
  "t_.sidebar_active": "\"{item}\" should be highlighted in the sidebar",
  "t_.breadcrumb": "I should see \"{text}\" in the breadcrumb",
  "t_.toggle_off": "\"{label}\" should be turned off",
  "t_.dark": "the page should use the dark theme",
  "t_.email_sent": "an email should be sent to \"{email}\"",
  "t_.message_gone": "I should not see the message \"{text}\"",
  "t_.body_first": "the first item in the response body should have \"{key}\" set to \"{value}\"",
  "t_.header_retry": "the response header \"Retry-After\" should be present",
};
for (const mod of [creative, games]) for (const [k, v] of Object.entries(mod.STEPS)) {
  if (k in STEPS) throw new Error(`duplicate step template ${k}`);
  STEPS[k] = v;
}
const usage = Object.fromEntries(Object.keys(STEPS).map((k) => [k, 0]));
let partKeys = []; // template keys of the part being rendered; counted only if the part is kept
// When {n} is 1 the noun after it is singular ("there is 1 task", "undo 1 time").
const SINGULAR = [["there are {n} {many}", "there is {n} {one}"], ["{n} {many}", "{n} {one}"], ["{n} {items}", "{n} {item}"],
  ["{n} steps", "{n} step"], ["{n} times", "{n} time"], ["{n} changes", "{n} change"], ["{n} stars", "{n} star"],
  ["{n} players", "{n} player"], ["{n} requests", "{n} request"], ["{n} seconds", "{n} second"], ["{n} minutes", "{n} minute"]];
function line(key, slots, count = true) {
  let tpl = STEPS[key];
  if (tpl === undefined) throw new Error(`no step template ${key}`);
  if (String(slots.n) === "1") for (const [many, one] of SINGULAR) tpl = tpl.replace(many, one);
  if (count) partKeys.push(key);
  return tpl.replace(/\{(\w+)\}/g, (_, s) => {
    if (slots[s] === undefined) throw new Error(`${key}: slot {${s}} unset`);
    return String(slots[s]);
  });
}

// ---------------------------------------------------------------------------------------
// Domains. The first field is the name and is required. Recipe, vehicle, playlist and course
// are left out on purpose: the eval prompts use them.
const f = (key, label, kind, values, extra = {}) => ({ key, label, kind, values, ...extra });
const INVALID = {
  email: ["not-an-email", "Enter a valid email address"],
  number: ["abc", "{Label} must be a number"],
  date: ["2026-13-45", "Enter a valid date"],
  url: ["not a url", "Enter a valid URL"],
  phone: ["12ab", "Enter a valid phone number"],
};
const DOMAINS = [
  { one: "task", many: "tasks", role: "project manager", goal: "keep track of work", benefit: "nothing slips through the cracks",
    fields: [f("title", "Title", "text", ["Write the weekly report", "Book the meeting room", "Fix the login bug", "Call the supplier"]),
      f("description", "Description", "textarea", ["Collect numbers from every team", "Ask for the big room", "Users see a blank page"]),
      f("due_date", "Due date", "date", ["2026-12-01", "2027-01-15", "2027-02-28"]),
      f("priority", "Priority", "select", ["Low", "Medium", "High"]), f("done", "Done", "checkbox", ["true", "false"])] },
  { one: "contact", many: "contacts", role: "sales rep", goal: "keep my contacts in one place", benefit: "I can reach people quickly",
    unique: "email",
    fields: [f("name", "Name", "text", ["Ada Lovelace", "Grace Hopper", "Alan Turing", "Linus Pauling"]),
      f("email", "Email", "email", ["ada@example.com", "grace@example.com", "alan@example.com"]),
      f("phone", "Phone", "phone", ["555-0100", "555-0199", "555-0142"]),
      f("company", "Company", "text", ["Acme", "Globex", "Initech"])] },
  { one: "invoice", many: "invoices", role: "accountant", goal: "bill customers on time", benefit: "we get paid",
    unique: "number",
    fields: [f("number", "Invoice number", "text", ["INV-1001", "INV-1002", "INV-2040"]),
      f("customer", "Customer", "text", ["Acme", "Globex", "Umbrella"]),
      f("amount", "Amount", "number", ["120", "499", "1500"]),
      f("due_date", "Due date", "date", ["2026-12-31", "2027-01-31"]),
      f("status", "Status", "select", ["Draft", "Sent", "Paid"])] },
  { one: "product", many: "products", role: "store manager", goal: "keep the catalog up to date", benefit: "customers see the right items",
    unique: "sku", file: ["Photo", "photo.jpg"],
    fields: [f("name", "Name", "text", ["Blue mug", "Desk lamp", "Notebook", "Wool scarf"]),
      f("sku", "SKU", "text", ["MUG-01", "LAMP-07", "NOTE-12"]),
      f("price", "Price", "number", ["9", "35", "4"]),
      f("stock", "Stock", "number", ["0", "12", "250"]),
      f("category", "Category", "select", ["Kitchen", "Office", "Clothing"])] },
  { one: "order", many: "orders", role: "shop assistant", goal: "follow orders from start to finish", benefit: "customers get what they paid for",
    fields: [f("reference", "Reference", "text", ["ORD-501", "ORD-502", "ORD-777"]),
      f("customer", "Customer", "text", ["Ada Lovelace", "Grace Hopper"]),
      f("quantity", "Quantity", "number", ["1", "3", "10"]),
      f("delivery_date", "Delivery date", "date", ["2026-12-05", "2026-12-20"]),
      f("status", "Status", "select", ["Pending", "Shipped", "Delivered"])] },
  { one: "employee", many: "employees", role: "HR manager", goal: "keep staff records current", benefit: "payroll is correct",
    unique: "email",
    fields: [f("full_name", "Full name", "text", ["Maria Garcia", "Tom Baker", "Priya Patel"]),
      f("email", "Email", "email", ["maria@example.com", "tom@example.com", "priya@example.com"]),
      f("department", "Department", "select", ["Sales", "Support", "Engineering"]),
      f("start_date", "Start date", "date", ["2026-09-01", "2027-01-04"])] },
  { one: "event", many: "events", role: "organizer", goal: "plan events", benefit: "guests know where to go",
    fields: [f("title", "Title", "text", ["Team lunch", "Product launch", "Book club"]),
      f("location", "Location", "text", ["Main hall", "Room 4", "Online"]),
      f("date", "Date", "date", ["2026-12-12", "2027-03-03"]),
      f("capacity", "Capacity", "number", ["20", "150", "8"]),
      f("public", "Public", "checkbox", ["true", "false"])] },
  { one: "project", many: "projects", role: "team lead", goal: "see every project at a glance", benefit: "deadlines are not missed",
    fields: [f("name", "Name", "text", ["Website redesign", "Mobile app", "Data migration"]),
      f("owner", "Owner", "text", ["Tom Baker", "Priya Patel"]),
      f("deadline", "Deadline", "date", ["2027-04-01", "2027-06-30"]),
      f("status", "Status", "select", ["Active", "Paused", "Done"])] },
  { one: "ticket", many: "tickets", role: "support agent", goal: "answer customer problems", benefit: "customers stay happy",
    file: ["Screenshot", "screenshot.png"],
    fields: [f("subject", "Subject", "text", ["Cannot reset password", "Invoice is wrong", "App crashes on start"]),
      f("email", "Email", "email", ["user@example.com", "help@example.com"]),
      f("description", "Description", "textarea", ["The link in the email does not work", "It closes right away"]),
      f("priority", "Priority", "select", ["Low", "Normal", "Urgent"])] },
  { one: "article", many: "articles", role: "writer", goal: "publish articles", benefit: "readers get fresh content", editor: true,
    fields: [f("headline", "Headline", "text", ["Spring is here", "Ten tips for remote work", "Our new office"]),
      f("category", "Category", "select", ["News", "Guides", "Opinion"]),
      f("published", "Published", "checkbox", ["true", "false"])] },
  { one: "note", many: "notes", role: "student", goal: "write down ideas", benefit: "I do not forget them", editor: true,
    fields: [f("title", "Title", "text", ["Lecture notes", "Shopping ideas", "Gift list"]),
      f("color", "Color", "select", ["Yellow", "Blue", "Green"])] },
  { one: "booking", many: "bookings", role: "receptionist", goal: "manage room bookings", benefit: "no room is booked twice",
    fields: [f("guest_name", "Guest name", "text", ["Sam Lee", "Nora Quinn", "Omar Haddad"]),
      f("email", "Email", "email", ["sam@example.com", "nora@example.com"]),
      f("check_in", "Check-in date", "date", ["2026-12-24", "2027-01-02"]),
      f("nights", "Nights", "number", ["1", "3", "7"]),
      f("room", "Room", "select", ["Single", "Double", "Suite"])] },
  { one: "expense", many: "expenses", role: "employee", goal: "claim my expenses", benefit: "I get paid back",
    file: ["Receipt", "receipt.pdf"],
    fields: [f("description", "Description", "text", ["Train ticket", "Client dinner", "Hotel night"]),
      f("amount", "Amount", "number", ["42", "86", "130"]),
      f("date", "Date", "date", ["2026-11-03", "2026-11-17"]),
      f("category", "Category", "select", ["Travel", "Meals", "Lodging"])] },
  { one: "customer", many: "customers", role: "account manager", goal: "keep customer details correct", benefit: "we can serve them well",
    unique: "email",
    fields: [f("company", "Company name", "text", ["Acme", "Globex", "Initech", "Hooli"]),
      f("email", "Email", "email", ["billing@acme.com", "info@globex.com"]),
      f("website", "Website", "url", ["https://acme.com", "https://globex.com"]),
      f("phone", "Phone", "phone", ["555-0123", "555-0188"])] },
  { one: "team", many: "teams", role: "admin", goal: "organize people into teams", benefit: "work is shared fairly",
    fields: [f("name", "Name", "text", ["Platform", "Design", "Growth"]),
      f("lead", "Lead", "text", ["Maria Garcia", "Omar Haddad"]),
      f("size", "Size", "number", ["4", "9"])] },
  { one: "supplier", many: "suppliers", role: "buyer", goal: "track who we buy from", benefit: "orders go to the right place",
    unique: "email",
    fields: [f("name", "Name", "text", ["Paper Co", "Bean Traders", "Steel Works"]),
      f("email", "Email", "email", ["sales@paper.co", "hello@beans.com"]),
      f("website", "Website", "url", ["https://paper.co", "https://beans.com"]),
      f("country", "Country", "select", ["France", "Brazil", "Japan"])] },
  { one: "document", many: "documents", role: "lawyer", goal: "keep documents together", benefit: "I can find them later", editor: true,
    file: ["File", "contract.pdf"],
    fields: [f("title", "Title", "text", ["Lease agreement", "Board minutes", "Privacy policy"]),
      f("folder", "Folder", "select", ["Contracts", "Meetings", "Policies"])] },
];
const ROLES_ARTICLE = (r) => an(r);
const USERS = [["ada@example.com", "correct-horse"], ["sam@example.com", "s3cret-pass"], ["maria@example.com", "blue-sky-42"]];
const EDITOR_TEXT = [["Meet at noon tomorrow", "noon"], ["Bring the signed copy", "signed"], ["Prices go up in March", "March"], ["Read the full report", "full"]];

function base(d) {
  const path = `/api/${d.many}`;
  return { one: d.one, many: d.many, One: cap(d.one), Many: cap(d.many), a_one: an(d.one), page: d.many, role: d.role,
    a_role: ROLES_ARTICLE(d.role), goal: d.goal, benefit: d.benefit, path };
}
const name = (d) => pick(d.fields[0].values);
const valueFor = (fl) => pick(fl.values);
const withField = (s, fl, value) => ({ ...s, label: fl.label, Label: fl.label, label_lc: fl.label.toLowerCase(), a_label: an(fl.label.toLowerCase()), key: fl.key, value });
const fillStep = (s, fl, value) => {
  const x = withField(s, fl, value);
  if (fl.kind === "select") return ["w.select", x];
  if (fl.kind === "date") return [pick(["w.date", "w.fill"]), x];
  if (fl.kind === "checkbox") return [value === "true" ? "w.check" : "w.uncheck", x];
  return ["w.fill", x];
};
const fillable = (d) => d.fields.filter((fl) => fl.kind !== "checkbox");
const selectField = (d) => d.fields.find((fl) => fl.kind === "select");
const invalidField = (d) => d.fields.find((fl) => INVALID[fl.kind]);
const id = () => int(1, 999);

// ---------------------------------------------------------------------------------------
// Scenario recipes: (d, s) -> { title: [key, slots], given, when, then } or null when the
// domain cannot use it. `ctx` steps (log in, open the page) are added by the feature builder,
// either as a Background or at the top of every scenario.
// `when2`/`then2` add a second When/Then phase; `pre` (set by a few recipes) checks the
// starting state between Given and When.
// Givens that put the user on a page: the scenario then skips "I am on the {page} page".
const PAGE_STEPS = new Set(["g.on_new", "g.editing", "g.on_page", "g.on_settings", "g.on_signup", "g.on_signin"]);
const needsPage = (x) => !x.ownPage && !x.given.some(([k]) => PAGE_STEPS.has(k));
const UI = {
  create(d, s) {
    const n = name(d);
    const fills = shuffle(d.fields.slice(1).filter(() => chance(0.7))).map((fl) => fillStep(s, fl, valueFor(fl)));
    return sc([pick(["t.create", "t.create2"]), s], [], [["w.click_button", { button: `New ${d.one}` }], fillStep(s, d.fields[0], n), ...fills,
      [pick(["w.click_button", "w.submit"]), { button: "Save" }]],
      shuffle([["t_.message", { text: `${cap(d.one)} created` }], ["t_.in_list", { ...s, name: n }], ...(chance(0.3) ? [["t_.no_errors", s]] : [])]));
  },
  required(d, s) {
    const fl = d.fields[0];
    const others = shuffle(d.fields.slice(1)).slice(0, int(0, 2)).map((g) => fillStep(s, g, valueFor(g)));
    const x = withField(s, fl, "");
    return sc(["t.required", x], [["g.on_new", s]], [...others, ["w.leave_empty", x], ["w.click_button", { button: "Save" }]],
      [["t_.field_error", { ...x, text: `${fl.label} is required` }], ...(chance(0.5) ? [["t_.highlighted", x]] : []), ["t_.not_saved", s]]);
  },
  invalid(d, s) {
    const fl = invalidField(d);
    if (!fl) return null;
    const [bad, msg] = INVALID[fl.kind];
    const x = withField(s, fl, bad);
    return sc(["t.invalid", x], [["g.on_new", s]], [fillStep(s, d.fields[0], name(d)), ["w.fill", x], ["w.click_button", { button: "Save" }]],
      [["t_.field_error", { ...x, text: msg.replace("{Label}", fl.label) }], ...(chance(0.5) ? [["t_.field_value", x]] : []), ["t_.not_saved", s]]);
  },
  edit(d, s) {
    const n = name(d);
    const fl = pick(fillable(d).slice(1).length ? fillable(d).slice(1) : fillable(d));
    const [old, nu] = two(fl.values);
    return sc(["t.edit", s], [["g.exists_field", withField({ ...s, name: n }, fl, old)]],
      [["w.open", { ...s, name: n }], ["w.click_button", { button: "Edit" }], fl.kind === "select" ? ["w.select", withField(s, fl, nu)] : ["w.change", withField(s, fl, nu)],
        ["w.click_button", { button: "Save" }]],
      [["t_.message", { text: `${cap(d.one)} updated` }], ["t_.see", { text: nu }]]);
  },
  cancel_form(d, s) {
    const n = name(d);
    return sc(["t.cancel_form", s], [["g.on_new", s]], [fillStep(s, d.fields[0], n), ["w.click_button", { button: "Cancel" }]],
      [["t_.on_page", s], ["t_.not_in_list", { ...s, name: n }]]);
  },
  upload(d, s) {
    if (!d.file) return null;
    const [label, file] = d.file;
    return sc(["t.upload", s], [["g.editing", { ...s, name: name(d) }]], [["w.attach", { file, label }], ["w.click_button", { button: "Save" }]],
      [["t_.file_listed", { file }], ["t_.message", { text: `${cap(d.one)} updated` }]]);
  },
  unsaved(d, s) {
    const n = name(d);
    const stay = chance(0.5);
    const fl = pick(fillable(d));
    const dirty = chance(0.3);
    return sc([stay ? "t.unsaved_stay" : "t.unsaved", s], [["g.editing", { ...s, name: n }], ...(dirty ? [["g.unsaved", s]] : [])],
      [...(dirty ? [] : [["w.change", withField(s, fl, valueFor(fl))]]), ["w.leave_page", s]],
      [["t_.dialog", { text: "You have unsaved changes" }]],
      [[stay ? "w.cancel_dialog" : "w.confirm", s]], [stay ? ["t_.on_one", { ...s, name: n }] : ["t_.on_page", s]]);
  },
  clear_field(d, s) {
    const fl = pick(fillable(d).slice(1).length ? fillable(d).slice(1) : fillable(d));
    const x = withField(s, fl, valueFor(fl)); const n = name(d);
    return sc(["t.clear", s], [...(chance(0.5) ? [["g.exists_field", { ...x, name: n }]] : []), ["g.editing", { ...s, name: n }]],
      [["w.clear", x]], [["t_.field_empty", x], ...(fl === d.fields[0] ? [["t_.btn_disabled", { button: "Save" }]] : [])]);
  },
  focus(d, s) {
    const [a, b] = d.fields;
    return { ...sc(["t.focus", s], [["g.on_new", s]], [["w.press", { key: "Tab" }]], [["t_.focus", withField(s, b, "")]]),
      pre: [["t_.focus", withField(s, a, "")]] };
  },
  status(d, s) {
    const fl = selectField(d);
    if (!fl) return null;
    const [old, nu] = two(fl.values); const n = name(d);
    return sc(["t.status", withField(s, fl, nu)], [["g.exists_field", withField({ ...s, name: n }, fl, old)]],
      [["w.open", { ...s, name: n }], ["w.select", withField(s, fl, nu)], ["w.click_button", { button: "Save" }]],
      [["t_.status_badge", withField({ ...s, name: n }, fl, nu)]]);
  },
  submit_disabled(d, s) {
    const x = withField(s, d.fields[0], name(d));
    return { ...sc(["t.submit_disabled", s], [["g.on_new", s]], [["w.fill", x]], [["t_.btn_enabled", { button: "Save" }]]),
      pre: [["t_.btn_disabled", { button: "Save" }]] };
  },
  search(d, s) {
    const [a, b] = two(d.fields[0].values);
    return sc(["t.search", s], [["g.exists", { ...s, name: a }], ["g.exists", { ...s, name: b }]], [["w.search", { q: a }]],
      [["t_.in_list", { ...s, name: a }], ...(a !== b ? [["t_.not_in_list", { ...s, name: b }]] : [])]);
  },
  search_none(d, s) {
    return sc(["t.search_none", s], [["g.n_exist", { ...s, n: int(2, 9) }]], [["w.search", { q: pick(["zzz", "nothing here", "qwerty"]) }]],
      [["t_.no_results", s], ...(chance(0.5) ? [["t_.n_in_list", { ...s, n: 0 }]] : [])]);
  },
  filter(d, s) {
    const fl = selectField(d);
    if (!fl) return null;
    const [a, b] = two(fl.values);
    const na = name(d);
    return sc(["t.filter", withField(s, fl, a)], [["g.exists_field", withField({ ...s, name: na }, fl, a)], ["g.exists_field", withField({ ...s, name: name(d) }, fl, b)]],
      [["w.filter", withField(s, fl, a)]], [["t_.all_have", withField(s, fl, a)], ["t_.in_list", { ...s, name: na }]]);
  },
  sort(d, s) {
    const fl = d.fields[0];
    const vals = [...fl.values].sort();
    const desc = chance(0.4);
    return sc(["t.sort", withField(s, fl, "")], vals.slice(0, 3).map((v) => ["g.exists", { ...s, name: v }]),
      [[desc ? "w.sort_desc" : "w.sort", withField(s, fl, "")]], [["t_.first_in_list", { ...s, name: desc ? vals.slice(0, 3).at(-1) : vals[0] }]]);
  },
  paginate(d, s) {
    const per = pick([10, 20, 25]);
    const pages = int(2, 5);
    const n = per * (pages - 1) + int(1, per);
    const next = chance(0.5);
    return sc(["t.paginate", s], [["g.n_exist", { ...s, n }]], [next ? ["w.next_page", s] : ["w.page_n", { n: 2 }]],
      [["t_.page_of", { n: 2, m: pages }], ["t_.n_in_list", { ...s, n: pages === 2 ? n - per : per }]]);
  },
  empty(d, s) {
    return { ownPage: true, ...sc(["t.empty", s], [["g.none_exist", s]], [["w.go_page", s]],
      [["t_.empty_state", s], ...(chance(0.6) ? [["t_.btn_visible", { button: `New ${d.one}` }]] : [])]) };
  },
  delete(d, s) {
    const n = name(d);
    return sc(["t.delete", s], [["g.exists", { ...s, name: n }]], [["w.open", { ...s, name: n }], ["w.click_button", { button: "Delete" }], ["w.confirm", s]],
      [["t_.message", { text: `${cap(d.one)} deleted` }], ["t_.not_in_list", { ...s, name: n }]]);
  },
  delete_cancel(d, s) {
    const n = name(d);
    return sc(["t.delete_cancel", s], [["g.exists", { ...s, name: n }]], [["w.open", { ...s, name: n }], ["w.click_button", { button: "Delete" }], ["w.cancel_dialog", s]],
      [["t_.dialog_closed", s], ["t_.on_one", { ...s, name: n }]]);
  },
  open(d, s) {
    const n = name(d);
    return sc(["t.open", s], [["g.exists", { ...s, name: n }]], [[pick(["w.open", "w.click_link"]), { ...s, name: n, link: n }]],
      [["t_.on_one", { ...s, name: n }], ["t_.heading", { text: n }]]);
  },
};
const TOOLBAR = {
  tb_save(d, s) {
    const n = name(d); const fl = pick(fillable(d));
    return sc(["t.tb_save", s], [["g.editing", { ...s, name: n }]], [["w.change", withField(s, fl, valueFor(fl))], ["w.tb_click", { button: "Save" }]],
      [["t_.message", { text: `${cap(d.one)} saved` }], ...(chance(0.6) ? [["t_.tb_disabled", { button: "Save" }]] : [])]);
  },
  tb_undo(d, s) {
    const fl = pick(fillable(d)); const [old, nu] = two(fl.values); const n = name(d);
    return sc(["t.tb_undo", s], [["g.exists_field", withField({ ...s, name: n }, fl, old)], ["g.editing", { ...s, name: n }]],
      [["w.change", withField(s, fl, nu)], chance(0.3) ? ["w.press", { key: "Ctrl+Z" }] : ["w.tb_click", { button: "Undo" }]],
      [["t_.field_value", withField(s, fl, old)], ...(chance(0.5) ? [["t_.tb_enabled", { button: "Redo" }]] : [])]);
  },
  tb_redo(d, s) {
    const fl = pick(fillable(d)); const [, nu] = two(fl.values);
    return sc(["t.tb_redo", s], [["g.editing", { ...s, name: name(d) }]],
      [["w.change", withField(s, fl, nu)], ["w.tb_click", { button: "Undo" }], ["w.tb_click", { button: "Redo" }]],
      [["t_.field_value", withField(s, fl, nu)]]);
  },
  tb_disabled(d, s) {
    const n = name(d); const btn = pick(["Delete", "Archive", "Duplicate"]);
    return { title: ["t.tb_disabled", s], given: [["g.exists", { ...s, name: n }], ["g.none_selected", s]], when: [["w.select_row", { ...s, name: n }]],
      then: [["t_.tb_enabled", { button: btn }]], pre: [["t_.tb_disabled", { button: btn }]] };
  },
  tb_bulk(d, s) {
    const n = int(2, 6);
    return sc(["t.tb_bulk", s], [["g.n_exist", { ...s, n }]], [["w.select_all", s], ["w.tb_click", { button: "Delete" }], ["w.confirm", s]],
      [["t_.message", { text: `${n} ${d.many} deleted` }], ["t_.empty_state", s]]);
  },
  tb_export(d, s) {
    const fmt = pick(["CSV", "PDF", "Excel"]);
    const ext = { CSV: "csv", PDF: "pdf", Excel: "xlsx" }[fmt];
    return sc(["t.tb_export", s], [["g.n_exist", { ...s, n: int(1, 30) }]], [["w.tb_click", { button: "Export" }], ["w.menu_choose", { item: fmt }]],
      [["t_.downloaded", { file: `${d.many}.${ext}` }]]);
  },
  tb_tooltip(d, s) {
    const b = pick([["Refresh", "Refresh the list"], ["Export", "Download a copy"], ["Archive", "Move to the archive"], ["Delete", "Delete the selected items"]]);
    return sc(["t.tb_tooltip", s], [], [["w.tb_hover", { button: b[0] }]], [["t_.tooltip", { text: b[1] }]]);
  },
  tb_shortcut(d, s) {
    const fl = pick(fillable(d));
    return sc(["t.tb_shortcut", s], [["g.editing", { ...s, name: name(d) }]], [["w.change", withField(s, fl, valueFor(fl))], ["w.press", { key: pick(["Ctrl+S", "Cmd+S"]) }]],
      [["t_.message", { text: `${cap(d.one)} saved` }]]);
  },
  tb_format(d, s) {
    if (!d.editor) return null;
    const [text, word] = pick(EDITOR_TEXT);
    const [btn, check] = pick([["Bold", "t_.bold"], ["Italic", "t_.italic"], ["Underline", "t_.underlined"]]);
    return sc(["t.tb_format", s], [["g.editing", { ...s, name: name(d) }]],
      [["w.type_editor", { text }], ["w.select_text", { word }], chance(0.25) ? ["w.press", { key: `Ctrl+${btn[0]}` }] : ["w.tb_click", { button: btn }]],
      [[check, { word }]]);
  },
  tb_link(d, s) {
    if (!d.editor) return null;
    const [text, word] = pick(EDITOR_TEXT); const url = pick(["https://example.com", "https://example.com/report"]);
    return sc(["t.tb_link", s], [["g.editing", { ...s, name: name(d) }]],
      [["w.type_editor", { text }], ["w.select_text", { word }], ["w.tb_click", { button: "Insert link" }], ["w.link_url", { url }], ["w.click_button", { button: "Apply" }]],
      [["t_.linked", { word, url }]]);
  },
  tb_overflow(d, s) {
    const item = pick(["Export", "Print", "Archive"]);
    return sc(["t.tb_overflow", s], [["g.narrow", { n: pick([360, 400, 480]) }]], [["w.tb_menu", s]],
      [["t_.in_menu", { item }], ["t_.not_in_toolbar", { item }]]);
  },
  tb_archive(d, s) {
    const n = name(d);
    return sc(["t.tb_archive", s], [["g.selected", { ...s, name: n }]], [["w.tb_click", { button: "Archive" }]],
      [["t_.message", { text: `${cap(d.one)} archived` }], ["t_.not_in_list", { ...s, name: n }]]);
  },
  tb_duplicate(d, s) {
    const n = name(d);
    return sc(["t.tb_duplicate", s], [["g.selected", { ...s, name: n }]], [["w.tb_click", { button: "Duplicate" }]],
      [["t_.in_list", { ...s, name: `${n} (copy)` }], ["t_.message", { text: `${cap(d.one)} duplicated` }]]);
  },
  tb_refresh(d, s) {
    const n = int(1, 8);
    return sc(["t.tb_refresh", s], [["g.n_exist", { ...s, n }]], [["w.tb_click", { button: "Refresh" }]], [["t_.n_in_list", { ...s, n }]]);
  },
};
const PERM = {
  perm_viewer(d, s) {
    const n = name(d);
    return sc(["t.perm_viewer", s], [["g.logged_in_viewer", s], ["g.exists", { ...s, name: n }]], [["w.open", { ...s, name: n }]],
      shuffle([["t_.btn_hidden", { button: "Edit" }], ["t_.btn_hidden", { button: "Delete" }]]).slice(0, int(1, 2)));
  },
  perm_editor(d, s) {
    const n = name(d);
    return sc(["t.perm_editor", s], [["g.logged_in_editor", s], ["g.exists", { ...s, name: n }]], [["w.open", { ...s, name: n }]],
      [["t_.btn_visible", { button: "Edit" }], ...(chance(0.5) ? [["t_.btn_hidden", { button: "Delete" }]] : [])]);
  },
  perm_direct(d, s) {
    const i = id();
    return sc(["t.perm_direct", s], [["g.logged_in_viewer", s]], [["w.go_url", { url: `/${d.many}/${i}/edit` }]], [["t_.denied", s]]);
  },
};
const AUTH = {
  login(_, s) {
    const [email, password] = pick(USERS);
    return sc(["t.login", s], [["g.user", { email, password }], ["g.on_signin", s]], [["w.signin_as", { email, password }]],
      [["t_.signed_in", { email }], ...(chance(0.5) ? [["t_.on_page", { page: "dashboard" }]] : [])]);
  },
  login_wrong(_, s) {
    const [email, password] = pick(USERS);
    return sc(["t.login_wrong", s], [["g.user", { email, password }], ["g.on_signin", s]], [["w.signin_as", { email, password: "wrong-password" }]],
      [["t_.see", { text: "Email or password is incorrect" }], ["t_.on_page", { page: "sign in" }]]);
  },
  login_empty(_, s) {
    return sc(["t.login_empty", s], [["g.on_signin", s]], [["w.signin_empty", s]],
      [["t_.field_error", { label: "Email", text: "Email is required" }], ["t_.field_error", { label: "Password", text: "Password is required" }]]);
  },
  logout(_, s) {
    const [email, password] = pick(USERS);
    return sc(["t.logout", s], [["g.user", { email, password }], ["g.logged_in", { a_role: "a registered user" }]], [["w.signout", s]],
      [["t_.signed_out", s], ["t_.not_see", { text: `Signed in as ${email}` }]]);
  },
  expired(_, s) {
    return sc(["t.expired", s], [["g.logged_in", { a_role: "a registered user" }], ["g.session_expired", s]], [["w.reload", s]],
      [["t_.on_page", { page: "sign in" }], ["t_.message", { text: "Please sign in again" }]]);
  },
  redirect(_, s) {
    const d = pick(DOMAINS); const [email, password] = pick(USERS);
    return sc(["t.redirect", s], [["g.not_logged_in", s], ["g.user", { email, password }]], [["w.go_url", { url: `/${d.many}` }], ["w.signin_as", { email, password }]],
      [["t_.on_page", { page: d.many }]]);
  },
  locked(_, s) {
    const [email, password] = pick(USERS);
    return sc(["t.locked", s], [["g.user", { email, password }], ["g.failed_n", { n: 4 }]], [["w.signin_as", { email, password: "wrong-password" }]],
      [["t_.see", { text: "Your account is locked for 15 minutes" }]]);
  },
};
const SECTIONS = ["Dashboard", "Tasks", "Contacts", "Invoices", "Reports", "Settings"];
const NAV = {
  nav_sidebar(_, s) {
    const item = pick(SECTIONS);
    return sc(["t.nav_sidebar", s], [["g.on_page", { page: "dashboard" }]], [["w.sidebar", { item }]],
      [["t_.on_page", { page: item.toLowerCase() }], ["t_.sidebar_active", { item }], ...(chance(0.4) ? [["t_.heading", { text: item }]] : [])]);
  },
  nav_breadcrumb(_, s) {
    const d = pick(DOMAINS); const n = name(d);
    return sc(["t.nav_breadcrumb", s], [["g.exists", { ...base(d), name: n }]], [["w.open", { ...base(d), name: n }], ["w.breadcrumb", { text: cap(d.many) }]],
      [["t_.on_page", { page: d.many }], ...(chance(0.5) ? [["t_.breadcrumb", { text: cap(d.many) }]] : [])]);
  },
  nav_missing(_, s) {
    return sc(["t.nav_missing", s], [], [["w.go_url", { url: pick(["/missing-page", "/old-reports", "/does-not-exist"]) }]],
      [["t_.heading", { text: "Page not found" }], ["t_.btn_visible", { button: "Go to the dashboard" }]]);
  },
  nav_mobile(_, s) {
    const item = pick(SECTIONS);
    return sc(["t.nav_mobile", s], [["g.narrow", { n: pick([360, 375, 414]) }]], [["w.open_menu", s], ["w.click_link", { link: item }]],
      [["t_.on_page", { page: item.toLowerCase() }]]);
  },
  nav_dismiss(_, s) {
    const text = pick(["Welcome back", "Your changes were saved", "A new version is available"]);
    return sc(["t.nav_dismiss", s], [["g.message_shown", { text }]], [["w.dismiss", s]], [["t_.message_gone", { text }]]);
  },
};
const SETTINGS = {
  set_password(_, s) {
    const [, password] = pick(USERS);
    return sc(["t.set_password", s], [["g.on_settings", s]],
      [["w.fill", { label: "Current password", value: password }], ["w.fill", { label: "New password", value: "a-much-longer-pass" }], ["w.click_button", { button: "Change password" }]],
      [["t_.message", { text: "Password changed" }]]);
  },
  set_password_wrong(_, s) {
    return sc(["t.set_password_wrong", s], [["g.on_settings", s]],
      [["w.fill", { label: "Current password", value: "wrong-password" }], ["w.fill", { label: "New password", value: "a-much-longer-pass" }], ["w.click_button", { button: "Change password" }]],
      [["t_.field_error", { label: "Current password", text: "Current password is incorrect" }]]);
  },
  set_toggle(_, s) {
    const label = "Email notifications";
    return sc(["t.set_toggle", s], [["g.on_settings", s], ["g.toggle_on", { label }]], [["w.toggle_off", { label }], ["w.click_button", { button: "Save" }]],
      [["t_.message", { text: "Settings saved" }], ["t_.toggle_off", { label }]]);
  },
  set_theme(_, s) {
    return sc(["t.set_theme", s], [["g.on_settings", s]], [["w.toggle_theme", s]], [["t_.dark", s], ...(chance(0.5) ? [["t_.message", { text: "Settings saved" }]] : [])]);
  },
};
const SIGNUP = {
  signup(_, s) {
    const email = pick(["new@example.com", "lee@example.com", "kim@example.com"]);
    return sc(["t.signup", s], [["g.on_signup", s]],
      [["w.fill", { label: "Email", value: email }], ["w.fill", { label: "Password", value: "a-long-password" }],
        ["w.fill", { label: "Confirm password", value: "a-long-password" }], ["w.click_button", { button: "Create account" }]],
      [["t_.message", { text: "Check your email to confirm your account" }], ...(chance(0.6) ? [["t_.email_sent", { email }]] : [])]);
  },
  signup_short(_, s) {
    return sc(["t.signup_short", s], [["g.on_signup", s]],
      [["w.fill", { label: "Email", value: "new@example.com" }], ["w.fill", { label: "Password", value: "abc" }], ["w.click_button", { button: "Create account" }]],
      [["t_.field_error", { label: "Password", text: "Password must be at least 8 characters" }]]);
  },
  signup_taken(_, s) {
    const [email, password] = pick(USERS);
    return sc(["t.signup_taken", s], [["g.user", { email, password }], ["g.on_signup", s]],
      [["w.fill", { label: "Email", value: email }], ["w.fill", { label: "Password", value: "a-long-password" }], ["w.click_button", { button: "Create account" }]],
      [["t_.field_error", { label: "Email", text: "This email is already registered" }]]);
  },
  signup_mismatch(_, s) {
    return sc(["t.signup_mismatch", s], [["g.on_signup", s]],
      [["w.fill", { label: "Password", value: "a-long-password" }], ["w.fill", { label: "Confirm password", value: "another-password" }], ["w.click_button", { button: "Create account" }]],
      [["t_.field_error", { label: "Confirm password", text: "Passwords do not match" }]]);
  },
};
const RESET = {
  reset_request(_, s) {
    const [email, password] = pick(USERS);
    return sc(["t.reset_request", s], [["g.user", { email, password }], ["g.on_signin", s]],
      [["w.click_link", { link: "Forgot password?" }], ["w.fill", { label: "Email", value: email }], ["w.click_button", { button: "Send reset link" }]],
      [["t_.message", { text: "If that email exists, we sent a reset link" }], ["t_.email_sent", { email }]]);
  },
  reset_new(_, s) {
    const [email] = pick(USERS);
    return sc(["t.reset_new", s], [["g.reset_email", s]],
      [["w.open_reset", s], ["w.fill", { label: "New password", value: "a-fresh-password" }], ["w.click_button", { button: "Save password" }]],
      [["t_.message", { text: "Password updated" }], ...(chance(0.5) ? [["t_.on_page", { page: "sign in" }]] : [])]);
  },
};
const body = (d, s, fields) => fields.map((fl) => ["g.body_set", withField(s, fl, valueFor(fl))]);
const API = {
  api_create(d, s) {
    const fields = [d.fields[0], ...shuffle(d.fields.slice(1)).slice(0, int(0, 2))];
    const bs = body(d, s, fields); const named = bs[0][1];
    return sc(["t.api_create", s], bs, [["w.post", s]],
      [["t_.status", { status: 201 }], ["t_.body_field", { key: named.key, value: named.value }],
        ...(chance(0.4) ? [["t_.body_key", { key: "id" }]] : []), ...(chance(0.3) ? [["t_.header_json", s]] : []),
        ...(chance(0.3) ? [["t_.header_location", s]] : [])]);
  },
  api_put_invalid(d, s) {
    const fl = invalidField(d); if (!fl) return null;
    const [bad, msg] = INVALID[fl.kind]; const i = id(); const v = valueFor(fl);
    return sc(["t.api_put_invalid", s], [["g.api_exists_field", { ...withField(s, fl, v), id: i }], ["g.body_set", withField(s, fl, bad)]],
      [[pick(["w.put", "w.patch"]), { path: `${s.path}/${i}` }]],
      [["t_.status", { status: 400 }], ["t_.body_error", { text: msg.replace("{Label}", fl.label) }], ["t_.store_unchanged", { ...withField(s, fl, v), id: i }]]);
  },
  api_bad_token(d, s) {
    return sc(["t.api_bad_token", s], [["g.api_token", { token: pick(["expired-token", "not-a-token", "abc123"]) }]], [["w.get", s]],
      [["t_.status", { status: 401 }], ["t_.body_error", { text: "Invalid token" }]]);
  },
  api_sort(d, s) {
    const fl = d.fields[0]; const vals = [...fl.values].sort().slice(0, 3); const i = id();
    return sc(["t.api_sort", withField(s, fl, "")], vals.map((v, k) => ["g.api_exists_field", { ...withField(s, fl, v), id: i + k }]),
      [["w.get", { path: `${s.path}?sort=${fl.key}` }]],
      [["t_.status", { status: 200 }], ["t_.body_first", { key: fl.key, value: vals[0] }]]);
  },
  api_rate(d, s) {
    return sc(["t.api_rate", s], [["g.api_sent", { n: pick([100, 120, 600]) }]], [["w.get", s]],
      [["t_.status", { status: 429 }], ["t_.body_error", { text: "Too many requests" }], ...(chance(0.6) ? [["t_.header_retry", s]] : [])]);
  },
  api_create_missing(d, s) {
    const fl = d.fields[0]; const x = withField(s, fl, "");
    const rest = d.fields.slice(1);
    const bs = rest.length ? body(d, s, shuffle(rest).slice(0, int(1, 2))) : [];
    return sc(["t.api_create_missing", x], bs.length ? bs : [["g.api_running", s]], [["w.post", s]],
      [["t_.status", { status: 400 }], ["t_.body_error", { text: `${fl.key} is required` }], ...(chance(0.5) ? [["t_.store_count", { ...s, n: 0 }]] : [])]);
  },
  api_create_invalid(d, s) {
    const fl = invalidField(d); if (!fl) return null;
    const [bad, msg] = INVALID[fl.kind]; const x = withField(s, fl, bad);
    return sc(["t.api_create_invalid", x], [...body(d, s, [d.fields[0]]), ["g.body_set", x]], [["w.post", s]],
      [["t_.status", { status: 400 }], ["t_.body_error", { text: msg.replace("{Label}", fl.label) }]]);
  },
  api_duplicate(d, s) {
    if (!d.unique) return null;
    const fl = d.fields.find((g) => g.key === d.unique); const v = valueFor(fl); const i = id();
    const x = withField(s, fl, v);
    return sc(["t.api_duplicate", x], [["g.api_exists_field", { ...x, id: i }], ...body(d, s, d.fields[0] === fl ? [] : [d.fields[0]]), ["g.body_set", x]], [["w.post", s]],
      [["t_.status", { status: 409 }], ["t_.body_error", { text: `${fl.key} already exists` }]]);
  },
  api_get(d, s) {
    const i = id(); const fl = d.fields[0]; const v = valueFor(fl); const x = withField(s, fl, v);
    return sc(["t.api_get", s], [["g.api_exists_field", { ...x, id: i }]], [["w.get", { path: `${s.path}/${i}` }]],
      [["t_.status", { status: 200 }], ["t_.body_field", { key: "id", value: i }], ["t_.body_field", { key: fl.key, value: v }]].slice(0, int(2, 3)));
  },
  api_get_missing(d, s) {
    const i = id();
    return sc(["t.api_get_missing", s], [["g.api_missing", { ...s, id: i }]], [["w.get", { path: `${s.path}/${i}` }]],
      [["t_.status", { status: 404 }], ["t_.body_error", { text: `${d.one} not found` }]]);
  },
  api_list(d, s) {
    const n = int(0, 12);
    return sc(["t.api_list", s], [n ? ["g.n_exist", { ...s, n }] : ["g.none_exist", s]], [["w.get", s]],
      [["t_.status", { status: 200 }], ["t_.body_list", { ...s, n }]]);
  },
  api_page(d, s) {
    const per = pick([10, 20]); const n = per + int(1, per * 3);
    return sc(["t.api_page", s], [["g.n_exist", { ...s, n }]], [["w.get", { path: `${s.path}?page=2&per_page=${per}` }]],
      [["t_.status", { status: 200 }], ["t_.body_list", { ...s, n: Math.min(per, n - per) }], ...(chance(0.6) ? [["t_.body_total", { n }]] : [])]);
  },
  api_filter(d, s) {
    const fl = selectField(d); if (!fl) return null;
    const [a, b] = two(fl.values); const i = id(); const j = i + int(1, 50);
    const n = a === b ? 2 : 1;
    return sc(["t.api_filter", withField(s, fl, a)], [["g.api_exists_field", { ...withField(s, fl, a), id: i }], ["g.api_exists_field", { ...withField(s, fl, b), id: j }]],
      [["w.get", { path: `${s.path}?${fl.key}=${encodeURIComponent(a)}` }]],
      [["t_.status", { status: 200 }], ["t_.body_list", { ...s, n, many: n === 1 ? d.one : d.many }]]);
  },
  api_put(d, s) {
    const i = id(); const fl = pick(d.fields); const [old, nu] = two(fl.values);
    return sc(["t.api_put", s], [["g.api_exists_field", { ...withField(s, fl, old), id: i }], ...body(d, s, d.fields.filter((g) => g !== fl)), ["g.body_set", withField(s, fl, nu)]],
      [["w.put", { path: `${s.path}/${i}` }]], [["t_.status", { status: 200 }], ["t_.store_field", { ...withField(s, fl, nu), id: i }]]);
  },
  api_patch(d, s) {
    const i = id(); const fl = pick(d.fields); const [old, nu] = two(fl.values);
    return sc(["t.api_patch", s], [["g.api_exists_field", { ...withField(s, fl, old), id: i }], ["g.body_set", withField(s, fl, nu)]],
      [["w.patch", { path: `${s.path}/${i}` }]],
      [["t_.status", { status: 200 }], ["t_.body_field", { key: fl.key, value: nu }], ...(chance(0.5) ? [["t_.store_field", { ...withField(s, fl, nu), id: i }]] : [])]);
  },
  api_delete(d, s) {
    const i = id();
    return sc(["t.api_delete", s], [["g.api_exists", { ...s, id: i }]], [["w.delete", { path: `${s.path}/${i}` }]],
      [["t_.status", { status: 204 }], ["t_.store_gone", { ...s, id: i }]]);
  },
  api_delete_missing(d, s) {
    const i = id();
    return sc(["t.api_delete_missing", s], [["g.api_missing", { ...s, id: i }]], [["w.delete", { path: `${s.path}/${i}` }]],
      [["t_.status", { status: 404 }]]);
  },
  api_unauth(d, s) {
    const m = pick(["w.get", "w.post", "w.delete"]); const i = id();
    return sc(["t.api_unauth", s], [["g.api_unauth", s]], [[m, { path: m === "w.delete" ? `${s.path}/${i}` : s.path }]],
      [["t_.status", { status: 401 }], ["t_.body_error", { text: "Authentication required" }]]);
  },
  api_forbidden(d, s) {
    const i = id();
    return sc(["t.api_forbidden", s], [["g.api_viewer", s], ["g.api_exists", { ...s, id: i }]], [["w.delete", { path: `${s.path}/${i}` }]],
      [["t_.status", { status: 403 }], ["t_.store_still", { ...s, id: i }]]);
  },
};
// ---------------------------------------------------------------------------------------
// Feature kinds: header lines, context steps, recipe pool.
const KINDS = {
  form: { w: 3, head: "h.form", recipes: ["create", "required", "invalid", "edit", "cancel_form", "upload", "unsaved", "submit_disabled", "clear_field", "focus"], ui: true },
  list: { w: 3, head: "h.list", recipes: ["search", "search_none", "filter", "sort", "paginate", "empty", "delete", "delete_cancel", "open", "status"], ui: true },
  manage: { w: 2, head: "h.manage", recipes: ["create", "edit", "delete", "search", "open", "required", "delete_cancel", "status"], ui: true },
  nav: { w: 1, head: "h.nav", recipes: Object.keys(NAV), ui: true, global: true, story: ["h.as_user", "h.want_nav", "h.so_nav"] },
  settings: { w: 1, head: "h.settings", recipes: Object.keys(SETTINGS), ui: true, global: true, story: ["h.as_user", "h.want_settings", "h.so_settings"] },
  signup: { w: 1, head: "h.signup", recipes: Object.keys(SIGNUP), auth: true, story: ["h.as_visitor", "h.want_signup", "h.so_auth"] },
  reset: { w: 1, head: "h.reset", recipes: Object.keys(RESET), auth: true, story: ["h.as_user", "h.want_reset", "h.so_reset"] },
  toolbar: { w: 3, head: "h.toolbar", recipes: Object.keys(TOOLBAR).filter((k) => k !== "tb_format" && k !== "tb_link"), ui: true, story: ["h.as", "h.want_tb", "h.so"] },
  editor: { w: 1, head: "h.editor", recipes: ["tb_format", "tb_link", "tb_save", "tb_undo", "tb_redo", "tb_shortcut", "unsaved"], ui: true, editorOnly: true },
  perm: { w: 1, head: "h.perm", recipes: Object.keys(PERM), ui: true, noLogin: true, story: ["h.as", "h.want_perm", "h.so_perm"] },
  api: { w: 4, head: "h.api", recipes: Object.keys(API), api: true, story: ["h.as_api", "h.want_api", "h.so_api"] },
  auth: { w: 1, head: "h.auth", recipes: Object.keys(AUTH), auth: true, story: ["h.as_user", "h.want_auth", "h.so_auth"] },
};
// `more`: recipes a feature may draw on after its own pool, to reach long target lengths.
// Permission recipes log in with their own role, so they stay out of the UI pools.
const UI_MORE = [...Object.keys(UI), ...Object.keys(TOOLBAR)];
for (const k of ["form", "list", "manage", "toolbar", "editor"]) KINDS[k].more = UI_MORE;
KINDS.nav.more = KINDS.settings.more = [...Object.keys(NAV), ...Object.keys(SETTINGS)];
KINDS.auth.more = KINDS.signup.more = KINDS.reset.more = [...Object.keys(AUTH), ...Object.keys(SIGNUP), ...Object.keys(RESET)];
const RECIPES = { ...UI, ...TOOLBAR, ...PERM, ...AUTH, ...API, ...NAV, ...SETTINGS, ...SIGNUP, ...RESET };
for (const mod of [creative, games]) {
  for (const [k, v] of Object.entries(mod.RECIPES)) { if (k in RECIPES) throw new Error(`duplicate recipe ${k}`); RECIPES[k] = v; }
  for (const [k, v] of Object.entries(mod.KINDS)) KINDS[k] = { ...v, domains: mod.DOMAINS, base: mod.base };
}
const activeKinds = Object.entries(KINDS).filter(([k, v]) => {
  if (MODE === "api") return Boolean(v.api);
  if (MODE === "ui") return !v.api && !(k in games.KINDS);
  if (MODE === "all") return true;
  throw new Error(`unknown --mode '${MODE}'; expected all, api, or ui`);
});
const kindNames = activeKinds.flatMap(([k, v]) => Array(v.w).fill(k));

function contextSteps(kind, d, s, recipe) {
  if (kind.auth) return [];
  if (kind.api) {
    if (["api_unauth", "api_forbidden"].includes(recipe)) return [["g.api_running", s]];
    return [["g.api_running", s], ["g.api_auth", s]].slice(0, chance(0.85) ? 2 : 1);
  }
  if (kind.global) return [["g.logged_in", { a_role: "a registered user" }]];
  // Permission recipes log in with their own role first.
  if (kind.noLogin) return [];
  return [["g.logged_in", s], ["g.on_page", s]];
}

function render(lines) { return lines.join("\n"); }
function renderSteps(indent, steps) {
  const out = [];
  for (const [kw, list] of steps) list.forEach((st, i) => out.push(`${indent}${i ? "And" : kw} ${line(st[0], st[1])}`));
  return out;
}

const stepText = ([k, slots]) => line(k, slots, false);
const estimate = (lines) => count(render(lines)) + 2; // + the blank line between parts

function feature(target) {
  const kname = pick(kindNames);
  const kind = KINDS[kname];
  let domains = kind.domains ?? (kind.editorOnly ? DOMAINS.filter((d) => d.editor) : DOMAINS);
  if (kind.needs) domains = domains.filter(kind.needs);
  const d = pick(domains);
  const s = (kind.base ?? base)(d);
  const ctxOf = (r) => (kind.ctx ? kind.ctx(d, s, r) : contextSteps(kind, d, s, r));
  const taken = new Set(kind.recipes);
  const pool = [...shuffle(kind.recipes), ...shuffle((kind.more ?? []).filter((r) => !taken.has(r) && taken.add(r)))];
  // Candidates, then as many as fit the target (estimated with the full context in every
  // scenario, so a Background only makes a feature shorter than planned).
  const cands = [];
  for (const r of pool) {
    if (cands.length >= MAX_SCENARIOS) break;
    const got = RECIPES[r](d, s);
    if (got) cands.push({ r, ...got });
  }
  if (!cands.length) return null;
  const story = kind.story ?? ["h.as", "h.want", "h.so"];
  let est = estimate([line(kind.head, s, false), ...story.map((k) => "  " + line(k, s, false))]);
  const scenarios = [];
  for (const x of cands) {
    const steps = [x.title, ...ctxOf(x.r), ...x.given, ...(x.pre ?? []), ...x.when, ...x.then, ...(x.when2 ?? []), ...(x.then2 ?? [])];
    const e = estimate(steps.map((st) => "    And " + stepText(st)));
    // Stop where the length lands closest to the target.
    if (scenarios.length && est + e / 2 > target) break;
    est += e;
    scenarios.push(x);
  }
  // A shared context goes to the Background (60%) or to each scenario. Scenarios that bring
  // their own context (API auth, recent files, crash recovery) rule out a Background.
  const ownCtx = (x) => x.ownCtx || (kind.api && ["api_unauth", "api_forbidden"].includes(x.r));
  const dropPage = (steps, x) => (needsPage(x) ? steps : steps.filter(([k]) => k !== "g.on_page"));
  // The Background keeps "I am on the page" only when every scenario wants it.
  const shared = scenarios.reduce((acc, x) => dropPage(acc, x), ctxOf(""));
  const useBackground = shared.length > 0 && chance(0.6) && !scenarios.some(ownCtx);
  const part = (fn) => { partKeys = []; const lines = fn(); return Object.assign(lines, { keys: partKeys }); };
  const parts = [part(() => {
    const head = [line(kind.head, s)];
    if (chance(0.8)) head.push(...story.map((k) => "  " + line(k, s)));
    return head;
  })];
  parts.head = 1;
  if (useBackground) { parts.push(part(() => [`  ${line("h.background", s)}`, ...renderSteps("    ", [["Given", shared]])])); parts.head = 2; }
  for (const x of scenarios) parts.push(part(() => {
    // With a Background that left the page out, scenarios that want it say it themselves.
    const page = ctxOf(x.r).filter(([k]) => k === "g.on_page");
    const ctx = x.ownCtx ? [] : useBackground ? (needsPage(x) && !shared.some(([k]) => k === "g.on_page") ? page : [])
      : dropPage(ctxOf(x.r), x);
    // A recipe Given that repeats the context (Background or this scenario's) is dropped.
    const said = new Set([...ctx, ...(useBackground ? shared : [])].map(stepText));
    const given = [...ctx, ...x.given.filter((st) => !said.has(stepText(st)))];
    const lines = [`  ${line(x.title[0], x.title[1])}`, ...renderSteps("    ", given.length ? [["Given", given]] : [])];
    if (x.pre) lines.push(...renderSteps("    ", [[given.length ? "Then" : "Given", x.pre]]));
    lines.push(...renderSteps("    ", [["When", x.when], ["Then", x.then]]));
    if (x.when2) lines.push(...renderSteps("    ", [["When", x.when2], ["Then", x.then2]]));
    return lines;
  }));
  return { kind: kname, domain: kind.auth || kind.global ? "app" : (d.one ?? d.app ?? d.game), parts };
}

// ---------------------------------------------------------------------------------------
const hf = await import(path.resolve(HYPERFIELD).replace(/\\/g, "/").replace(/^([A-Za-z]):/, "file:///$1:"));
const tok = hf.text.Tokenizer.fromJSON(fs.readFileSync(TOKENIZER, "utf8"));
const budget = CONTEXT - 2;
const count = (text) => tok.encode(text, { addSpecialTokens: false }).length;

const stats = { templates: Object.keys(STEPS).length, context: CONTEXT, min_tokens: MIN_TOKENS, requested: COUNT, attempts: 0, duplicate: 0, trimmed: 0, too_long: 0,
  kept: 0, by_kind: {}, by_domain: {}, scenarios: 0 };
const seen = new Set();
const units = [];
while (units.length < COUNT && stats.attempts < COUNT * 20) {
  stats.attempts++;
  // Targets run past the budget by a scenario or two: features with small pools rarely reach
  // the top, and the trim below brings overlong ones back under, which evens out the top bucket.
  const ft = feature(int(MIN_TOKENS, budget + 128));
  if (!ft) continue;
  let parts = ft.parts;
  const head = parts.head;
  let text = parts.map(render).join("\n\n");
  let tokens = count(text);
  while (tokens > budget && parts.length > head + 1) { parts = parts.slice(0, -1); text = parts.map(render).join("\n\n"); tokens = count(text); stats.trimmed++; }
  if (tokens > budget) { stats.too_long++; continue; }
  const key = text.toLowerCase();
  if (seen.has(key)) { stats.duplicate++; continue; }
  seen.add(key);
  stats.scenarios += parts.length - head;
  for (const p of parts) for (const k of p.keys) usage[k]++;
  stats.by_kind[ft.kind] = (stats.by_kind[ft.kind] ?? 0) + 1;
  stats.by_domain[ft.domain] = (stats.by_domain[ft.domain] ?? 0) + 1;
  units.push({ repo: "procedural", file: `${ft.kind}/${ft.domain}/${units.length}`, kind: ft.kind, domain: ft.domain, tokens, text });
}
stats.kept = units.length;
const toks = units.map((u) => u.tokens).sort((a, b) => a - b);
const hist = {};
for (const n of toks) { const b = Math.floor(n / 128) * 128; hist[`${b}-${b + 127}`] = (hist[`${b}-${b + 127}`] ?? 0) + 1; }
stats.tokens = { histogram: hist, total: toks.reduce((a, b) => a + b, 0), p10: toks[Math.floor(toks.length * 0.1)], p50: toks[toks.length >> 1], p90: toks[Math.floor(toks.length * 0.9)], max: toks.at(-1) };
stats.unused_templates = Object.entries(usage).filter(([, n]) => n === 0).map(([k]) => k);
stats.template_usage = usage;

fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, "units.jsonl"), units.map((u) => JSON.stringify(u)).join("\n") + "\n");
fs.writeFileSync(path.join(OUT, "stats.json"), JSON.stringify(stats, null, 2) + "\n");
writeGrammar(OUT, { generator: path.relative(process.cwd(), process.argv[1]).replaceAll("\\", "/"), steps: STEPS, usage, units, singular: SINGULAR });
const preview = Object.keys(KINDS).flatMap((k) => units.filter((u) => u.kind === k).slice(0, 2))
  .map((u) => `## ${u.file} (${u.tokens} tokens)\n\n\`\`\`gherkin\n${u.text}\n\`\`\`\n`).join("\n");
fs.writeFileSync(path.join(OUT, "preview.md"), `# Procedural Gherkin samples\n\n${preview}`);
const { template_usage, ...brief } = stats;
console.log(JSON.stringify(brief, null, 2));
