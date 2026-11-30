# Gherkin fine-tune

Fine-tunes the `checkpoints/runpod/loop1` decoder (looped core 2-8 x2, N-Grammer @0, Engram @1,
elementwise gates, `yumon_bpe`, context 256) on Gherkin feature files only. Step definitions
and system code in the dataset are not used.

## Data

`data/GivenWhenThen.json`: 2,289 records (feature file + step definitions + code) from 756 repos
(java 1,755, nodejs 380, ruby 154). The same feature file shows up once per step-definition file,
so only 1,746 features are unique. One is non-English (`# language: af`) and is skipped.

`scripts/gherkin/prep.mjs` (Node, counts tokens with hyperfield's tokenizer, same counts as
Rust) normalizes CRLF, tabs and trailing whitespace, then:

- a feature under 254 tokens is one sample (1,235 features);
- a longer one (510) is split at scenario boundaries (`Scenario`, `Scenario Outline`,
  `Scenario Template`, `Example`, `Rule`, with their tags and comments). Each part repeats the
  header (Feature, description, Background) and packs as many whole scenarios as fit. If header
  plus one scenario is too long, the scenario gets only the `Feature:` line (256 times). If even
  that is too long, the scenario is dropped (266, mostly big `Examples` tables);
- parts under 24 tokens (2) and duplicate parts (20) are dropped.

Result: 2,347 samples, 354,547 tokens (p50 153, p90 234), from 1,661 files. `yumon_bpe`
lowercases, so the model reads and writes lowercase Gherkin.

## Commands

```
node scripts/gherkin/prep.mjs --in data/GivenWhenThen.json --out training-cache/gherkin
cargo run --release --bin cache_samples -- --files training-cache/gherkin/units.jsonl \
  --kind pseudo-code --output training-cache/gherkin/samples.bin --max-seq-len 256 --force
cargo run --release --bin train_code -- --config configs/yumon-gherkin-loop1.json --check
cargo run --release --bin train_code -- --config configs/yumon-gherkin-loop1.json
```

`--kind pseudo-code` is the generic "one `{text, repo, file}` JSONL record = one whole plain-text
sample" loader, so validation holds out whole feature files (`repo/file`). Outputs of prep:
`units.jsonl`, `preview.md`, `stats.json`.

`configs/yumon-gherkin-loop1.json` copies loop1's architecture, batch 4, 4 epochs, LR 1e-4 ->
1e-5, validation 3% (2,261 train / 86 held out, 566 batches per epoch), out_dir
`checkpoints/yumon-gherkin-loop1`. `eval_stage: "gherkin"` uses `gherkin_eval_prompts()` in
train.rs (6 feature/scenario openings not in the dataset) as plain continuations with no chat
separator.

## Smoke test (2026-11-27)

`overfit_samples: 24`, 1 epoch, out_dir in a temp dir: loads loop1, trains 6 batches,
validates, runs the eval prompts and saves. Val loss on the 24 samples 3.80 (top-3 50%). After 6
steps the replies are still chat-style (`yumon: ...`). The full run has not been done yet.

## Procedural Gherkin (2026-11-27)

The real set is full of tables, tags, outlines and one-off phrasing. `scripts/gherkin/generate.mjs`
writes plain features from a closed set of 260 line templates (`STEPS`: feature headers, user
stories, scenario titles, Given/When/Then bodies with `{slot}`s). The keyword (Given/When/Then/And)
is picked by position. No tables, Scenario Outlines, tags or doc strings.

- 17 domains (task, contact, invoice, product, order, employee, event, project, ticket, article,
  note, booking, expense, customer, team, supplier, document), each with fields (the first field is the
  name and is required; kinds text/textarea/email/phone/number/date/url/select/checkbox), example values,
  an optional unique field, an attachment and an `editor` flag. Recipe, vehicle, playlist and course
  are left out for the eval prompts.
- Recipes per feature kind: form (create, required, invalid format, edit, cancel, upload, unsaved
  changes, save disabled, clear, tab focus), list (search, no results, filter, sort, pagination,
  empty state, delete/cancel with dialog, open, status), manage (mix), toolbar (save, undo/redo,
  selection-gated buttons, bulk delete, export, tooltip, shortcut, overflow menu, archive, duplicate,
  refresh), editor (bold/italic/underline, insert link), permissions, navigation (sidebar,
  breadcrumb, 404, mobile menu, dismiss message), settings, sign in, sign up, password reset, and
  CRUD API (POST/GET/list/pagination/filter/sort/PUT/PATCH/DELETE, 400/401/403/404/409/429).
- Each feature: header, user story (80%), optional Background (60%, shared login/page or API
  context), 2-4 scenarios; trailing scenarios are dropped until it fits 254 tokens; exact
  duplicates are dropped. Form fills are shuffled. `stats.json` lists template usage (counted
  on kept text) and `unused_templates` (empty).

Default run (`--count 12000`, seed 4815162342 % 2^32): 12,000 features, 22,779 scenarios,
2.44M tokens (p50 208, p90 244). Small kinds hit their ceiling of distinct features (settings 133,
signup 97, reset 22). Validation holds out random features, not whole domains.

```
node scripts/gherkin/generate.mjs --out training-cache/gherkin-proc --count 12000
cargo run --release --bin cache_samples -- --files training-cache/gherkin-proc/units.jsonl \
  --kind pseudo-code --output training-cache/gherkin-proc/samples.bin --max-seq-len 256 --force
cargo run --release --bin train_code -- --config configs/yumon-gherkin-proc-loop1.json
```

`configs/yumon-gherkin-proc-loop1.json`: init loop1, batch 4, 2 epochs (11,760 train / 240
held out, 2,940 batches per epoch), LR 1e-4 -> 1e-5, `eval_stage: "gherkin-proc"`
(`gherkin_proc_eval_prompts`: openings on the held-out domains). Smoke run (64 samples, 16
batches, 74 s on UHD 770): val loss 2.56, top-3 68%; replies still chat-style after 16 steps.

## Game logic (2026-11-29)

A specialist fine-tune for one domain: Gherkin that *defines* a small 2D game instead of testing
an app. The Background is the world (arena, view, player, the things in it and how they move);
each Scenario is one rule (When = trigger, Given = guards, Then = effects). Indie Machine's
`/free-ai/game-logic` compiles it to TypeScript and plays it (indie-machine `lib/gherkin-game`).

`scripts/gherkin/game_logic.mjs` holds the closed template set (122 templates, 86 step lines),
the noun pools and nine archetypes: collect, dodge, catcher, shooter, chase (power-ups), platformer
(side view, gravity, jump), breakout, keys and doors, survival. Rules are shuffled after each
archetype's fixed ones and optional ones are dropped, so features vary. Importing the file only
defines `STEPS`, `SINGULAR`, the closed slot lists, `pluralize`/`singularize`, `ARCHETYPES` and
`EVAL_PROMPTS`; it generates only when run. Nouns must round-trip through `singularize` (checked
at load). `--themes test` uses TEST pools that share no noun or game name with TRAIN (lantern,
beetle, comet, martian, ...). Every template the generator uses is compiled by Indie Machine
(`node tests/gherkin-game.test.mjs` there: all 10,400 features, 0 unmatched lines).

```
node scripts/gherkin/game_logic.mjs --out training-cache/gherkin-game --count 10000
node scripts/gherkin/game_logic.mjs --out training-cache/gherkin-game-test --count 400 --themes test --seed 7
cat training-cache/gherkin-proc-512/units.jsonl training-cache/gherkin-game/units.jsonl > training-cache/gherkin-mixed/units.jsonl
for d in gherkin-game gherkin-game-test gherkin-mixed; do
  cargo run --release --bin cache_samples -- --files training-cache/$d/units.jsonl --kind pseudo-code \
    --output training-cache/$d/samples.bin --max-seq-len 512 --force
done
```

Train set: 10,000 features, 3.77M tokens (p50 379, p90 466, max 510), 1,111 or 1,112 per archetype,
no duplicates, every template used. Test set: 400 features from the TEST pools (seed 7).

Runs (both init `checkpoints/yumon-gherkin-proc-512-maxfly`, same shape, batch 8, 2 epochs,
LR 1e-4 -> 1e-5, validation 3%, `eval_stage: "gherkin-game"` = `gherkin_game_eval_prompts()`,
eight openings with TEST nouns only):

- `configs/yumon-gherkin-game-maxfly.json`: the specialist, game logic only. 9,700 train / 300
  held out, 1,213 batches per epoch. out_dir `checkpoints/yumon-gherkin-game-maxfly`.
- `configs/yumon-gherkin-mixed-maxfly.json`: the control, the old procedural Gherkin plus the same
  game logic (22,000 features), so the generalist sees every game feature as often as the
  specialist. 21,340 / 660, 2,668 batches per epoch. out_dir `checkpoints/yumon-gherkin-mixed-maxfly`.

Both pass `train_code --check`. Neither has been trained.

Comparing them on the same data (the runs' own validation splits differ):

```
# Held-out loss / top-1 on the 400 TEST-pool features (writes eval.json; --eval-cache is new)
cargo run --release --bin export_dec_safetensors -- <run dir> <out dir> --eval-cache training-cache/gherkin-game-test/samples.bin
# Does what it writes compile? Scores every eval round of the run's inference log
# (indie-machine; lines matched to a template, rules, features with no unmatched line)
node ../indie-machine/scripts/score-game-logic-log.mjs checkpoints/yumon-gherkin-game-maxfly checkpoints/yumon-gherkin-mixed-maxfly
```

For the page: export the specialist with `export_dec_safetensors`, quantize to int4 (hyperfield
`npm run quantize:yumon`) and upload to Blob `yumon/gherkin-game-maxfly-int4/`.
