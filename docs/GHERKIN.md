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
