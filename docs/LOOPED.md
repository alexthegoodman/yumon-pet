# Looped core (depth sharing)

Config section `loop` for the dense decoder (`architecture: "decoder-only"`), implemented in
`src/brain/looped.rs`. Blocks `core[0]..=core[1]` run `passes` times. The blocks before the
core (the prelude) and after it (the coda) run once. Each pass reuses the same block weights,
so the loop adds no parameters and the record layout is unchanged; older checkpoints load as
before. It is the prelude / core / coda shape of Dory and Inkling (see Raschka's
[looped depth sharing](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/)
gallery page), with a fixed pass count. Nanbeige 4.2 reported two passes as the best trade-off.

```json
"loop": { "core": [2, 5], "passes": 2, "inject": "add_norm" }
```

| field | default | meaning |
|---|---|---|
| `core` | required | first and last looped block (inclusive) |
| `passes` | 2 | times the core runs (1..=8; 1 = the plain model) |
| `inject` | `add_norm` | how the prelude output e re-enters before passes 2.. |

`inject` (x = state after the previous pass, e = residual entering the core on pass 1):

- `none`: x goes straight back in.
- `add`: x + e.
- `add_norm`: x + e rescaled per token to the RMS of x. This is a parameter-free stand-in
  for Dory's add-then-L2-normalize, and it keeps the stream at the scale the core saw on
  pass 1.

N-Grammer, Engram and a residual JL map each sit before a block. They may sit at `core[0]`
(they then run once, before the loop), in the prelude or in the coda, but not inside the core
(validation error). Per-block JL ffn/attention maps and attention gates belong to their block
and are reused on every pass. Each (block, pass) has its own KV cache slot, so cached decoding
needs `n_layers + (passes - 1) * core_len` slots. `forward_probe` (wir_decoder) refuses looped
models.

`train_code --loop PxA-B[:inject]` (e.g. `2x2-5`, `3x2-5:add`) or `--loop none` overrides the
config, so the same-parameter baseline uses the same file and seed. Run names gain
`_loop<P>x<A>-<B>` (plus `_add` / `_none` when not `add_norm`).

## Recommended config

`configs/yumon-dec-base-pretrain-jl-ffn64-ngram-gated-engram-loop-local.json`: the sunrise-like
8 x 128 decoder with prelude 0-1 (N-Grammer before 0, Engram before 1), core 2-5 x 2 and
coda 6-7, so 12 block applications from 8 blocks. The memories are shrunk so they are closer in
size to the blocks: N-Grammer only before block 0 (557k), and Engram with 4 heads and 16,384
rows (2.14M, down from 21.19M with two layers of 8 heads x 40,960). Total 6.63M parameters.

Step time, `train_code` on the Intel UHD 770, batch 16, context 256, the first 250 batches
(timed from the 50-batch progress lines):

| arm | s per 50 batches |
|---|---|
| `--loop none` (8 applications) | 64-66 |
| loop 2x2-5 (12 applications) | 72-82 |

The blocks are not the whole step (the 8192-row tied head, Engram and N-Grammer run once), so
1.5x block applications cost roughly 1.1-1.25x per step here.

## Comparisons to run

- Same parameters: `--loop none` on the same config.
- Same compute: 12 distinct blocks, no loop (`n_layers: 12`, coda layers shifted).
- Inject: `--loop 2x2-5:none` and `:add` against `add_norm`.

Tests: `looped_core_schedule_cache_and_metadata` (decoder_model.rs) checks that one pass equals
the plain model, that a whole-stack loop with no injection equals the plain model with its blocks
repeated, and that cached logits match the full forward for each inject mode and with N-Grammer,
Engram, a residual JL map and gates. It also checks that no weights are added, that gradients
reach every block under BalancedCheckpointing, and that `loop` round-trips in metadata.
`looped::tests` covers parsing, the step order and validation. Smoke runs only; real runs are
Alex's.
