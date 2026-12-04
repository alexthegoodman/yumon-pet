# DeepCrossAttention (DCA)

Config section `dca` for the dense decoder (`architecture: "decoder-only"`), implemented in
`src/brain/dca.rs`. After Heddes et al. 2025, "DeepCrossAttention: Supercharging Transformer
Residual Connections" (arXiv 2502.06785, ICML 2025; Google Research blog 2026-11-23).

A plain residual stream feeds every block the equal-weight sum of all earlier outputs. DCA keeps
the outputs apart as a stack G and lets each block build its attention inputs from its own mix of
depths, with separate mixes for queries, keys and values.

```json
"dca": { "k": 2, "prelude": true }
```

| field | default | meaning |
|---|---|---|
| `k` | required | most recent block outputs kept as their own entries (1..=16) |
| `prelude` | false | keep the state entering the looped core (pass 1) as an entry; needs `loop` |
| `score_norm` | true | RMS-normalize each entry inside the score (false = the paper's raw score) |

## Mechanism

Stack per token (k-DCA, the paper's "first and last-k"): the input (embeddings plus anything a
layer before block 0 adds), the prelude entry if kept, the sum of older block outputs, and the last
k outputs newest first. Absent entries are zeros, so each slot always means the same thing.

Each mix is GRN-v3: `mix(G) = sum_i G_i * (b_i + relu(w . norm(G_i)))`, b [slots, width] static per
feature, w [width] an input-dependent score per entry and token. Per block application:

- q, k and v come from three mixes, each through the block's `attn_norm`; the attention gate reads
  the query's.
- The MLP's residual base is the query mix plus attention.
- The block pushes attention + MLP onto the stack as its newest entry; the oldest of the last k
  joins the middle sum.
- A last mix replaces the stream before the final norm.

N-Grammer and Engram layers run on the plain stream (the stack's sum) and their change joins the
newest entry. Mixing is per token, so the KV cache is unchanged.

Init: b = 1 (0 for the prelude entry, which repeats the others), so the model starts as the plain
residual stream. The paper starts w at 0; here w ~ N(0, 1e-3), because Burn's relu backward is 0 at
exactly 0 (`relu_backward` masks `output <= 0`) and a zero w would never move. `score_norm` is our
deviation too: the tied embedding entry (std 0.02) and the middle sum differ in scale by orders of
magnitude, and raw dot products would mostly score the large entries.

## Loops

Every loop step (block, pass) has its own three mixes, so the passes of a shared core can read depth
differently. DCA replaces loop injection: `loop.inject` must be `none`. `prelude: true` gives every
later pass the core's input as an entry, which is what injection did by hand, but learned per step.

## Cost

3 mixes per block application + 1, each `(slots + 1) * width` weights: 0.2% of the model.

`train_code` on the Intel UHD 770, `yumon-wavebird-64m-dca.json` with `overfit_samples: 100`,
batch 2, context 512, batches 10-50: 1.42 s/batch with `--dca none`, 1.70 with DCA (+20%; the
paper reports 8.14 -> 5.39 batches/s at k = 2). Losses match the baseline for the first 50 batches,
as expected from the plain-residual start at LR 3e-5.

## Use

- `train_code --dca K[+prelude][+raw]` (e.g. `2+prelude`) or `--dca none` overrides the config, so
  the baseline uses the same file and seed. Run names gain `_dca<k>[p][_raw]`.
- Retrofit: `init_checkpoint` with a base that has no `dca` adds fresh mixes (`with_dca`). The base's
  loop must already use `inject: none`.
- Record: mixes are `YumonDecBrain.dca`, the last field; older checkpoints load as `EngramDecBrain`.
  Metadata gains `dca`.
- Export: `export_dec_safetensors` writes the mixes as `dca.N.b` / `dca.N.w` and `"dca"` in
  config.json; hyperfield `examples/yumon/model.ts` runs them (`DcaStack`). The names do not end in
  `weight`, so `quantize:yumon` leaves them f32.
- Not supported: residual JL maps (width changes mid-stack), `forward_probe` / wir_decoder,
  `grow_dec`, python-train.
- `train_code --check` now prints the decoder's parameter count.

## Configs

| config | params | Engram | DCA | block applications |
|---|---|---|---|---|
| `configs/decoder-base/yumon-wavebird-128m-dca.json` | 128.45M | 60.65M | 0.26M | 28 |
| `configs/decoder-base/yumon-wavebird-64m-dca.json` | 63.73M | 30.87M | 0.15M | 22 |

The 128M is wavebird (16 x 512, core 4-9 x 3) with `inject: none` and `dca {k: 2, prelude: true}`.
The 64M is 12 x 384, core 3-7 x 3, Engram before blocks 2 and 8 with 16,384 rows, for local training.

## Comparisons to run

Same config with `--dca none` vs DCA, compared at matched batches (val loss every few thousand
batches). DCA should not differ early: it starts as the plain stream, and at LR 3e-5 the mixes move
slowly. Watch the b and w values of a few mixes to see whether they leave 1 / 0 at all.
