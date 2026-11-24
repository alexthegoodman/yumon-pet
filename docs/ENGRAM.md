# Engram layers

Config section `engram` for the dense decoder (`architecture: "decoder-only"`), implemented in
`src/brain/engram.rs` after [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)
`engram_demo_v1.py`. It is separate from `ngram` (docs/NGRAMMER.md) and both can be set: the
N-Grammer looks up bigrams of *latent* cluster ids of the residual, Engram looks up hashed
2..N-grams of the *surface* token ids.

```json
"engram": { "layers": [1, 4], "max_ngram": 3, "heads": 8, "head_dim": 16,
            "table_rows": 40960, "kernel": 4, "seed": 0 }
```

| field | default | meaning |
|---|---|---|
| `layers` | `[1]` | blocks each layer sits before (the demo uses 1 and 15 of 30) |
| `max_ngram` | 3 | orders 2..=max_ngram are looked up (2..=5) |
| `heads` | 8 | hash heads per order |
| `head_dim` | 16 | width of a table row; lookup width = (max_ngram - 1) x heads x head_dim |
| `table_rows` | 40960 | rows per head, rounded up to distinct primes (demo: 5 x vocab) |
| `kernel` | 4 | short conv kernel; dilation = max_ngram |
| `seed` | 0 | hash multipliers; layer l uses seed + 10007 l |

## Layer

1. For each order n, `mix = t[0]*m0 ^ t[-1]*m1 ^ ... ^ t[-(n-1)]*m(n-1)` (odd multipliers per
   layer); head j reads row `mix mod p_j` of its own table (p_j distinct primes). Tokens before
   the sequence start are PAD (0).
2. The rows of all orders and heads are concatenated (`memory`).
3. Gate: `sigmoid(signed_sqrt(<norm(key_proj(memory)), norm(x)> / sqrt(width)))`, one scalar
   per position, from the residual stream x before the block.
4. `value = gate * value_proj(memory)`; output `value + silu(conv(norm(value)))` with a
   depthwise causal conv, added to x.

Differences from the demo: one residual stream (the demo has 4 hyper-connection streams, each
with its own key projection and norms), no tokenizer compression (yumon_bpe already
lowercases), bias-free projections, and `value_proj` starts at zero, so a fresh layer is a
no-op and arms start from the baseline's function. The demo's table init N(0, 1) is kept.
The demo file is forward-only, so tables train under the run's AdamW like everything else.

Hashing runs on the device in i32 (the WGPU Int type). Multipliers are below
i32::MAX / vocab (vocab rounded up to a power of two), so products never overflow and XOR
stays non-negative. `mix mod p` is computed as `mix - (mix / p) * p`: Burn 0.20's Int
`remainder` on WGPU is wrong for large values (1,569,846,105 mod 101 gave -26; integer `div`
is exact). The unit test compares the device hash with an i64 reference.

## Use

- `train_code --engram 3x8x16@1,4` / `--engram none` overrides the config's arm
  (`N[xH[xD]][@L1,L2]`; keeps its table_rows, kernel and seed).
- Run names gain `_engram3x8x16_r40960_at1-4` (`_k`, `_s` when kernel/seed differ); resuming
  checks the config matches. An `engram` arm seeds the backend like `jl`/`ngram`.
- Cached generation carries each layer's last max_ngram - 1 token ids and last
  (kernel - 1) x max_ngram conv inputs in the `KvCache`; tests check cached logits equal the
  full forward.
- Checkpoints: `engram` is the last record field and a metadata key; the previous full layout
  is `Relu2DecBrain`, so older checkpoints load.
- Weights: `YumonDecBrainConfig::engram_param_count()`, included in `param_count()`. Per layer
  about `sum(p_j) x head_dim + 2 x lookup width x width`; the defaults at width 128 are
  10.59M per layer, almost all table.
- Config: `configs/yumon-dec-base-pretrain-jl-ffn64-ngram-gated-engram-local.json` (the local
  gated N-Grammer config plus Engram before blocks 1 and 4: 26.80M params, 21.19M of them Engram).
- Not ported to python-train or Hyperfield.

Smoke run (2026-11-24, UHD 770): that config with `overfit_samples` 32, batch 8: loss avg
8.78 -> 7.10 over two epochs, resumed for a third (5.95, val 4.92). No real training yet.
