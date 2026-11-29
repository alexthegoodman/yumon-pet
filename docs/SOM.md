# Torus codebooks: a self-organizing N-Grammer and Engram SOM heads

Idea 1 of docs/SOL.md, in the form that reuses what the decoder already has. The
N-Grammer's cluster ids become a self-organizing map on a 2D torus, so nearby ids stand
for similar inputs. Engram then reads n-grams of *coarse blocks* of that map, so similar
n-grams land on the same row on purpose instead of colliding at random.

## N-Grammer `torus`

```json
"ngram": { "layers": [0], "num_clusters": 32, "heads": 4,
           "torus": [8, 4], "sigma": [4, 0.5], "sigma_until": 0.25 }
```

- Each head's ids sit on a `rows x cols` torus, `id = row * cols + col`, `rows * cols =
  num_clusters`.
- The centroid loss becomes `sum_j w(id, j) |c_j - h|^2 / dh`, where `w` is a Gaussian of
  the torus distance from the winning id, normalised per row (`som_kernel`). The winner
  stays the plain argmin, and `h` stays detached, so only centroids learn from it.
- `sigma` shrinks geometrically from `start` to `end` over the first `sigma_until` of
  training and stays at `end` after. Default `[max(rows, cols) / 2, 0.5]` over 0.5. The
  trainer passes `progress` through `forward_train_at` -> `forward_aux_at`; every other
  forward (validation, generation, `forward_aux`) uses the end radius, which only affects
  the auxiliary loss value.
- As sigma -> 0 the loss is exactly the old winner-only loss (`som_loss_reduces_to_plain`).
  A run with `"sigma": [0.01, 0.01]` is therefore an unordered control on the same lattice.
- Training only: the forward pass, the record and the exports are unchanged. Run names
  gain `_som8x4` (plus `_sig..`/`_until..` when set).

## Engram `som`

```json
"engram": { ..., "som": [{"order": 3, "coarsen": 2}, {"order": 4, "coarsen": 2}] }
```

- Each key reads one lookup per N-Grammer head. The torus is cut into `coarsen x coarsen`
  blocks (`SomGrid::coarse_map`), and the key is the n-gram of block ids,
  `sum_k cell[t-k] * (cells + 1)^k`. Cell `cells` stands for "before the sequence".
- If `(cells + 1)^order <= table_rows` the rows are exact (dense, no collisions).
  Otherwise the key is taken mod the first prime above `table_rows`. With an 8 x 4 torus
  and coarsen 2 (8 blocks): order 3 = 729 rows, order 4 = 6,561 rows, both dense.
- Hashing fine ids would throw the locality away (neighbours go to unrelated rows).
  Coarsening is what makes similar n-grams share a row.
- Codes come from the latest N-Grammer layer at or before the Engram layer (validated).
  The rows follow the hash heads' rows in the same table, and `key_proj`/`value_proj` read
  the wider memory, so the record layout is the same as plain Engram. The KV cache carries
  the last `max order - 1` cluster ids (`EngramState.codes`).
- With the N-Grammer at layer 0, ids are a function of the token (after `embed_in`), so a
  trained model's SOM keys are token-cluster n-grams and could be precomputed per token.
- Run names gain `_som3c2-4c2`.

## Configs

- `configs/yumon-shinebird-torus-local.json`: shinebird with the torus only (step 1, A/B vs
  `yumon-shinebird-local.json`). Same parameter count.
- `configs/yumon-shinebird-torus-engram-local.json`: plus Engram SOM heads at both Engram
  layers (step 2, A/B vs the torus config). 4.40M parameters vs about 3.44M for shinebird.
  The 4-gram tables are most of that (2 layers x 4 heads x 6,561 rows x 16).

## Not done

- python-train (`dec_model.py`) has neither the torus nor Engram. Its `NgramConfig(**ng)`
  raises on the `torus` key, so a pod run fails loudly instead of silently training without it.
- `export_dec_safetensors` exports `engram.som` and the torus; hyperfield `examples/yumon/model.ts` runs them (`SomEngram`). The SOM rows are not precomputed per token.
- `--ngram` / `--engram` CLI overrides parse the short spec, so they drop `torus` and `som`.
- No ordering metric is logged during training (neighbour vs mean centroid distance, as in
  `som_orders_the_codebook`: 0.44 SOM vs 1.04 plain on a synthetic torus).
- No neighbour-smoothed bigram lookup in the N-Grammer itself.

## Tests

`cargo test --release --lib -- ngram engram som`: config/tag/schedule, torus distance and
kernel, coarse cells, sigma -> 0 equals the plain loss (value and gradient), SOM ordering on
a synthetic torus, Engram SOM keys (same blocks share rows, first-position cell, chunk
history), and the decoder param count / no-op / cached = full / roundtrip suite with two
SOM configs. A 32-sample smoke run of the engram config trained, validated and generated.
