# Growing a decoder

`grow_dec` (src/brain/grow.rs) copies a trained decoder into a wider / deeper shape that starts
out computing the same logits, so a fine-tune gets more capacity without retraining the base.

```
cargo run --release --bin grow_dec -- --from <base dir> --config <fine-tune config> --out <dir> [--new-blocks 4,9]
```

The target shape (`embed_dim`, `attn_heads`, `ff_dim`, `n_layers`, `ngram`, `engram`, `loop`)
comes from the fine-tune config; point that config's `init_checkpoint` at `--out`. The base's
`max_seq_len` is kept (the fine-tune may extend it). Parity runs `--count` texts of `--samples`
and fails if the mean next-token loss differs by more than `--loss-tolerance` (0.05).

## Rules

- Width grows by attention heads at the same head width (RoPE and the score scale depend on it).
- The base's residual dims sit at the front of each N-Grammer chunk. Writers to the residual
  (embed_in, o, w2, N-Grammer out, Engram value/key) get zero columns for the new dims, so
  those dims start at zero; RMSNorm gains over the residual are scaled by sqrt(W / W').
- Readers (q, k, v, gate, w1, head_down, Engram conv) get fresh weights on new dims.
- New heads: fresh q/k/v/gate, zero rows in o. New MLP units: fresh w1, zero w2 rows.
- N-Grammer: centroids x sqrt(dh'/dh) (same argmin), bigrams x sqrt(dh'/dh) with the norm
  gain x sqrt(dh/dh') (same values, eps included), small random `out` rows for the new
  bigram dims so they get gradients.
- Engram: key_norm gain unchanged (rms and sqrt(W) scale cancel), query/conv norm gains scaled.
- `--new-blocks` are identity (zero o and w2); ngram/engram layers and the loop core must be
  the base's mapped to the new indices (new blocks may extend the end of the core).
- The token table width must stay the same, and a factorized base needs a factorized target
  (table 256 rules out width 256).

Tests: `cargo test --release --lib grow::` (width, ff, depth inside the loop core, cached
decoding; new zero weights get gradients).

## Asset 3D v3 (2026-12-03)

Base yumon-gherkin-proc-512-maxfly (10.38M) grown to:

| config | width / heads / ff | params | parity on gherkin-3d-v3-test (8 samples) |
|---|---|---|---|
| `configs/studio/yumon-studio-asset-3d-v3-w192.json` | 192 / 12 / 768 | 12.94M | 7/8 exact (max diff ~5e-5); one 512-token sample differs at 70 positions; mean loss 5.4214 -> 5.4176 |
| `configs/studio/yumon-studio-asset-3d-v3-w384.json` | 384 / 24 / 1536 | 25.78M | 8/8 exact (max diff 2.7e-4), mean loss 5.4214 = 5.4214 |

Grown checkpoints: `checkpoints/yumon-gherkin-proc-512-maxfly-w192`, `-w384`. The w192 mismatch
only shows at 512 tokens with 12 heads; w384 at the same lengths is exact, so it may be the
attention kernel rather than the remap (not investigated).
