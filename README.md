# Yumon

Yumon Pet is a conversational desktop companion. Yumon Code trains on Rust code
with and without doc comments.

### Quick Start

If you are retraining Yumon Talk MoE:

> [!NOTE]
> Update your data sources in `src/brain/train.rs` (function `stage_data_loader`) first if needed.

#### 1. Regenerate base samples with turn 0 and "Human: " prefix
```sh
cargo run --release --bin cache_samples -- --max-seq-len 1024
```

#### 2. Build the data-driven 4k vocabulary & tokenizer

Note: still has some semantic redundancy and needs to be semantically deduped more effectively.
Once fully deduped, more tokens will be available for rich encoding.

```sh
cargo run --release --bin build_kilo_vocab
```

#### 3. Regenerate the compressed sample cache
```sh
cargo run --release --bin cache_yumon_talk -- --vocab training-cache/kilo_talk_vocab.json --output training-cache/kilo_talk_samples.bin --max-seq-len 1024 --force
```

The cache is sorted easiest first and prints mean features per difficulty decile.
To train without the hardest deciles, set `"drop_hardest_deciles": 2` in the training
config (keeps the easiest 80%, before the validation split; run names gain `_drophard2`).

#### 4. Refresh the n-gram decompressor
```sh
cargo run --release --bin build_decompressor
```

#### 5. Start training
```sh
cargo run --release --bin train_code -- --config configs/yumon-talk-moe.json
```

### For Distribution

Windows: Run the `scripts/package_release.ps1` script in PowerShell.

## Train and deploy Yumon Code

Run these from the repository root with the original buckets, tokenizer and
saved comment journals already prepared.

Check `docs/commands.md` for more details.

1. Train the tokenizer and prepare matching training caches:

   ```sh
   cargo run --release --no-default-features --bin train_bpe
   ```

2. Build the Rust books pretraining stage with the new tokenizer:

   ```sh
   cargo run --release --no-default-features --bin cache_samples -- --code-config training-cache/code_tokenizer_retrained/config.json --rust-docs
   ```

3. Build the Docker image:

   ```sh
   docker build -t alexthegoodman/yumon-code:latest .
   ```

4. Push the image:

   ```sh
   docker push alexthegoodman/yumon-code:latest
   ```

Docker automatically copies the new bundle from
`training-cache/code_tokenizer_retrained` and validates it during the build.
Launch the image on RunPod with persistent storage at `/workspace`; training
starts automatically.

To train locally with the same prepared bundle and regimen as RunPod, run this
from the repository root after step 1:

```sh
cargo run --release --no-default-features --bin train_code -- --config training-cache/code_tokenizer_retrained/config.json --require-curriculum
```

The bundle's `config.json` uses local tokenizer/cache paths and the same model,
training settings and balanced documented/undocumented curriculum as Docker's
`docker-config.json`. Set `out_dir` in the bundle's `config.json` to your local
checkpoint directory before launching; it inherits the preparation config's
output root. 

Optional `cuda-training` selects RunPod's CUDA/FP32 backend on Windows too;
omit it to use WGPU on Windows. Append `--check` to validate the bundle without
starting training.

Configure tokenizer and model settings in
[configs/yumon-code.json](configs/yumon-code.json). With `docs` set, epoch 1
trains only on the official Rust books (see
[Rust books stage](docs/commands.md#code-rust-books-pretraining-stage); rebuild
it after step 1). The code curriculum then uses low, adds mild, and adds
moderate from its third epoch onward. `pretrain_code` pretrains on all of
`code.bin` instead, or on `pretrain_cache` (`code_long.bin`, 2048 tokens in
`yumon-code-moe-lite.json`) for a longer context, with `pretrain_min_tokens` packing
short neighbouring items into blocks of at least that size; see
[code pretraining](docs/commands.md#code-code-pretraining-at-a-longer-context). Each tier
has equal documented and distinct undocumented samples. Tokenizer fitting
excludes validation files. Existing artifacts are preserved; use a new output
directory for subsequent tokenizer runs.

See the [command reference](docs/commands.md) for first-time data preparation,
validation, alternate configs, Pet apps and smoke tests. Details:
[comment generation](docs/synthetic-code-comments.md),
[complexity scoring](docs/code-complexity.md),
[RunPod sizing](configs/runpod-h100.md).

### Loss diagnostics, overfit check and reference model

The terminal/PNG chart plots loss log-log (raw points dim, EMA over them) with LR
and top-3 on their own panels, and writes a `.csv` beside the PNG. Every
`heatmap_every` steps (config, default 250, 0 = off) the run folder's `heatmaps/`
gets `batch_*.png` (sample x position, colored by token loss), `position_loss_*`,
`token_loss_*` (loss by token id sorted by frequency, plus cumulative loss share)
and `tokens_*.html` (held-out text colored token by token).

`overfit_samples: N` trains on N fixed low-tier sequences with dropout 0 and a
constant `first_lr`; it checks the label shift at startup and prints a verdict
(below 0.1 expected, above 1 suggests a shift, masking or padding bug):

```sh
cargo run --release --bin train_code -- --config configs/yumon-code-overfit.json
cargo run --release --bin train_code -- --config configs/yumon-code-overfit-reference.json
```

`"architecture": "reference"` selects `reference_model.rs`, a baseline built only
from stock `burn::nn` modules (`TransformerEncoder` with a causal mask, learned
positions, LayerNorm; no flash attention or RoPE). Same overfit config, so the two
curves are directly comparable.

### Adaptive learning-value loss (experimental)

An optional `adaptive_loss` config section ([design](docs/ADAPTIVE_LEARNING.md),
`src/brain/adaptive_loss.rs`) weights each target's CE by
`(1 - lambda) + lambda * w_v`. Here `w_v` comes from per-token difficulty, learning
progress and confidence, and is clipped to `[min_weight, max_weight]`. Weights
update every `statistics_interval_steps` from detached losses of completed windows.
`lambda` is 0 for `warmup_fraction` of the steps, then ramps over `ramp_fraction`.
The loss is still divided by the supervised token count, and MoE aux losses are
unchanged. Without the section, training is unchanged.

Modes: `disabled` (plain CE, same stats and logs: the baseline), `difficulty`,
`difficulty_progress`, `frequency` (inverse smoothed-count control) and `context`.
`context` keys the statistics by (occurrence context, token). Each target is
labelled `code_symbol`, `code_novel`, `code_copy`, `comment_novel` or
`comment_copy`, where a copy is a token id seen earlier in the same sequence.
Sparse keys shrink toward their category's mean. Each mode gets its own run folder
(`_alw_<mode>`). The backend is seeded from `seed` when the section is present.
State resumes from `adaptive_loss.bin`. Per window, `adaptive_loss.jsonl` logs
standard vs. weighted CE, CE and applied weight by context, mean effective weight,
weight/difficulty/progress quantiles, weight by training frequency, grad norm,
tokens/s and CPU overhead. Every validation pass logs unweighted CE by training
frequency and by context. Charts, metadata and `val_loss` always use unweighted CE.

`configs/yumon-code-moe-mini-adaptive.json` is set up for quick testing: `context`
mode with no warm-up or ramp (weights stay at 1 until the first 50-step window
closes), beta 0.9, kappa 10, gamma 1 and lambda 0.5.

```sh
for mode in disabled context difficulty_progress; do
  cargo run --release --bin train_code -- --config configs/yumon-code-moe-mini-adaptive.json --adaptive-mode $mode
done
```

### Adaptive depth with expert tiers (experimental)

An optional `adaptive_depth` section ([design](docs/ADAPTIVE_DEPTH.md),
`src/brain/adaptive_depth.rs`) splits the MoE layers into tiers such as easy,
medium and hard. Each tier has its own `layers`, `top_k` and `experts` groups
(`count` x `ff_dim`, mixed sizes allowed), plus a target `capacity`: the share of
tokens that should reach it. Every token runs the first tier. Before each later tier
a per-token gate decides whether that position goes on. Exited positions keep their
hidden state, stay visible to attention and skip the deeper experts. A budget loss
(`budget_loss_weight`, default 0.1) keeps the share reaching each tier near its
capacity. When the section is present it replaces `num_experts`/`top_k`/`ff_dim`,
and tier layers must add up to `n_layers`. Run names use `MoeDepth_<tiers>`.
`adaptive_depth.jsonl` and the console log the share of tokens reaching each tier.
Checkpoints from before this change still load.

```sh
cargo run --release --bin train_code -- --config configs/yumon-code-moe-mini-depth.json
```

### Experimental optimizers (MoE)

An optional `optimizer` section ([design](docs/OPTIMIZERS.md),
`src/brain/optimizers.rs`) replaces AdamW for MoE runs. `slbfgs` is a block-diagonal
stochastic L-BFGS for batches of 32 or less. It gets curvature from re-running the
same batch after a step (`curvature: "probe"`) or from EMA-averaged iterates
(`"ema"`), damps bad pairs, and takes its own quasi-Newton step (no Adam, no
gradient clip), scaled only by the LR schedule's shape and capped per tensor by
`max_step`. `fsecant` is a lightweight factored-secant quasi-Newton
optimizer that stores only momentum and takes Sophia-style clipped Newton steps.
Run names gain `_opt_<kind>...`, and stats go to `optimizer.jsonl`.

Optional `router` / `experts` sections set `first_lr`, `last_lr`, `weight_decay` and
`init_std` for those parameters, each with its own optimizer instance. `token_embed_dim`
sets the embedding table width separately from the model width (`embed_dim`), with
learned projections between them. Both are MoE-only; see [docs/OPTIMIZERS.md](docs/OPTIMIZERS.md).

```sh
cargo run --release --bin train_code -- --config configs/yumon-moe-base-pretrain-slbfgs.json
cargo run --release --bin train_code -- --config configs/yumon-moe-base-pretrain-slbfgs-ema.json
cargo run --release --bin train_code -- --config configs/yumon-moe-base-pretrain-fsecant.json
```

### KV-cached inference and grouped-query attention

MoE and dense decoder generation keeps a KV cache: the prompt runs once through
flash attention, then each new token attends to cached keys/values. Exit gates
work as in training: exited positions still add their frozen keys/values. On
the local Intel UHD 770 at context ~1550, decoding was 7.8x faster for moe-lite
(196 to 25 ms/token) and 16x faster for moe-mini-depth (1.23 s to 75 ms/token).
`cargo test --release --lib -- --ignored moe_kv_cache_decode_timing --nocapture`
reruns the comparison.

Optional `kv_heads` (MoE only) shares each key/value head across
`attn_heads / kv_heads` query heads. The run name gains `_gqa<n>`, and checkpoints
without it still load. At these model sizes it made no measurable speed difference
(the cache is small), so the configs leave it unset.

### Johnson-Lindenstrauss projections (experimental, decoder-only)

An optional `jl` section ([design](docs/JL.md), `src/brain/jl.rs`) adds a fixed random
Gaussian projection to the dense decoder at one site: `residual` (residual stream d -> K
before block L; later blocks and the head run at K), `attention` (per-head q/k/v after
RoPE, head_dim -> K) or `ffn` (MLP input d -> K). `none` is the baseline arm. `--jl
SITE:K@L[+learned]` picks the arm, `+learned` trains the map. Run names gain `_jl_...`;
older decoder checkpoints still load.

```sh
cargo run --release --bin train_code -- --config configs/yumon-dec-base-pretrain-jl.json --jl residual:64@3
```

### N-Grammer layers (experimental, decoder-only)

An optional `ngram` section ([design](docs/NGRAMMER.md), `src/brain/ngrammer.rs`, after
lucidrains/n-grammer-pytorch) adds latent bigram embeddings before the blocks in `layers`:
the residual stream is product-quantized into `heads` cluster ids (`num_clusters` centroids
each), the (previous id, id) pair indexes a learned table, and the result is projected
(zero-initialised) and added to the stream. Independent of `jl`; both can be set.
`--ngram K[xH][@L1,L2]` or `--ngram none` picks the arm. Run names gain `_ngram...`; older
checkpoints still load.

```sh
cargo run --release --bin train_code -- --config configs/yumon-dec-base-pretrain-jl-ffn64-ngram.json --ngram 128x8@0,3
```

### Engram layers (experimental, decoder-only)

An optional `engram` section ([design](docs/ENGRAM.md), `src/brain/engram.rs`, after
deepseek-ai/Engram) hashes the surface 2..N-grams of the token ids into per-head tables before the
blocks in `layers`; a scalar gate from the residual stream scales the projected lookup, which then
goes through a short causal conv and is added (zero-initialised). Independent of `ngram`; both can
be set. `--engram N[xH[xD]][@L1,L2]` or `--engram none` picks the arm. Run names gain `_engram...`;
older checkpoints still load.

```sh
cargo run --release --bin train_code -- --config configs/yumon-dec-base-pretrain-jl-ffn64-ngram-gated-engram-local.json
```

### Looped core (experimental, decoder-only)

An optional `loop` section ([design](docs/LOOPED.md), `src/brain/looped.rs`) runs blocks
`core[0]..=core[1]` `passes` times with shared weights; the prelude output is re-injected before each
later pass (`inject`: none | add | add_norm). No new weights. N-Grammer, Engram and a residual JL map
must sit outside the core. `--loop PxA-B[:inject]` or `--loop none` picks the arm; run names gain `_loop...`.

```sh
cargo run --release --bin train_code -- --config configs/yumon-dec-base-pretrain-jl-ffn64-ngram-gated-engram-loop-local.json
```

### Gated attention (experimental, decoder-only)

`"gated_attention": "headwise" | "elementwise"` ([design](docs/GATED_ATTENTION.md), after Qiu
et al. 2025) multiplies each head's attention output by sigmoid(W_g norm(x)) before the output
projection. `--gate none|headwise|elementwise` picks the arm. Run names gain `_gateh` / `_gatee`;
older checkpoints still load.

```sh
cargo run --release --bin train_code -- --config configs/yumon-dec-base-pretrain-jl-ffn64-ngram-gated.json --gate headwise
```

### Squared-ReLU MLP (experimental, decoder-only)

`"mlp_kind": "relu2"` ([design](docs/RELU2_MLP.md), Primer, So et al. 2021) replaces each block's
SwiGLU with w2(relu(w1 x)^2): two projections instead of three. `--mlp swiglu|relu2` picks the
arm; run names gain `_relu2`; older checkpoints still load. WIR tooling (`mlp_weights`) is SwiGLU-only.

```sh
cargo run --release --bin train_code -- --config configs/yumon-dec-base-pretrain-jl-ffn64-ngram-relu2.json
```

### Byte Latent Transformer (experimental)

An optional `blt` section ([design](docs/BLT.md), `src/brain/blt.rs`) trains a byte-level
patch model (or a plain byte LM) on the same BPE cache, reporting nats per BPE token for
comparison. Patching is static, space or entropy (from a trained byte LM). Saves every 500
steps (resumable mid-epoch), validates every 2,000; generation is KV-cached.

```sh
cargo run --release --bin train_code -- --config configs/yumon-blt-space.json
```

## Yumon Nano / InstaCode Edit:

```
cargo run --release --no-default-features --bin yumon_nano -- tmp/example2.rs --checkpoint "D:/models/moe-mini-2/code_256h_24l_32a_1024ff_512len_b2_Moe_e8_k2_f32_curriculum_documented_balanced_v2" --architecture moe
```

## XLSTM Hyperparameter Mapping Breakdown

architecture                                                           │ "xlstm"                                                                │ Instantiates YumonXLstmBrain

embed_dim                                                              │ 256                                                                    │ Model dimension d_{model}

attn_heads                                                             │ 8                                                                      │ Number of independent mLSTM matrix-memory heads (256/8 = 32 head dim)

ff_dim                                                                 │ 1024                                                                   │ Hidden dimension of the post-mLSTM MLP block

n_layers                                                               │ 16                                                                     │ Number of stacked XLstmBlock units

vocab_size                                                             │ 4096                                                                   │ Matches Talk BPE tokenizer

batch_size                                                             │ 2                                                                      │ Batch size

epochs                                                                 │ 10                                                                     │ Total training epochs

## Yumon Paint

#### Step 1: Build the Combined Vocabulary

   cargo run --release --bin build_diffusion_vocab -- `
   --images-dir data/animals_images/images-64,data/DiffusionDb/images-64 `
   --output-vocab training-cache/diffusion_talk_vocab.json

(Takes under 1 second and learns phrases from all 18,626 prompts across both datasets).

#### Step 2: Build the Multi-Dataset Training Cache

You can process all images or pass --limit (e.g. --limit 10000 or omit --limit for all ~18.6k):

   cargo run --release --bin cache_diffusion_kilo -- `
   --images-dir data/animals_images/images-64,data/DiffusionDb/images-64 `
   --vocab training-cache/diffusion_talk_vocab.json `
   --output training-cache/diffusion_kilo_samples.bin

(You can also pass repeated flags if you prefer: --images-dir data/animals_images/images-64 --images-dir data/DiffusionDb/images-64).

### Paint Inference

Definitely adjust the settings to your liking.

`cargo run --release --bin yumon_paint -- --checkpoint-pass1 checkpoints/yumon-art-pass1-db --checkpoint-pass2 checkpoints/yumon-art-pass2-db --checkpoint-pass3 checkpoints/yumon-art-pass3-db --passes 3 --prompt "a dog flying in the sky" --temperature 1.2 --top-p 0.85 --top-k 32`

# DPO / RLHF

Run these commands directly in your terminal to monitor live token throughput, validation steps, and Ratatui training charts.

#### Step 1: Synthetic Dataset Generation (Qwen Endpoints)

1. SFT Instruction Generation:
   `cargo run --release --bin gen_synthetic_v2 -- --domain all --count 3000 --out-dir data/synthetic_v2`

2. DPO Preference Pair Generation (generates contrastive INPUT:, CHOSEN:, REJECTED: triplets with domain-specific validations):
   `cargo run --release --bin gen_synthetic_v2 -- --mode preference --domain all --count 1500 --out-dir data/dpo`

──────
#### Step 2: Multi-Stage Caching (Raw BPE → Kilo Talk)

1. Cache SFT Instructions:
   `cargo run --release --bin cache_samples -- --dataset data/synthetic_v2 --output training-cache/sft/sft_samples.bin --objective sft --max-seq-len 256 --force`
   `cargo run --release --bin cache_yumon_talk -- --input-cache training-cache/sft/sft_samples.bin --output training-cache/sft/kilo_sft.bin --vocab training-cache/kilo_talk_vocab.json --max-seq-len 256 --force`

2. Cache DPO Preferences (atomic pairwise conversion ensures chosen and rejected never desynchronize):
   `cargo run --release --bin cache_samples -- --dataset data/dpo --output training-cache/dpo/dpo_samples.bin --objective dpo --max-seq-len 256 --force`
   `cargo run --release --bin cache_yumon_talk -- --input-cache training-cache/dpo/dpo_samples.bin --output training-cache/dpo/kilo_dpo.bin --vocab training-cache/kilo_talk_vocab.json --max-seq-len 256 --force`

──────
#### Step 3: Model Training Execution

1. Base MoE Foundation:
   • The existing checkpoint model.bin (final loss 3.61) is already configured as the default starting weights.
   • (Optional) To pretrain a new base MoE from scratch:
      `cargo run --release --bin train_code -- --config configs/yumon-moe-base-pretrain.json`

2. Supervised Fine-Tuning (SFT):
   `cargo run --release --bin train_code -- --config configs/yumon-moe-sft.json`
Output Checkpoint: checkpoints/yumon-v2-sft/model.bin
3. Direct Preference Optimization (DPO):
   `cargo run --release --bin train_code -- --config configs/yumon-moe-dpo.json`
(To align directly from the newly trained SFT checkpoint, set "init_checkpoint": "checkpoints/yumon-v2-sft/..." in yumon-moe-dpo.json.)

---

## Example Config and resulting architecture

```
{
  "architecture": "decoder-only",
  "source": "../rust-code",
  "cache": "training-cache/pretrain/kilo_pretrain.bin",
  "tokenizer": "training-cache/kilo_talk_tokenizer",
  "max_seq_len": 256,
  "exclude_dirs": [
    ".git",
    "target",
    "node_modules"
  ],
  "seed": 4815162342,
  "vocab_size": 8192,
  "embed_dim": 128,
  "n_layers": 12,
  "attn_heads": 4,
  "ff_dim": 512,
  "batch_size": 16,
  "epochs": 10,
  "first_lr": 0.001,
  "last_lr": 0.0001,
  "validation_fraction": 0.01,
  "out_dir": "checkpoints/yumon-base-dec-jl",
  "tie_embeddings": true,
  "eval_stage": "base",
  "jl": {
    "site": "residual",
    "dim": 64,
    "from_layer": 6,
    "trainable": true,
    "seed": 1
  }
}
```

What it builds

```
tokens ─► Embedding 8,192 × 128
          │
          ▼
   Blocks 0-5   width 128   4 heads × 32   MLP 128 → 512 → 128
          │
          ▼
   R  128 × 64   starts as a random JL map, then TRAINED ("trainable": true)
          │
          ▼
   Blocks 6-11  width 64    4 heads × 16   MLP 64 → 256 → 64
          │
          ▼
   RMSNorm(64) ─► head 64 → 8,192
```

It's a funnel: six full-width blocks, a learned squeeze, then six half-width blocks.

### Quantize and Deploy

Here they are, run from D:\projects\common:

```
# 1. Export (in yumon-pet). Point it at the run subfolder that holds model.bin
cd yumon-pet
cargo run --release --bin export_dec_safetensors -- checkpoints/<out_dir>/<run subfolder>/ ../hyperfield/public/models/<model name>

# 2. Quantize (in hyperfield). Writes model-int8 and model-int4 next to model.safetensors
cd ../hyperfield
node scripts/quantize-yumon.mjs public/models/<model name>

# 3. Link (in yumon-search). Copies it to models/<model name>-int8/
cd ../yumon-search
node scripts/link-yumon.mjs ../hyperfield/public/models/<model name>
```

For the Studio specialists, <model name> is the slot name the server loads, for example yumon-studio-asset-3d.

npm run link:studio in yumon-search links every yumon-studio-* model plus yumon-gherkin-game-maxfly in one go.

Things to know:
- Export: it overwrites the target folder's files. If you want to keep the current export, move that folder somewhere else first, as I did with models-archive/.
- Restart: restart the yumon-search server afterwards so it loads the new weights.