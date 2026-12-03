# Yumon Pet

Yumon is a tabletop ePet that responds to various inputs with short text replies and emotes.

The vision portion is currently unused. The brain constains the transformer for structured text generation with flash attention.

The bin folder contains the front-ends for interacting with Yumon.

Yumon Code (2026-10-09): `code_corpus` prepares recursive Rust sources with a
case-preserving tokenizer and shifted full-sequence targets. `cache_samples
--code-config configs/yumon-code.json` writes one raw-code cache; `train_code`
uses the same config locally on WGPU and on RunPod CUDA, both FP32. `--check` is
CPU-only validation. See README for preparation and context changes. Docker (2026-11-19) builds and launches the decoder base run: yumon_bpe,
`training-cache/massive-2/pretrain/samples.bin` and
`configs/yumon-dec-base-pretrain-jl-ffn64-ngram-gated-runpod.json` (out_dir under
/workspace), no curriculum; the Code curriculum and Pet lines are commented out.
Cache preparation prints 50 chunks by default (`--preview-samples` controls it). The chunker now uses syn to select complete structs/functions, with full
impl/trait wrappers for methods; oversized items are reported and skipped.
Old token-window caches must be rebuilt with the existing tokenizer. Five
code-corpus acceptance tests and five existing cache tests passed locally. Local smoke training is authorized using configs/yumon-code-smoke.json. Docker/CUDA runtime validation is pending.

Code data (2026-10-12): `training-cache` holds `code.bin`, the frozen
`code-reference-v1.json`, and `documented/` and `undocumented/` folders with one
append-only `.bin` per tier (low/mild/moderate; high is never stored). Records are
file, location and code text. `documented/` holds code from the front of each tier
in `code.bin` with a `///` comment; `undocumented/` holds different, doc-free code
from the back, one per documented sample, so counts match. `gen_synthetic_captions`
tiers `code.bin` chunks with the frozen reference and appends one record to each
folder per sample; it resumes by skipping code already stored in either. Training (`code_data.rs`, `code_curriculum.rs`) tokenizes at load,
skips samples over `max_seq_len`, mixes both kinds within each tier and holds out
whole files. Epochs: all low, then 20% low + 80% mild, then 10/20/70 low/mild/moderate.
`train_bpe` fits only on stored training-pool text and writes just `tokenizer.json`
(`--replace` to overwrite); `code.bin` must then be rebuilt with `cache_samples`.
Configs set `curriculum` to `training-cache` (`documented` was removed). The old
buckets, journals and retrained bundles were moved to `../yumon-pet-cache-backup`;
`sort_code_buckets` and `view_code_bucket` still exist but training no longer uses
their output. Checkpoint run names use `_curriculum_documented_tiers_v3`.

Adaptive loss (2026-10-12): optional `adaptive_loss` config section
(`adaptive_loss.rs`, docs/ADAPTIVE_LEARNING.md) weights token CE by per-token
difficulty/progress/confidence with warm-up and ramp. Stats come from the per-token
NLL the trainer already reads back. State is in `adaptive_loss.bin`, diagnostics in
`adaptive_loss.jsonl`. Run names gain `_alw_<mode>`, and the backend is seeded only
when the section is present. `train_code --adaptive-mode` picks the experiment arm
for `configs/yumon-code-moe-mini-adaptive.json`. Unit tests and local smoke runs
(including resume and seeded repeatability) passed. Real A/B/C/D runs are not done yet.
2026-10-13: `context` mode keys stats by (occurrence context, token). `ContextLabeler`
tags targets as code_symbol/code_novel/code_copy/comment_novel/comment_copy (copy = id
seen earlier in the sequence), with category priors. All modes log CE and weight by
context. The test config is context mode with no warm-up, beta 0.9, kappa 10, gamma 1,
lambda 0.5 and out_dir moe-mini-adaptive-2. Older `adaptive_loss.bin` files restart fresh.

Adaptive depth (2026-10-13): optional `adaptive_depth` config (`adaptive_depth.rs`,
docs/ADAPTIVE_DEPTH.md) splits MoE layers into tiers (easy/medium/hard), each with its
own experts (`count` x `ff_dim` groups, mixed sizes allowed) and top-k. All tokens run
tier 1. Per-token sigmoid exit gates (causal, s >= 0.5, permanent) pick who continues.
Exited rows are frozen but still serve as K/V, and they skip deeper MoE. A
straight-through mask gives the gate an LM gradient, and the budget loss pulls reach
toward `capacity`. `YumonMoeBrain.exit_gates` is new. `load` falls back to
`LegacyMoeBrainRecord` for older checkpoints. `adaptive_depth.jsonl` logs reach per tier.
Configs: `yumon-code-moe-mini-depth.json`, `yumon-code-smoke-depth.json`. Tests and a
local smoke run (with resume) passed. Real runs are not done yet.

Rust books stage (2026-10-11): `code_docs` converts the toolchain `rust-docs`
component's mdBook `print.html` (12 stable books, unstable-book excluded) into
packed Markdown-like chunks via `cache_samples --code-config <cfg> --rust-docs`
(output dir = config `docs`: rust_docs.bin, report.json, samples.jsonl). With
`docs`, epoch 1 is docs-only and code tiers follow; `docs_share` (default 0)
optionally replays a rotating docs window by token share. Docs never enter
validation; run names gain `_rust_docs_v1`. The stage is tied to tokenizer and
context: rebuild after train_bpe. Docker copies it via `CODE_DOCS`. Retrained
bundle at 512: 5,027 samples / 1.94M tokens (code split is ~0.39M). Smoke
training passed locally; Docker build/RunPod untested.

Long-context pretraining (2026-10-13): `pretrain_code` reads `pretrain_cache` when set
(else `cache`). A raw cache only loads at its own context, and items over it were
skipped, so `cache_samples --code-config <cfg> --pretrain-cache` builds it at the
config's max_seq_len. `yumon-code-moe-lite.json` is now 2048 with
`training-cache/code_long.bin` (148,018 items vs 136,591 in the 512 `code.bin`; 842
still over 2048). `code.bin` stays 512 for captioning. Training and validation trim
each batch to its longest row (`trim_batch`), so short samples skip unused positions.
Preparation now skips files syn cannot parse instead of aborting. Docker does not copy
any raw code cache yet, so `pretrain_code` is local-only.

KV cache and GQA (2026-10-14): `decoder_model.rs` has `KvCache`, `cached_attention`
(prompt through flash, later steps grouped matmuls over the cache) and
`generate_causal_cached`; MoE and dense `generate_unmasked_parsed` use it
(`forward_cached`). MoE cached decoding keeps sparse routing and exit gates, and
exited rows still append frozen K/V. Optional `kv_heads` (CodeConfig, MoE only; run
name `_gqa<n>`, metadata `kv_heads`) shrinks k/v projections; training repeats K/V
for flash. Tests check cached logits = full forward (MHA, GQA, depth, MQA, dense).
Intel UHD 770, context ~1550: lite 196 -> 25 ms/token, mini-depth 1.23 s -> 75
ms/token. GQA gave no measurable speedup at these sizes. Masking all experts on
device to avoid routing reads was tried and was slower (more kernel launches).

Pretraining floor (2026-10-14): `pretrain_min_tokens` packs `pretrain_code` items
per file in source order (blank-line join) until a block reaches the floor (max
context - 1). A file's short remainder merges into its last block or is dropped.
Packing is done at load (`pack_min_tokens` in code_curriculum.rs). Run name
`_code_pretrain_v1_min<n>`. moe-lite: 128 -> 89,508 blocks (mean 318, 0.2% of tokens
dropped); 256 gives 60,474 blocks (mean 470, 0.7% dropped). Tiers are unaffected.


Optimizers (2026-11-06): optional `optimizer` config section (`optimizers.rs`,
docs/OPTIMIZERS.md), MoE-only; absent = AdamW. `slbfgs`: per-tensor stochastic
L-BFGS (history pairs, Powell damping, H0 = gamma I). No Adam and no gradient clip: the
step is step_size * (lr / first_lr) * H m, with a per-tensor RMS cap `max_step` as the
trust region (2026-11-06; the Adam-grafted version was removed);
`curvature: "probe"` re-runs the same batch with the same dropout seed every
`interval` steps (`TrainOptimizer::probe` in `train_causal_lm`; not for DPO), `"ema"`
uses EMA iterates/momentum. `fsecant`: momentum-only factored row/column secant
curvature with Sophia-style clipped steps. Run names gain `_opt_...`; stats go to
`optimizer.jsonl`. Optimizer state is not checkpointed. Configs:
`yumon-moe-base-pretrain-{slbfgs,slbfgs-ema,fsecant}.json`.

Parameter groups (2026-11-06): optional MoE `router` / `experts` sections
(`ParamGroupConfig`: first_lr, last_lr, weight_decay, init_std) each get their own
optimizer instance (`TrainOptimizer::add_group` / `step_groups`; gradients split by
`split_grads` via `router_modules()` / `expert_modules()`, shared experts count as
experts). `token_embed_dim` factorizes the embedding (`embed_projections`: in, plus out
when tied); `embed_dim` stays the model width. Record layout before this is
`LegacyMoeBrainV5`. Run names gain `_router_...`, `_experts_...`, `_tok<n>`. Unit tests
and the GPU all-architectures test (now with a grouped, factorized MoE) pass; no real
runs yet.

Inner-epoch curriculum (2026-11-06): `cache_yumon_talk` drops repetitive samples
(`--max-repetition`, default 0.5 = share of repeated token 4-grams), then sorts
easiest first (`--order difficulty`, the default; `original` keeps input order) by
the weighted mean of percentile ranks of length, word rarity (mean unigram
surprisal) and complexity (clause punctuation + slot/name/num tokens),
`--sort-weights length,rarity,complexity` (default 1,1,1). DPO pairs stay
together. `sample_order.rs` holds the scoring. The cache header gets
`order: "difficulty-v1"`, and full-cache configs then train in cache order every
epoch with no shuffle (`PreparedCode.shuffle`); config `"shuffle": true/false`
overrides. Rebuild caches to use it. Config `drop_hardest_deciles: k` (0-9, 2026-11-09)
truncates a sorted cache to its easiest (10-k)/10 before the validation split (pairs kept
whole); run names gain `_drophard<k>`, and val loss is then not comparable to unfiltered runs.

WIR v0 (2026-11-06): `wir/` is a standalone crate (own `[workspace]`, serde_json
only, not part of the yumon-pet build) with the reference compiler and decompiler
for docs/WIR.md: WIR source <-> one-hidden-layer ReLU weights (`wir compile`,
`decompile`, `canon`, `fmt`, `eval`). Weights use nn.Linear layout; .npz (W1 b1 W2
b2), .safetensors (nn.Sequential keys 0.weight..2.bias) and .json; `--keys` and
`--transpose` read slices of other checkpoints. Canonical form uses max|w_i| = 1
and axis-pinned points so printed text is a parse fixed point (see the
implementation notes at the end of WIR.md). 51 tests pass (`cargo test` in wir/,
~20 s) incl. the 1,000-network fuzz; `wir/scripts/interop.py` cross-checks NumPy
and PyTorch via the python-train uv env. Repo checkpoints (Burn .bin, SwiGLU) are
not yet decompilable.

WIR on real checkpoints (2026-11-07): see docs/WIR.md "Compact syntax..." and "Real
checkpoints". wir now has vector literals (`[..] / 990`, integers over a 2-sig-digit
scale), `crease: ramp along V above E`, SwiGLU `gate: silu along A, times along U`
(weights W3/b3), vector readouts `[..] . (c1..c64)`, shaped inputs `R64x3x3` with
`patch` directions (`--kernel-terms N` lossy), box domains `in [lo, hi]` and
`decompile --domain probe.json`, and `wir verify`. Compact text for D > 3 or gates.
Colorizer head (`export_wir_colorizer`, `ColorizerModel::features`/`head()`): 674k
-> 79k tokens, 2.6e-4 relative error vs the model's logits. Sunrise
(`wir_decoder record|eval`, `YumonDecBrain::forward_probe`/`mlp_weights`, `WirMlp`):
each SwiGLU layer is 512 gates (~407k tokens); all six WIR-compiled layers in the
model change loss by < 1e-4 with identical argmax tokens. Tokens stay ~2 per weight:
FFT/low-rank/pruning of trained weights tested poorly. Attention/norms are not WIR.

WIR codebook vectors (2026-11-07): Qwen splits numbers into single digits, so compact
text was ~4 Qwen tokens per weight (sunrise layer ~745k Qwen tokens). `codebook g4`
plus `{word ...} / q` vectors (wir/src/codebook.rs, wir/codebooks/g4.txt and g2.txt
from wir/scripts/make_codebook.py) write 4 (g4) or 2 (g2) weights per single-token word;
entries are Gaussian k-means centroids, shared by every model. `wir decompile --codebook
g4 --calibrate probe.json` rounds GPTQ style. A last word may overhang a vector;
`output y1..y128: R1` ranges. Sunrise: 65k Qwen tokens per layer with g4 (+0.019 loss,
98.7% top-1 with all six layers), 114k with g2 (+0.005, 99.4%); colorizer head 19.7k.
`wir_decoder eval --offset N` scores on samples other than the probe's. `canon` expands
coded text back to numbers. 68 wir tests.

WIR distillation (2026-11-07): see docs/WIR.md "Function-space distillation".
`wir/scripts/distill.py` fits an h-gate SwiGLU program to a layer's recorded
inputs/outputs (MSE; `--init top` starts from the original's strongest units) and
writes a wir weights JSON for `decompile --codebook g4`. Sunrise at 32 gates + g4:
8.5k Qwen tokens per layer, 92.1% top-1 with all six layers replaced (16 gates: 83%).
`wir_decoder record --mlp l=path` takes probe inputs from the model with those MLPs
replaced (outputs stay original); sequential fitting with it did not help top-1.

WIR 0.2 (2026-11-07): `wir 0.2` programs (`wir/src/deep.rs`, docs/WIR.md "WIR 0.2"):
named scalar inputs with intervals, `let`/`output` affine expressions, combinators
(relu abs max min clip step gt ge lt le eq and or not select) lowered exactly to
relu + affine nodes. Intervals give select's big-M and drop relus that cannot bend
(valid only inside the declared domains). The compiler picks depth and adds carry
units; deep weights are .json `layers` or nn.Sequential safetensors. Any ReLU MLP
decompiles to flat 0.2 (`let hK_U = relu(...)`, rationals up to /1000).
`wir/src/games.rs` + `wir pong [--variants N --out DIR]` generate Pong step programs
checked against a simulator; `examples/pong.wir` is the generator default (4 hidden
layers, 1,084 params, all 604,800 states exact, 1,160 Qwen tokens; 42 of 64 units
are carries). 81 wir tests.

WIR grid programs and pathfinding (2026-11-07): see docs/WIR.md "Grid programs and
pathfinding" and "Written vs learned planners". `input d: grid in [lo, hi] pad v` makes a
0.2 program one cell's rule; inputs are read at offsets (`d[-1, 0]`), each read is a tap
(scalar input of the cell network), and the cell network is a Conv2d stack
(`StencilWeights` in deep.rs: apply, conv_layers/from_conv, save/load_stencil,
decompile_stencil; safetensors carry wir.kind = stencil and per-channel pads). Relu units
now normalize to smallest coefficient 1, so integer programs give integer weights (exact
in f32). `wir path` (games.rs: path_program, path_cell/path_step, path_distances =
Dijkstra, path_check, path_all_mazes, path_flat_program) writes one value-iteration step:
default 4-move, ceiling 64 is [6, 5, 2], 218 conv weights (flat 6 x 6 MLP: 55,958), exact
on all 71,402,500 cell inputs and all 1,048,576 4x4 mazes; 8-move and terrain variants
too. `wir/scripts/path_planner.py` (check/train/eval/analyze) trains the same conv shape
from scratch: the 6+5+2 shape never learned it (0/6), 32+32 one-step training reaches
99.8% steps exact but only 71% exact cells on 32 x 32, end-to-end training learns a
48-step transient. Runs and summary.json in tmp/wir-path. Demo artifact "WIR Pathfinder":
https://claude.ai/artifact/RSPLyZ7kbA5coemgbPfwHQ (private). 92 wir tests.

WIR cellular water (2026-11-07): see docs/WIR.md "Cellular water and conservation proofs".
Grid programs can read a `let` at an offset (`fall[-1, 0]` relowers the let's text with
every read moved; Scope.shift / shifted_let in deep.rs), so two-pass rules stay one conv
stack. `conserve out = channel` (deep::prove_conservation, DeepProgram.conserves) proves
the grid sum is unchanged: node shapes up to translation must cancel, and cells near each
corner, rebuilt symbolically with pads, must add exactly 0; failure is a compile error.
`wir fluid` (src/fluid.rs: fluid_program, fluid_cell, fluid_step, fluid_check) writes
`examples/fluid.wir`: gravity, then alternating left/right pairs levelling by half the
difference; channels m (0..16), wall, pair. C 16: 17 taps, [15, 12, 70, 8], 2,108 integer
conv weights; exact on all 5.04M cell inputs at C 2, 20M sampled at C 16, 30k random grid
steps with mass unchanged. CPU bench 256x256: network 26 ms/step vs plain rule 1.8 ms; GPU
not measured. Demo artifact "WIR Water": https://claude.ai/artifact/W7gEhnMaKSc9P4WZ4B97Qs
(private). 97 wir tests.

WIR swarms and a shared world (2026-11-07): see docs/WIR.md "Swarms and a shared world".
`wir swarm` (src/swarm.rs) writes two programs per species into `examples/`: `*_sense.wir`, a
5 x 5 grid program run only at agents' cells (a/n/t/b/g senses: alignment by heading,
cohesion and the other species by pinwheel sector of 3 cells, blocked directions with no
corner cutting, goal gradient from `dist`), and `*_brain.wir`, a 0.2 utility-AI program
scoring 8 headings (one-hot out; blocked penalty = score span + 1, so an open heading always
wins). Keys are written `relu(lin) - relu(-lin)` and the max is a balanced tree, or the
compiler carries every input (9 layers, 34.7k params before, 4.2k after). Host (`SwarmWorld::step`):
per-heading counts capped at 3, sub-cell positions (16 per cell), at most `ROOM` = 3 of a
species per cell. `swarm_check`: 400k inputs and 384k lockstep decisions exact; local order
0.85 (fish) / 0.88 (birds) vs 0.43 / 0.61 with align 0. Demo artifact "WIR Tidepool"
(https://claude.ai/artifact/4pq3RpGc1GijfbYMbCfAyC, private) runs water, path (food goal,
dry = wall) and the four swarm networks in one 40 x 72 grid. 102 wir tests.

WIR tactical enemies (2026-11-07): see docs/WIR.md "Tactical enemies and response curves".
`a * b` in 0.2 now compiles when one factor has at most three integer values (`Graph::mul_small`,
4 relus, no gate bits). `wir tactics` (src/tactics.rs) writes `examples/tactics_sense.wir` and
`{grunt,rusher,sniper}_brain.wir`: response curves (fear from hp and empty ammo, approach
= clip(dp - range - fear), cover, peek) times field gradients graded against the best
neighbour, inertia on the current option, blocked headings lose to holding. Shared fields are
the 8-move path step (dp with ally cells costing 3, dc to cells the player cannot see); the
host traces sight and moves. Brains 13,888 / 7,644 params (6 layers; the first version was
93k / 10 layers of carries). 800k inputs and 4,800 lockstep ticks exact. Fear: 85-95% of
seen hurt/empty grunt and sniper decisions step toward cover (vs 16-18% without); inertia:
0.6% step-and-reverse vs 7.4%; spacing and ally cost did not produce pincers. `--export`
writes weights for a page; demo artifact "WIR Skirmish"
(https://claude.ai/artifact/CvH96ywotgdD56qR2gCtxD, private). 106 wir tests.

Yumon Ant (2026-11-07): see docs/WIR.md "Yumon Ant: a colony of networks". `wir ant`
(wir/src/ant.rs) writes `examples/ant_sense.wir` (grid program: 5 field grades over
dn/df/dg/dm/dh, blocked = no footing, fear grade, at nest/dump, smell bits, next-to
bits) and `examples/ant_brain.wir` (drives with role thresholds r0..r2 and age, task =
argmax drive, heading along that task's field, action bits pick/dig2/grip/drop/eat,
one-hot emote em0..em6). 4-move path ceiling 120. 200k inputs each exact; `--export`
adds 256 sense/brain test vectors for the page's JS rule port. The colony host lives
in `wir/demos/ant/` (ant_core.js, ant_ui.js, template, build.py, harness.js): side view,
32-column chunks, heavy items move only with weight-many grippers, queen/eggs/hunger/age,
sand kept out of planned tunnels. Headless 10k ticks: 846k decisions, 71M field cells,
0 differences; pop 70-130; 3.7 ms/tick (i5-12500, Node 24). Thinking every Nth tick
starved the colony, so the page thinks every tick. Demo artifact "Yumon Ant"
(https://claude.ai/artifact/9EEF76QG5QgoLB1NfoPhsD, private). `tests/ant.rs`: 3 tests.

Yumon Park (2026-11-08): see docs/WIR.md "Yumon Park: an ecosystem that learns". `wir park`
(wir/src/park.rs) writes `examples/park_brain.wir`, one 0.2 utility brain for every species
(20 inputs; keys for eat hunt flee hide mate sleep flock roam; hidden [34, 24, 21], 2,255
dyadic weights, exact on 200k inputs). The host is `wir/demos/park/` (park_core.js, park_ui.js,
template, build.py, harness.js `TICKS learn|nolearn|mixed SEED JSON`, env PARK_TUNE overrides
tuning): 17 capabilities on 10 limbs, 30 species from permutations (half plant eaters),
four bands, genes blended from both parents with one mutation, softmax(keys/4) sampling, per-Yumon
REINFORCE at each sleep on a homeostatic reward, anchored to birth weights; children copy the
mother's weights, death drops them. Untrained brains: 0 of 4.6M decisions off the rule. Learning
changes ~18% of trained decisions but did not help survival (mixed runs: learners ended
41/50/49%; at lr 0.01, 10-29%). Demo artifact "Yumon Park" (https://claude.ai/artifact/8dGTNMcvmx2XiVZFr735TN, private). `tests/park.rs`: 2 tests.
Second pass (Nov 8): founders spawn in mixed-sex groups of 2-3 at random x (start spread
0.02 -> 0.55), roaming keeps a far goal (300-900 units), band speeds x1.4 (`T.speed`), plants
grow in patches (meadows, groves, drifting blooms/swarms; same total regrowth), and a sampled
option is kept 12 ticks (`T.commit`) unless its probability falls under 5% (learning is per
decision, gamma 0.85). Switches 12 -> 5 per 100 ticks; p90 travel 120 -> 180 units per 500 ticks.
Third pass (Nov 8): plant patches wither (eaten below 10% or season 2,000-4,000 ticks over)
and sprout at 35% full 150-450 units along their band (`reformPatches`, T.season/wither/
sprout/reformAway/grace); plants x1.25 (`T.plantRate`); mating calls let fertile Yumon hear
mates at 2.5x sense radius (`T.call`). Median travel 41-48 -> 48-67 per 500 ticks; species
alive at 10k: 5-9 (fixed patches: 10-12).
Diet setups (Nov 8): `createPark` options `diets` (mixed | hunters | carnivores),
`movingPatches`, `tune` (per-park copy of DEFAULTS). All carnivores go extinct by tick 5,000 (no
energy source); all hunters keep 5-8 species, 158-304 Yumon at 10k. The page has an Ecosystem
setup tab with Save & restart (settings in localStorage). harness.js reads `PARK_SETUP` JSON.
Fifth pass (Nov 8): brain has 10 options (fight, brace) and 26 inputs (hit, odds, armed, guard);
hunting beats plants when prey is near; [41, 30, 24], 3,361 weights, exact. Rewards: kill 3
(T.killR), blow 0.3, escape 1; killers gorge. Capabilities are per Yumon (`a.caps`, `a.diet`,
`traits(caps, ...)`), gained/lost at birth (T.capRate) and `speciate()` splits groups with another
capability set or a gene cluster into new species (`sp.parent`, `sim.events`). Walls:
`addWall/removeWall/clearWalls`, block movement and sight (`walled`, `wallBlock`). Hunter packs of
4, twins for small unarmed, size-scaled mating cooldown. Mixed at 10k with learning: 6-27 species
alive, mostly evolved here, 814-1,322 kills. Setup adds kill reward and evolution strength.

Superposition (2026-11-08): see docs/POLYSEMANTIC.md "Results". 0.2 `unit(x)` (`Graph::unit` in
deep.rs) always makes one unit relu(x - lo) + lo, so a packed value is carried as one neuron.
`ant_core.js` createSim takes `onDecide(ant, dec)`. `wir/scripts/superpose/`: gen_pairs.py (two
grades per neuron, exact, 706 -> 631 units), fit.py (lossy bottleneck of m neurons over 10
task/emote features, fitted on colony states, emits WIR), colony.js (colony run with any compiled
brain, diff vs rule), quirks.py. m = 6: 0.1% of decisions differ, colony unchanged; m = 2: 30%,
colonies survive but starve more. Not in ant.rs yet.

superpose-choice-layer (2026-11-08): see docs/WIR.md "Superposition without training".
`wir superpose-choice-layer` (src/superpose.rs, dep microlp 0.7.0) for scalar choice programs:
weighted-PCA encoder of `unit()` neurons, LP decoder (winner margin 1, or `--preserve values`;
`--fidelity` 1e-4), keys' coefficients via `deep::lower_with(src, features)` (features as
symbolic inputs; `DeepProgram.names` holds every let). States from probes (`--states`, `inputs` +
`weights`) or `--sample`; `--weight name=f`; output gets a certificate header. Examples:
`ant_brain_choice6/4.wir` (hungry=10), `park_brain_choice6.wir` (values, fight/brace=30,
hide/mate=10). ant.rs names `lost`, `workem`, `carrying` (same network). `wir ant|park --variant
label=file.wir` adds brains to the page JSON (`brains`); both pages have a brain picker
(`createSim`/`createPark` opts.brain, park `onDecide`). `wir/demos/tactics/` holds the Skirmish
page (template + build.py); `wir/demos/tests/brain_picker.mjs` checks the pickers in Chrome.
Scripts: `wir/scripts/superpose/` (colony.js, park_record.js, park_run.js, ant_hostdiff.py).
118 wir tests.


WIR 0.3 attention (2026-11-09): see docs/WIR.md "WIR 0.3: written attention" and
docs/ideas/WIR_ATTENTION.md (RASP/Tracr-inspired). `wir/src/seq.rs`: `wir 0.3` sequence
programs (`sequence len N [causal] [sharpness B]`, `input tok: token in [lo, hi]`, `pos`,
`mean(v, pred)`, `count(pred)`, pred `true` | `k(a) == q(b)` | `eq/ne/lt/le/gt/ge(k(..), q(..))`)
compile to a norm-free transformer (`SeqWeights`: BOS row 0, residual dim per node, no
biases, scores without 1/sqrt(d)). `SeqProgram::eval` is exact hard attention,
`SeqWeights::eval` softmax. deep.rs `Scope`/`Cursor` are pub(crate) with a `seq` hook so
0.3 reuses the 0.2 expression parser. `wir seq FILE [--run ..] [--check task --max-len N
--sample N] [--sharpness B] [-o w.json]`; examples reverse/hist/sort/prefix_hist.wir: all
sequences up to length 6 and 200k at 7-8 correct, worst diff 1.4e-8 at beta 40.
Verification: `seq::error_bound` (proven |network - program| per output; relus get -M isbos
gates from it so BOS stays 0, needed for causal counts), fuzz of random programs in
tests/seq.rs (`WIR_SEQ_FUZZ=5000`: 2.64M values, none above bound), `--probe N:file` +
`wir/scripts/seq_torch.py` (PyTorch f64/f32, 0 wrong). 125 wir tests.

WIR Chess (2026-11-09): see docs/WIR.md "WIR 0.3 extensions and WIR Chess", plan in
docs/ideas/WIR_CHESS.md (phases 1-3 done, RL not). seq.rs now has several token inputs,
`table` (expr or nested list), `and(..)` conditions with table clauses, `best(v, cond, grade)`,
lookups (embedding-written for inputs/`pos`), shared heads, count decoders sized by wmax,
`SeqRunner` (sparse, skips keys < best - 36). Scores: conditions add M = 1 + max grade, BOS at
M m - 1/2 (mean) / m (count). chess.rs: `program()` (8 ray `best` heads, 6 count heads,
attackers, lowest attacker via balanced max tree, hanging, mobility, king zone, passed, open
files, totals via `mean(.., true)`, phase blend via a head), `reference`, `check`; `wir chess
[-o --boards --export --vectors]`. d_model 275, 11 blocks, 22 heads, 11,247 non-zero weights;
100k random boards 0 wrong. wir/demos/chess: chess_core.js (rules, perft, sparse JS runner,
JS twin, search; quantized scores), chess_ui.js, chess_template.html, build.py, harness.js
(perft|vectors|lockstep|speed|twin|match). demos/tests/chess_page.{feature,mjs}: 12 checks.
Artifact "WIR Chess" https://claude.ai/artifact/9u2N2Y2UBcU6f4yuS3gGtW (private). 129 wir tests.

JL projections (2026-11-09): see docs/JL.md. Optional `jl` config (`src/brain/jl.rs`,
decoder-only) puts a frozen Gaussian map R [d, K] (N(0, 1/K), seed + block) at one site:
`residual` (d -> K before block `from_layer`; later blocks, norm and head at K; MLP width
scaled unless `jl.ff_dim`), `attention` (per-head q/k/v after RoPE, head_dim -> K, q rescaled
so scores keep 1/sqrt(head_dim); o reads heads * K; KV cache at K) or `ffn` (MLP input d -> K;
`MLPConfig.d_input`). `none` = baseline arm; `trainable`/`+learned` = learned control.
`train_code --jl SITE:K@L[+learned]` overrides the config's arm; a `jl` section seeds the
backend. Maps live in `YumonDecBrain.jl` (last record field); `load_dec_record` picks the
layout from metadata (`LegacyDecBrain` reads old and new non-JL records; BinBytesRecorder
panics on short records). Config `yumon-dec-base-pretrain-jl.json` (sunrise shape, out_dir
yumon-base-dec-jl). Step time on UHD 770 at the sunrise shape: none 679 ms, residual:64@3
482, residual:64@0 344, attention:16 615, ffn:64 635 (`PROBE_JL` in training_memory_probe).
Loss comparison runs are not done.
2026-11-09: `jl` is a `JlSet` (one object or an array, at most one map per site; `--jl`
takes comma-separated specs). Maps are stored residual, then attention, then ffn; later
maps see the residual's narrow width. `train_code` on a full Pet text cache (not RawCode,
no curriculum/docs) loads the tokenizer plainly like `cache_samples`, so the lowercasing
`yumon_bpe` works; the cache mismatch error prints both fingerprints.

Decoder tying (2026-11-10): `tie_embeddings` was ignored by decoder-only until now (the
`_tied` decoder runs, sunrise included, are untied). `YumonDecBrain` now ties (logits =
h E^T, table N(0, 0.02), `token_head` a 1 x 1 placeholder) and takes `token_embed_dim`:
table vocab x T, `embed_in` T -> embed_dim, and when tied `head_down` head width -> T
(head width is the residual JL width when there is one). Record layouts: full only with a
projection, else `JlDecBrain` (JL maps) or `LegacyDecBrain`; metadata gains
`tie_embeddings` / `token_embed_dim` (absent = untied). Resuming an old untied `_tied`
directory with tying on errors; use a new out_dir. Burn 0.20 / CubeCL 0.9 matmul against
a strided `E.transpose()` is wrong on WGPU when the width is not a multiple of 16 (8, 24:
off by ~0.6), so `tied_logits` (decoder_model.rs, also used by MoE) copies the transpose
contiguous via a flat reshape. Tests pass; no training runs yet.

Yumon Swarm (2026-11-11): plan only, see docs/SWARM.md. Tiny specialist decoders
(planners write Rust skeletons with typed `hole!(kind)` holes, workers fill one hole
kind each, written glue routes/splices/checks with syn and cargo check), all
fine-tuned from `checkpoints/yumon-code-dec-sugar-maniac` (~187k params, 2,048-token
code BPE, tied). Roles read the full vocab and write from 256 rows of the tied table.
Input is `///` doc comments; no Kilo Code. Code goes in `swarm/` (own crate, path
dependency on yumon-pet). Phases 0-6 end with RL on cargo check error codes. Nothing
built yet.

Yumon Swarm phase 0 (2026-11-11): `swarm/` has `skeleton.rs` (syn extraction into a
tree of typed holes with exact splicing, `fill_parses` / `skeleton_parses` checks),
`roles.rs` (`roles/kinds.json`, `coarse.json`), `dataset.rs` (`load_chunks` decodes
`code.bin` ids to text, `instances` gives context/target pairs, `is_validation` holds
out about a tenth of files by hash) and bins `phase0` and `show_failures`. Worker
context = whole chunk with the target's ancestors expanded, siblings open, target as
`hole!(TARGET kind)`; target = the fill with its own holes open; separator
`"\n// fill\n"`. 130k chunks: 0 failures, byte-exact rebuilds. 256 output rows cover
whole fills only for block/arms/literal (see docs/SWARM.md table); `code.bin` has no
enums, so `variants` has no data. `cargo test --release` in `swarm/` runs 3 tests.

Swarm follow-up (2026-11-11): chunker and `document` accept enums; `code.bin` rebuilt (134,655 chunks, backup `code.bin.pre-enums`). `swarm/tokenizer.json` (`make_tokenizer`) adds 25 one-token markers (ids 2048-2072); prompts max out below 512. Phase 2 must extend the checkpoint's embedding to 2,073 rows.

Swarm phase 1 (2026-11-12): `swarm.rs` (Slot, Filler, Oracle, SwapOne, `run`, `charge`), `check.rs` (`check_all`, batched scratch-crate cargo check, `external` for unresolved derives), bin `oracle` (`--check N`, ~1 min at 1500; 10k modules in one crate is too slow). Results in docs/SWARM.md 'Phase 1 results'. 8 tests.

Swarm phase 2 (2026-11-12): one separate decoder per role. `YumonDecBrain` gained `grow_vocab`, `logits_rows`
(logits over chosen rows of a tied table) and `greedy_rows` (KV-cached, restricted to rows). `swarm/src/worker.rs`
holds role data (prompt-masked loss), rows, batching and `Worker`; bins `train_role` and `eval_role`,
`swarm/train_roles.ps1` runs roles in sequence. Roles in `swarm/roles/kinds.json` carry `out_vocab`,
optional `model` (own shape/checkpoint) and `train`. Checkpoints go to `checkpoints/swarm/<role>/`.
Smoke-tested only; real training is left to Alex. docs/SWARM.md 'Phase 2 setup'.

WIR Beam (2026-11-12): see docs/WIR.md "WIR Beam". `wir beam` (wir/src/beam.rs) writes one beam
search step as a 0.3 network (`examples/beam.wir`): per candidate (beam x word) inputs s, l, fin;
two count heads rank by (cost, position), mean heads read each rank's cost/parent/word, `rank`
is an output; finished beams offer only word 0. Integer costs (host quantizes -ln p, subtracts
the best beam, clips at cap). Demo default 8 x 16, cap 48, qmax 31: 15,996 non-zero weights,
bounds < 7.1e-4; 26,244 inputs of a 2 x 3 config exhaustive and 20k random steps exact. Host
and page in `wir/demos/beam/` (beam_core.js bigram LM, host loop, twin, greedy/float/DP
references; harness.js; build.py; `demos/tests/beam_page.{feature,mjs}`). Network beam finds the
exact best sentence on 16/16 prompts at width 8 (greedy 8/16); width 2 can be worse than greedy.
Export goes to `tmp/wir-beam/beam_demo.json`. `tests/beam.rs`: 4 tests.

Swarm RL (2026-11-12): see docs/SWARM_RL.md 'Implementation'. `swarm/src/critic.rs` (decoder reward model: EOS-row logit at the last token, listwise loss vs other/same/swarm negatives, per-kind calibration in `critic.json`; hole and program levels), `rl.rs` (sampled rollouts recorded as traces, per-hole values from hole critic + shared program critic + syn rejects + cargo-check errors charged by span + tree credit, group-relative advantages per role, one REINFORCE step per role with KL to the frozen start). Bins `gen_negatives`, `train_critic` (default from-scratch 96x6, `--init` for a checkpoint), `train_rl` (out `../checkpoints/swarm-rl`, `--only` roles); `run_swarm --out`. Smoke only; real runs left to Alex.

Yumon Portal v0.2.0 (2026-11-13): `src/bin/yumon_portal.rs` + `portal_ui.html` are now only the WIR Yumon Ant and
WIR Chess simulations (left, sandboxed iframe, pages embedded from `src/bin/sims/`, copied from `wir/demos/{ant,chess}`)
and Chat (right). Model is embedded from `assets/portal_model/` = `yumon-dec-ngram-white-dwarf` (decoder-only, 8192 BPE,
plain `Human:`/`Yumon:` prompts; no Yumon Talk, no n-gram decompressor); the old model is in `assets/portal_model_v0.1.0`.
`--checkpoint <dir>` loads another decoder-only checkpoint. Removed: Product Hunt feed (`src/bin/rss/`), Paint tab, the
three.js universe (`universe_view.js`, `vendor/`). BDD: `node tests/portal/portal_ui.mjs <shots>` (Playwright from
../allegiance). Re-copy the sim pages after rebuilding the WIR demos. `scripts/package_release.ps1` now defaults to v0.2.0
and ships only the exe.

WIR DAW brain (2026-11-16): see docs/WIR.md "Entropy DAW next steps". `wir daw` (wir/src/daw.rs:
`brain_program`, plain-code `scores`/`params`, `features` = the host's history reading, `evaluate`,
`read_sessions`) writes `examples/daw_brain.wir` and exports entropy-engine
`src/prediction/daw_brain.json` (`--export`, `--vectors 64`); `--sessions` scores it on
`gen_daw_data` output and lists top misses. The action list must match Entropy's `DawAction`
order (vocabulary v3, 56 actions); Entropy refuses a brain whose list differs. Held-out: 80.0%
top-1, 92.3% top-3 vs the old MoE's 78.7 / 88.6. `tests/daw.rs`: 4 tests.

Byte Latent Transformer (2026-11-16): see docs/BLT.md. Optional `blt` config section (`src/brain/blt.rs`,
dispatched from `run_code`; decoder-only, no jl/ngram/adaptive_loss/optimizer) trains a BLT or plain byte LM
(`model: "byte-lm"`, the entropy model) on the usual BPE cache, rows decoded to bytes per batch (`TokenBytes`;
byte id = b + 4, vocab 260); val reports bpb and nats per BPE token (compare white-dwarf 3.6635). Patching static /
space / entropy, all causal. Own loop: decoder dashboard + `blt_chart.png`, saves model + `optimizer.bin` +
`progress.json` every 500 steps (mid-epoch resume), val + eval prompts every 2,000. `ByteModel::decoder` is
KV-cached (`BltDecoder`: patches run encoder cross + global once on close; `DecBlock::forward_cached_plain`),
exact vs full forward, 11-15 ms/byte vs 61-267. Configs `yumon-blt-{space,static4,entropy}.json`,
`yumon-bytelm-entropy.json`. 9 tests in tests/blt plus ignored `kv_cache_speed` and the WGPU small-row matmul dX
bug repro. Smoke-tested only; full runs not done.

Gated attention (2026-11-16): see docs/GATED_ATTENTION.md. Decoder-only config key `gated_attention`
(none | headwise | elementwise, `AttnGate` in decoder_model.rs; `train_code --gate`) multiplies each
head's attention output by sigmoid(W_g norm(x)) before `o` (Qiu et al. 2025). Gates are
`YumonDecBrain.attn_gates` (last record field; `NgramDecBrain` is the pre-gate layout) and are created
last in init, so other weights match the ungated seed. `BlockJl` is now `BlockMaps` (+ `gate`). Run
names `_gateh` / `_gatee`; config `yumon-dec-base-pretrain-jl-ffn64-ngram-gated.json`. Tests, the Portal
checkpoint load and a smoke run with resume passed; A/B runs not done (val split is 299 samples).

Squared-ReLU MLP (2026-11-16): see docs/RELU2_MLP.md. Decoder-only config key `mlp_kind` (swiglu |
relu2, `MlpKind` in decoder_model.rs, `Relu2Mlp` in model.rs; `train_code --mlp`) swaps each block's
SwiGLU for w2(relu(w1 x)^2) (Primer). The MLPs are `YumonDecBrain.relu2_mlps` (last record field;
`GatedDecBrain` is the previous layout) and each block's `mlp` becomes a width-1 placeholder.
`mlp_weights`/wir_decoder are SwiGLU-only. Run name `_relu2`; config
`yumon-dec-base-pretrain-jl-ffn64-ngram-relu2.json` (5.79M vs 5.89M params; ff_dim 614 = same
weights). Tests and a smoke run with resume passed; A/B runs not done.
`src/bin/build_yumon_talk_vocab.rs` is fully commented out (committed), so `cargo check --bins` fails on it.
WIR Armageddon (2026-11-17): see docs/WIR.md "Armageddon 2070". `wir armageddon` (wir/src/armageddon.rs)
writes 23 0.2 programs into `examples/armageddon/` for the Entropy Engine game Armageddon 2070: the shared
`ar_sense` 5 x 5 grid program, infantry role brains (rifle/support/marksman/antiarmor) with squad modes,
suppression, cohesion and the player's call, the squad and strategic (12-slot) brains, and tank, transport,
helicopter, jet and mecha variants. Each is compiled and checked against `DeepProgram::eval` on random
in-domain inputs (`--cases`); `--export` writes the weights JSON the game imports with
`tools/ar_import_wir.mjs`. Argmax keys use `unit(n*score + tiebreak)`. `tests/armageddon.rs`: 2 tests.


RunPod bool element (2026-11-19): `CudaTrainBackend` / `CudaBf16TrainBackend` used u8 bools
(local WGPU: u32). A RunPod run of the medium-1 gated config reached val_loss 0.32 / top-3 97%
by batch 1,500 with incoherent generations, while the same config was normal locally (6.0 at
batch 1,500). Both CUDA aliases now use u32; unverified on RunPod until the next run. WGPU cannot
compile u8 bools, so this was not reproducible locally.
2026-11-20: with u32 the b16 runs (cp1, cp2) were fine, but moon (256 wide, 8 layers, b32)
leaked again: val_loss 1.89 in batches of 32 vs 17 nats/token for the same held-out samples
in the heatmap's batch of 3, generations degrading as loss fell. `train_code --batch-probe`
(src/brain/batch_probe.rs; PROBE_BATCHES/SEQ/VOCAB) checks flash, the N-Grammer and a small
decoder with the run's features for batch invariance and causality at b 1..128, seq 256,
vocab 8192, on the training backend. Pod BATCH_PROBE=1 env runs it instead of training.
First pod run: flash and N-Grammer batch-invariant and causal at b 1..128; the small decoder's
rows 1+ are garbage (5e11 x RMS) at every b >= 2, row 0 fine. Bisect added (shared-weight
matmul/Linear sweep, decoder one feature at a time); locally all pass except strided-transpose
matmul (`matmul_t`, the known WGPU bug, reported as known-bad, not used in training).

PyTorch decoder (2026-11-20): because of the CubeCL CUDA row-mixing bug, pod training of the
decoder moves to `python-train/train_dec.py` (dec_model.py, dec_data.py, generate_dec.py,
test_dec.py, Dockerfile.dec built from the repo root). It reads the Rust decoder config, the
PromptReply cache and yumon_bpe, and reproduces build_moe_batch/trim_batch, Burn's AdamW
settings and the linear LR. Ported: tied/factorized embedding, frozen JL ffn, N-Grammer,
headwise/elementwise gates, SwiGLU, interleaved RoPE, RMSNorm 1e-6. JL maps and centroids
are torch draws (not Rust StdRng). bf16 autocast on CUDA. val.csv logs the first 3 held-out
rows alone vs batched. 5 tests and a CPU smoke run (resume,
generation) passed. First pod run (moon shape, b32, checkpoints/runpod/yumon-pytorch-cp1):
val 2.85 at step 22k, alone = batched, sane generations.
Burn export (2026-11-20): `python-train/export_burn.py` (Burn-path state dict, metadata.json,
parity.json) + `import_torch_dec` bin (burn-store 0.20 `pytorch` feature, direct dependency;
burn's `store` feature lacks PytorchStore) write a normal decoder checkpoint dir for
`yumon_portal --checkpoint`. cp1: logits within 2.6e-5 of PyTorch on WGPU, argmax all equal.
`YUMON_PORTAL_CHECKPOINT=<dir> cargo test --release --features desktop --bin yumon_portal
checkpoint_inference -- --nocapture` chats through the Portal responder.

Pseudo-code fine-tune (2026-11-22): see docs/PSEUDO_CODE.md. `scripts/pseudo/` (Node, typescript
5.9.3): `to_pseudo.mjs` turns TS/JS units into v2 pseudo-code: lowercase, untyped, natural-language
keywords (`function f taking a {`, `variable x is`, `finish with`, `is at least`, `otherwise`,
`my x`, `empty array`) and a closed idiom table (`length of xs`, `add a to xs`, `(e for each x in xs)`,
`files in directory d`, ...). `prep.mjs` mixes groups (algorithms / utilities / app-self / app-glue,
by repo and by share of references outside the unit) under 254 `yumon_bpe` tokens (hyperfield's
tokenizer, same counts as Rust). `cache_samples --kind pseudo-code` (`FileKind::PseudoCode`,
`prepare_whole_text_samples`) writes one plain-text sample per record with `repo/file` in `pair.0`,
so full-cache validation holds out whole files. `training-cache/pseudo-ts/samples.bin`: 16,384 samples
from D:/projects/ts-code (13 repos incl. leetcode/algorithm/utility clones). `configs/yumon-pseudo-ts-cp1.json`
fine-tunes `checkpoints/runpod/yumon_cp1` at batch 4, LR 1e-4 -> 1e-5, out_dir `yumon-pseudo-ts-v2-cp1`,
`eval_stage: "pseudo"`. The v1 (code-like) run reached val top-3 71% but its output was not usable;
v2 not trained yet. Pseudo -> TS conversion (the harness) is not built.
`pseudo_preview` bin (2026-11-23) previews a checkpoint on starting comments (no separator, stops when braces
close, shape checks, report in `<checkpoint>/preview.md`); eval prompts for pseudo/code stages skip the chat
separator (`decoder_model::RAW_CONTINUATION`); `YumonDecBrain::forward_cached` is pub.

Engram (2026-11-24): see docs/ENGRAM.md. Decoder-only config section `engram` (`src/brain/engram.rs`,
after deepseek-ai/Engram engram_demo_v1.py; `train_code --engram N[xH[xD]][@L..]`): per layer, orders
2..=max_ngram of the surface token ids are hashed (XOR of odd multipliers, mod distinct primes per head)
into one table, a scalar gate sigmoid(signed_sqrt(<norm(key), norm(x)>/sqrt(w))) scales a zero-init
value projection, then value + silu(depthwise causal conv, dilation max_ngram). One stream (no
hyper-connections), no tokenizer compression. Independent of `ngram`; both in one config works.
`YumonDecBrain.engram` is the last record field (`Relu2DecBrain` = previous layout); KvCache carries
ids + conv inputs. Burn 0.20 Int `remainder` on WGPU is wrong for large values, so the hash uses
x - (x / p) * p. Config `yumon-dec-base-pretrain-jl-ffn64-ngram-gated-engram-local.json` (26.80M,
21.19M Engram). Tests and a smoke run with resume passed; real runs are Alex's. Not in python-train.
`swarm` `cargo check` currently fails inside burn-store 0.20.1 (pytorch lazy_data.rs), unrelated.

Looped core (2026-11-24): see docs/LOOPED.md. Decoder-only config section `loop` (`src/brain/looped.rs`;
`train_code --loop PxA-B[:inject]`, `none` = baseline): blocks A..=B run P times with shared weights, prelude
output re-injected before later passes (`add_norm` default = x + e rescaled to x's RMS; `add`, `none`). No new
weights and no record change; metadata key `loop`. N-Grammer/Engram/residual JL must not sit inside the core
(at A they run once). Each (block, pass) has its own KV slot (`looped::steps`, `kv_slots`); `forward_probe`
refuses looped models. Config `yumon-dec-base-pretrain-jl-ffn64-ngram-gated-engram-loop-local.json` (core 2-5 x2,
N-Grammer @0, Engram 4 heads x 16,384 rows @1, 6.63M). UHD 770: 64-66 s per 50 batches unlooped vs 72-82 looped.
Tests and smoke runs passed; real runs are Alex's.

Gherkin fine-tune (2026-11-27): see docs/GHERKIN.md. `scripts/gherkin/prep.mjs` turns the feature files in
`data/GivenWhenThen.json` (no step definitions or code) into `training-cache/gherkin/units.jsonl`: whole
features under 254 tokens, longer ones split at scenario boundaries with the header repeated; 2,347 samples
from 1,661 files. Cached with `cache_samples --kind pseudo-code`. `eval_stage: "gherkin"` (`gherkin_eval_prompts`,
raw continuation). `configs/yumon-gherkin-loop1.json` fine-tunes `checkpoints/runpod/loop1` at batch 4. Smoke run
passed; the real run is Alex's.
Procedural Gherkin (2026-11-27): `scripts/gherkin/generate.mjs` builds plain features (no tables/tags/outlines)
from 260 line templates, 17 domains and UI/API recipes (forms, lists, toolbars, editor, permissions, navigation,
settings, sign in/up, reset, CRUD API); 12,000 features, 2.44M tokens in `training-cache/gherkin-proc`.
`configs/yumon-gherkin-proc-loop1.json` (loop1, batch 4, 2 epochs, `eval_stage: "gherkin-proc"`, held-out domains
recipe/vehicle/playlist/course). Smoke run passed; the real run is Alex's.

Torus codebooks (2026-11-28): see docs/SOM.md (idea 1 of docs/SOL.md). `ngram.torus [rows, cols]` makes the
N-Grammer centroids a self-organizing map: the centroid loss weights every centroid by a Gaussian of torus distance
from the winner (`som_kernel`), sigma shrinking geometrically `sigma [start, end]` over `sigma_until` of training
(defaults [max side / 2, 0.5], 0.5); progress reaches it via `CausalLmTrain::forward_train_at` ->
`forward_aux_at`. Training-only (same forward, record, exports); sigma -> 0 = old loss. `engram.som [{order,
coarsen}]` adds one lookup per N-Grammer head over n-grams of coarse torus blocks (dense when (cells+1)^order <=
table_rows, else mod a prime), rows appended to the same table, codes from the latest N-Grammer at or before the
layer, KV cache carries them. Configs `yumon-shinebird-torus-local.json` (torus only) and
`yumon-shinebird-torus-engram-local.json` (+ SOM heads [3c2, 4c2], 4.40M vs 3.44M params). Not in python-train
(its NgramConfig rejects `torus`) or the model.ts export (refuses `engram.som`); `--ngram`/`--engram` overrides
drop the keys. Tests + a smoke run passed; real runs are Alex's.

Game-logic Gherkin (2026-11-29): see docs/GHERKIN.md "Game logic". `scripts/gherkin/game_logic.mjs` (importable: STEPS,
ARCHETYPES, EVAL_PROMPTS; generates only when run) writes rule-style Gherkin that defines a 2D game (Background = world,
Scenario = rule), 9 archetypes, TRAIN/TEST noun pools. `training-cache/gherkin-game` (10,000, 3.77M tokens), `-test` (400,
TEST nouns), `gherkin-mixed` (old proc-512 + game). Configs `yumon-gherkin-game-maxfly.json` (specialist) and
`yumon-gherkin-mixed-maxfly.json` (control), init the 512 maxfly; `eval_stage: "gherkin-game"`. `export_dec_safetensors
--eval-cache <samples.bin>` scores a whole cache (same test set for every checkpoint). Both configs pass --check; not trained.
Indie Machine compiles every generated feature (lib/gherkin-game).

Decoder growth (2026-12-03): see docs/GROW.md. `grow_dec` (src/brain/grow.rs) copies a decoder into a wider
(more heads, same head width) / wider-MLP / deeper (`--new-blocks`, identity) shape that starts with the
base's logits; target shape from a fine-tune config, parity gate on mean loss. relu2 only, no JL. Asset 3D
v3 configs `yumon-studio-asset-3d-v3-w192.json` (12.94M) and `-w384.json` (25.78M) start from
`checkpoints/yumon-gherkin-proc-512-maxfly-w192` / `-w384`; both pass --check, not trained.

Asset 3D grammar v4 (2026-12-03): see docs/GHERKIN.md "3D assets, grammar v4". No numbers: a part name
draws a Three.js object (geometry type + shape params, posture, median size) from a library built by
`scripts/gherkin/asset_3d_v4_import.mjs` over the import's train split and stored in grammar.json
`library`; text has look/rotation/placement/repeat words only, no When line. Shared rules in
`scripts/gherkin/asset_3d_v4.ts` (Node 24 runs the .ts; yumon-search `src/studio/render/asset4.ts` must
stay identical). `training-cache/gherkin-3d-v4-threejs` (+ `-test`) with samples.bin: 47.1 tokens/part
(v3 71.3), 20.8 parts/asset. `configs/studio/yumon-studio-asset-3d-v3-w384.json` now points at it.
Procedural generator and planner are still v3. Trained as `checkpoints/yumon-studio-asset-3d-v4` (10.38M, looped),
exported + int8 linked into Yumon Studio (held-out f32 loss 0.7329, top-1 80.5%).

DeepCrossAttention (2026-12-03): see docs/DCA.md (Heddes et al. 2025, arXiv 2502.06785). Decoder-only config
section `dca {k, prelude, score_norm}` (`src/brain/dca.rs`; `train_code --dca K[+prelude][+raw]`): per loop step,
a stack [input, prelude?, middle sum, last k outputs] and three GRN-v3 mixes (b init 1, prelude 0; w ~ N(0, 1e-3)
since Burn's relu grad at 0 is 0; scores on RMS-normed entries by default) give each block its q/k/v inputs; the
block pushes attn + mlp; a last mix feeds the final norm. Replaces loop injection (`inject` must be `none`). The
four forward loops are now one `trunk` (`Pass::Full`/`Cached`, `Stream::Plain`/`Dca`). `YumonDecBrain.dca` is the
last record field (`EngramDecBrain` = previous layout); `with_dca` retrofits via init_checkpoint; `--check` prints
param counts. Not in export_dec_safetensors / grow_dec / forward_probe / python-train. Configs
`configs/decoder-base/yumon-wavebird-128m-dca.json` (128.45M, 28 applications) and `-64m-dca.json` (63.73M, 22).
UHD 770, 64M, b2: 1.42 s/batch without, 1.70 with. Tests pass; real runs are Alex's.
