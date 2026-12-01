// Generates configs/yumon-studio-*.json from the maxfly base architecture.
// Usage: node scripts/make_studio_configs.mjs
import fs from "node:fs";
import path from "node:path";

const SHINEBIRD_INIT =
  "checkpoints/yumon-shinebird-maxfly/code_128h_8l_8a_512ff_512len_b16_DecoderOnly_f32_tok256_ngram64x8_at0_som16x4_sig4-0.5_until0.25_engram4x3x16_r8192_som3c2-4c2_at1-5_loop3x2-4_gatee_relu2_tied";
const GHERKIN_INIT =
  "checkpoints/yumon-gherkin-proc-512-maxfly/code_128h_8l_8a_512ff_512len_b8_DecoderOnly_f32_tok256_ngram64x8_at0_som16x4_sig4-0.5_until0.25_engram4x3x16_r8192_som3c2-4c2_at1-5_loop3x2-4_gatee_relu2_tied";

function baseConfig({ cache, init_checkpoint, out_dir, eval_stage }) {
  return {
    architecture: "decoder-only",
    source: "../rust-code",
    cache,
    tokenizer: "yumon_bpe",
    init_checkpoint,
    max_seq_len: 512,
    exclude_dirs: [".git", "target", "node_modules"],
    seed: 4815162342,
    vocab_size: 8192,
    token_embed_dim: 256,
    embed_dim: 128,
    n_layers: 8,
    attn_heads: 8,
    mlp_kind: "relu2",
    ff_dim: 512,
    batch_size: 8,
    epochs: 2,
    first_lr: 0.0001,
    last_lr: 0.00001,
    validation_fraction: 0.03,
    heatmap_every: 250,
    out_dir,
    tie_embeddings: true,
    eval_stage,
    ngram: {
      layers: [0],
      num_clusters: 64,
      heads: 8,
      loss_weight: 0.25,
      seed: 1,
      torus: [16, 4],
      sigma: [4, 0.5],
      sigma_until: 0.25,
    },
    gated_attention: "elementwise",
    engram: {
      layers: [1, 5],
      max_ngram: 4,
      heads: 3,
      head_dim: 16,
      table_rows: 8192,
      kernel: 4,
      seed: 0,
      som: [
        { order: 3, coarsen: 2 },
        { order: 4, coarsen: 2 },
      ],
    },
    loop: {
      core: [2, 4],
      passes: 3,
      inject: "add_norm",
    },
  };
}

const SPECS = [
  // Non-Gherkin + Router (init from yumon-shinebird-maxfly)
  { name: "router", cache: "training-cache/ng-router/samples.bin", init: SHINEBIRD_INIT, stage: "pseudo-code" },
  { name: "summarizer", cache: "training-cache/ng-summarizer/samples.bin", init: SHINEBIRD_INIT, stage: "pseudo-code" },
  { name: "extractor", cache: "training-cache/ng-extractor/samples.bin", init: SHINEBIRD_INIT, stage: "pseudo-code" },
  { name: "categorizer", cache: "training-cache/ng-categorizer/samples.bin", init: SHINEBIRD_INIT, stage: "pseudo-code" },
  // Gherkin IR specialists (init from yumon-gherkin-proc-512-maxfly)
  { name: "crud-api", cache: "training-cache/gherkin-crud-api/samples.bin", init: GHERKIN_INIT, stage: "gherkin-proc" },
  { name: "ui-logic", cache: "training-cache/gherkin-ui-logic/samples.bin", init: GHERKIN_INIT, stage: "gherkin-proc" },
  { name: "idea", cache: "training-cache/gherkin-idea/samples.bin", init: GHERKIN_INIT, stage: "gherkin-proc" },
  { name: "ml-arch", cache: "training-cache/gherkin-ml-arch/samples.bin", init: GHERKIN_INIT, stage: "gherkin-proc" },
  { name: "short-article", cache: "training-cache/gherkin-article/samples.bin", init: GHERKIN_INIT, stage: "gherkin-proc" },
  { name: "motion-video", cache: "training-cache/gherkin-motion/samples.bin", init: GHERKIN_INIT, stage: "gherkin-proc" },
  { name: "asset-3d", cache: "training-cache/gherkin-3d/samples.bin", init: GHERKIN_INIT, stage: "gherkin-proc" },
];

for (const s of SPECS) {
  const cfg = baseConfig({
    cache: s.cache,
    init_checkpoint: s.init,
    out_dir: `checkpoints/yumon-studio-${s.name}`,
    eval_stage: s.stage,
  });
  const outPath = path.join("configs", `yumon-studio-${s.name}.json`);
  fs.writeFileSync(outPath, JSON.stringify(cfg, null, 2) + "\n");
  console.log("wrote", outPath);
}
