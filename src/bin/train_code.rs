#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    use clap::Parser;
    use yumon_pet::brain::{code_corpus::CodeConfig, train::run_code};
    #[derive(Parser)]
    #[command(about = "Train Yumon Code locally or on RunPod from a prepared Rust cache")]
    struct Args {
        #[arg(long, default_value = "configs/yumon-code.json")]
        config: std::path::PathBuf,
        /// Validate config, tokenizer, cache and file split without GPU/model training.
        #[arg(long)]
        check: bool,
        /// Require the low/mild/moderate curriculum (used by the RunPod image).
        #[arg(long, conflicts_with = "smoke_test")]
        require_curriculum: bool,
        /// Run tiny CUDA/FP32 MoE training and checkpoint checks; no corpus/config required.
        #[arg(long, conflicts_with = "check")]
        smoke_test: bool,
        /// Check flash attention, the N-Grammer and a small decoder for batch invariance and
        /// causality at batch sizes 1..128 on the training backend (src/brain/batch_probe.rs);
        /// PROBE_BATCHES / PROBE_SEQ / PROBE_VOCAB override. No config needed.
        #[arg(long, conflicts_with_all = ["check", "smoke_test"])]
        batch_probe: bool,
        /// Override `adaptive_loss.mode` (disabled, difficulty, difficulty_progress,
        /// frequency) so experiment arms share one config file.
        #[arg(long)]
        adaptive_mode: Option<String>,
        /// Number of shared experts per block (DeepSeek-style) that run unconditionally on all tokens.
        #[arg(long)]
        num_shared_experts: Option<usize>,
        /// Tie input embeddings to the output token head (weight tying).
        #[arg(long)]
        tie_embeddings: Option<bool>,
        /// Initialize weights from a base model directory or checkpoint for fine-tuning.
        #[arg(long)]
        init_checkpoint: Option<std::path::PathBuf>,
        /// Evaluation prompt stage: "base", "sft", "dpo", or "code".
        #[arg(long, alias = "eval-stage", alias = "eval_stage")]
        stage: Option<String>,
        /// JL projection arm (docs/JL.md): `none`, `SITE:DIM` or `SITE:DIM@LAYER`,
        /// SITE = residual | attention | ffn, optional `+learned` suffix; comma-separated
        /// to stack sites. Replaces the config's `jl` maps, keeping their seed and ff_dim.
        #[arg(long)]
        jl: Option<String>,
        /// N-Grammer arm (docs/NGRAMMER.md): `none` or `K[xH][@L1,L2]` (clusters, heads, blocks
        /// each layer sits before), e.g. `64x4@0`. Keeps the config's loss_weight and seed.
        #[arg(long)]
        ngram: Option<String>,
        /// Engram arm (docs/ENGRAM.md): `none` or `N[xH[xD]][@L1,L2]` (largest n-gram order,
        /// hash heads per order, row width, blocks each layer sits before), e.g. `3x8x16@1`.
        /// Keeps the config's table_rows, kernel and seed.
        #[arg(long)]
        engram: Option<String>,
        /// Loop arm (docs/LOOPED.md): `none` or `PxA-B[:inject]` (passes, first-last core
        /// block, inject none | add | add_norm), e.g. `2x2-5`.
        #[arg(long = "loop")]
        looped: Option<String>,
        /// DeepCrossAttention arm (docs/DCA.md): `none` or `K[+prelude][+raw]`, e.g. `2+prelude`.
        #[arg(long)]
        dca: Option<String>,
        /// Gated attention arm (docs/GATED_ATTENTION.md): none | headwise | elementwise.
        #[arg(long)]
        gate: Option<String>,
        /// Block MLP arm (docs/RELU2_MLP.md): swiglu | relu2.
        #[arg(long)]
        mlp: Option<String>,
        /// Attention variant: flash | selective.
        #[arg(long)]
        attention: Option<String>,
    }
    let args = Args::parse();
    if args.smoke_test {
        return yumon_pet::brain::train::cuda_moe_smoke_test();
    }
    if args.batch_probe {
        use yumon_pet::brain::{batch_probe, train::TrainBackend};
        type Inner = <TrainBackend as burn::tensor::backend::AutodiffBackend>::InnerBackend;
        return batch_probe::run_and_report::<Inner>(&Default::default(), &batch_probe::ProbeOptions::from_env()?);
    }
    let mut config = CodeConfig::load(&args.config)?;
    if let Some(init) = args.init_checkpoint {
        config.init_checkpoint = Some(init);
    }
    if let Some(stage) = args.stage {
        config.eval_stage = Some(stage);
    }
    if let Some(shared) = args.num_shared_experts {
        config.num_shared_experts = shared;
    }
    if let Some(tie) = args.tie_embeddings {
        config.tie_embeddings = tie;
    }
    if let Some(mode) = &args.adaptive_mode {
        let adaptive = config.adaptive_loss.as_mut()
            .ok_or_else(|| anyhow::anyhow!("--adaptive-mode needs an adaptive_loss section in the config"))?;
        adaptive.mode = serde_json::from_value(serde_json::Value::String(mode.clone()))?;
        adaptive.enabled = true;
    }
    if let Some(spec) = &args.jl {
        let mut arm = yumon_pet::brain::jl::JlSet::parse(spec)?;
        if let Some(base) = config.jl.take() {
            // Keep the config's seed, and the narrow ff_dim of a residual map.
            for j in &mut arm.0 {
                j.seed = base.0[0].seed;
                if let Some(same) = base.0.iter().find(|b| b.site == j.site) {
                    j.seed = same.seed;
                    j.ff_dim = same.ff_dim;
                }
            }
        }
        config.jl = Some(arm);
        config.validate()?;
    }
    if let Some(spec) = &args.ngram {
        let mut arm = yumon_pet::brain::ngrammer::NgramConfig::parse(spec)?;
        if let (Some(arm), Some(base)) = (arm.as_mut(), config.ngram.as_ref()) {
            arm.loss_weight = base.loss_weight;
            arm.seed = base.seed;
        }
        config.ngram = arm;
        config.validate()?;
    }
    if let Some(spec) = &args.engram {
        let mut arm = yumon_pet::brain::engram::EngramConfig::parse(spec)?;
        if let (Some(arm), Some(base)) = (arm.as_mut(), config.engram.as_ref()) {
            arm.table_rows = base.table_rows;
            arm.kernel = base.kernel;
            arm.seed = base.seed;
        }
        config.engram = arm;
        config.validate()?;
    }
    if let Some(spec) = &args.looped {
        config.looped = yumon_pet::brain::looped::LoopConfig::parse(spec)?;
        config.validate()?;
    }
    if let Some(spec) = &args.dca {
        config.dca = yumon_pet::brain::dca::DcaConfig::parse(spec)?;
        config.validate()?;
    }
    if let Some(spec) = &args.gate {
        config.gated_attention = yumon_pet::brain::decoder_model::AttnGate::parse(spec)?;
        config.validate()?;
    }
    if let Some(spec) = &args.mlp {
        config.mlp_kind = yumon_pet::brain::decoder_model::MlpKind::parse(spec)?;
        config.validate()?;
    }
    if let Some(spec) = &args.attention {
        config.attention = yumon_pet::brain::decoder_model::AttnKind::parse(spec)?;
        config.validate()?;
    }
    anyhow::ensure!(
        !args.require_curriculum || config.curriculum.is_some(),
        "this launch requires a curriculum bucket directory in the config"
    );
    run_code(&config, args.check)
}

#[cfg(target_arch = "wasm32")]
fn main() {
    eprintln!("Yumon Code training requires RunPod.");
}
