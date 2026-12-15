//! Lossless Rust corpus preparation. No prompts, captions, or JSON targets.
#[cfg(test)]
#[path = "../../tests/code_corpus/mod.rs"]
mod tests;
use std::{collections::HashSet, path::{Path, PathBuf}};
use anyhow::{Context, Result, ensure};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::{AddedToken, Tokenizer, models::bpe::{BPE, BpeTrainerBuilder},
    pre_tokenizers::byte_level::ByteLevel, models::TrainerWrapper};
use super::{BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, bpe::{BpeTokenizer, TokenizerKind},
    samples::{Action, CardinalDir, Sample, WorldContext}};

/// Missing architecture fields in older configs keep the dense decoder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CodeArchitecture {
    #[default]
    DecoderOnly,
    Moe,
    #[serde(rename = "xlstm")]
    XLstm,
    /// Mamba-2 SSD blocks (mamba2_model.rs); settings in the `mamba` section.
    #[serde(rename = "mamba2")]
    Mamba2,
    EncoderDecoder,
    /// Stock Burn transformer (no flash attention, RoPE or custom blocks) as a baseline.
    Reference,
}

/// Paths are relative to the working directory, so the same config works in /app.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CodeConfig {
    pub architecture: CodeArchitecture,
    pub num_experts: usize,
    pub top_k: usize,
    /// Number of shared experts per block that run unconditionally on all tokens (DeepSeek-style).
    #[serde(default)]
    pub num_shared_experts: usize,
    /// Whether to tie input embeddings to the output token head (weight tying).
    #[serde(default)]
    pub tie_embeddings: bool,
    pub source: PathBuf,
    pub cache: PathBuf,
    /// Optional data directory (`training-cache`) holding `documented/` and
    /// `undocumented/` tier files; see `code_data`. Only tiers 1-3 are trained.
    pub curriculum: Option<PathBuf>,
    /// Optional frozen Rust books stage (`cache_samples --rust-docs`), trained
    /// alone for the first `pretrain_epochs`. Exclusive with `pretrain_code`.
    pub docs: Option<PathBuf>,
    /// Pretrain on every sample in `cache` (code.bin) for the first
    /// `pretrain_epochs`, minus the curriculum's held-out files, before the tiers.
    pub pretrain_code: bool,
    /// Raw-code cache for `pretrain_code` (default `cache`). Built at this config's
    /// `max_seq_len` by `cache_samples --pretrain-cache`, so a longer context can
    /// pretrain on items `code.bin` skipped while the tiers keep using `code.bin`.
    pub pretrain_cache: Option<PathBuf>,
    /// Minimum code tokens per pretraining sample (0 = off). Shorter items are packed
    /// with their neighbours from the same file, in source order, until a block
    /// reaches it; a file's short remainder joins its last block or is dropped.
    pub pretrain_min_tokens: usize,
    /// Epochs of the pretraining stage (default 1); they count toward `epochs`.
    pub pretrain_epochs: usize,
    /// Optional replay of the pretraining stage afterwards: target share of each
    /// later epoch's supervised tokens, as a rotating window. 0 (default) = none.
    #[serde(alias = "docs_share")]
    pub pretrain_share: f64,
    pub tokenizer: String,
    pub max_seq_len: usize,
    pub exclude_dirs: Vec<String>,
    pub seed: u64,
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub n_layers: usize,
    pub attn_heads: usize,
    pub ff_dim: usize,
    pub batch_size: usize,
    pub epochs: usize,
    pub first_lr: f64,
    pub last_lr: f64,
    pub validation_fraction: f64,
    pub out_dir: PathBuf,
    /// Overfit sanity run on this many fixed low-tier training sequences: no
    /// docs/curriculum replay, dropout 0, constant `first_lr`, validation on the
    /// same sequences. Loss should fall below ~0.1; stalling above 1 points at
    /// label shifting, loss masking or padding.
    pub overfit_samples: Option<usize>,
    /// Save a per-token loss heatmap, position/token loss plots and a token-colored
    /// held-out text view every N optimizer steps (and at step 1). 0 disables.
    pub heatmap_every: usize,
    /// Optional adaptive learning-value loss weighting (docs/ADAPTIVE_LEARNING.md).
    /// Absent = plain cross-entropy with no extra statistics.
    pub adaptive_loss: Option<super::adaptive_loss::AdaptiveLossConfig>,
    /// Optional MoE depth tiers with per-tier experts and exit gates
    /// (docs/ADAPTIVE_DEPTH.md). Replaces num_experts/top_k/ff_dim; tier layers
    /// must add up to n_layers.
    pub adaptive_depth: Option<super::adaptive_depth::AdaptiveDepthConfig>,
    /// MoE grouped-query attention: key/value heads shared by attn_heads / kv_heads
    /// query heads each. Absent = one per query head (MHA). Shrinks the KV cache.
    pub kv_heads: Option<usize>,

    pub aux_loss_weight: f64,
    pub z_loss_weight: f64,
    /// Path to a pretrained base checkpoint directory or model to initialize weights from
    /// for SFT or post-training without requiring cache identity match.
    #[serde(default)]
    pub init_checkpoint: Option<PathBuf>,
    /// Temperature hyperparameter beta for Direct Preference Optimization (DPO). Default is 0.1.
    #[serde(default)]
    pub dpo_beta: Option<f64>,
    /// Optional evaluation prompt stage: "base", "sft", "dpo", "code", or "kilo".
    /// When omitted, auto-detected from cache/model objective or defaults to "base".
    #[serde(default)]
    pub eval_stage: Option<String>,
    /// Optimizer experiment (docs/OPTIMIZERS.md): {"kind": "adamw" | "slbfgs" | "fsecant", ...}.
    /// Absent = AdamW. The experimental kinds are MoE-only.
    pub optimizer: Option<super::optimizers::OptimizerConfig>,
    /// MoE / decoder-only token embedding width when it should differ from
    /// `embed_dim` (the model width); learned projections map between them (and
    /// back for a tied head). Absent = embed_dim.
    pub token_embed_dim: Option<usize>,
    /// MoE router overrides: first_lr / last_lr / weight_decay / init_std
    /// (docs/OPTIMIZERS.md). Absent = the run's values, one optimizer for everything.
    pub router: Option<super::optimizers::ParamGroupConfig>,
    /// MoE routed + shared expert overrides; same fields as `router`.
    pub experts: Option<super::optimizers::ParamGroupConfig>,
    /// Mamba-2 settings (d_state, expand, d_conv, chunk_size, mlp); architecture
    /// "mamba2" only. Absent = defaults. attn_heads is the number of SSM heads.
    pub mamba: Option<super::mamba2_model::Mamba2Settings>,
    /// Shuffle training samples every epoch. Absent = shuffle unless the cache
    /// header has an `order` (e.g. a difficulty-sorted `cache_yumon_talk` cache,
    /// trained easiest first each epoch).
    pub shuffle: Option<bool>,
    /// Johnson-Lindenstrauss projection experiment (docs/JL.md); architecture
    /// "decoder-only" only. `{"site": "none"}` is the baseline arm.
    pub jl: Option<super::jl::JlSet>,
    /// N-Grammer layers (docs/NGRAMMER.md); architecture "decoder-only" only.
    pub ngram: Option<super::ngrammer::NgramConfig>,
    /// Gated attention (docs/GATED_ATTENTION.md): "none" (default), "headwise" or
    /// "elementwise"; architecture "decoder-only" only.
    pub gated_attention: super::decoder_model::AttnGate,
    /// Decoder-only block MLP: swiglu (default) or relu2 (decoder_model::MlpKind).
    pub mlp_kind: super::decoder_model::MlpKind,
    /// Decoder-only attention variant: flash (default) or selective (decoder_model::AttnKind).
    pub attention: super::decoder_model::AttnKind,
    /// Engram layers (docs/ENGRAM.md); architecture "decoder-only" only.
    pub engram: Option<super::engram::EngramConfig>,
    /// Looped core blocks (docs/LOOPED.md); architecture "decoder-only" only.
    #[serde(rename = "loop")]
    pub looped: Option<super::looped::LoopConfig>,
    /// DeepCrossAttention (docs/DCA.md); architecture "decoder-only" only.
    pub dca: Option<super::dca::DcaConfig>,
    /// Byte Latent Transformer / byte LM run (docs/BLT.md); `train_code` hands the
    /// prepared cache to `blt::run`.
    pub blt: Option<super::blt::BltConfig>,
    /// Drop this many of the hardest difficulty deciles (0-9) from a
    /// difficulty-sorted cache before the validation split, e.g. 2 keeps the
    /// easiest 80% (the deciles `cache_yumon_talk` prints). 0 keeps everything.
    pub drop_hardest_deciles: usize,
}

impl Default for CodeConfig {
    fn default() -> Self {
        Self {
            architecture: CodeArchitecture::DecoderOnly, num_experts: 4, top_k: 1, num_shared_experts: 0, tie_embeddings: false,
            source: "../rust-code".into(), cache: "training-cache/code.bin".into(), curriculum: None, docs: None,
            pretrain_code: false, pretrain_cache: None, pretrain_min_tokens: 0, pretrain_epochs: 1, pretrain_share: 0.0,
            tokenizer: "yumon_code_bpe".into(), max_seq_len: 512,
            exclude_dirs: [".git", "target", "node_modules"].map(String::from).to_vec(),
            seed: 4815162342, vocab_size: 16384, embed_dim: 512, n_layers: 16,
            attn_heads: 16, ff_dim: 2048, batch_size: 8, epochs: 15,
            first_lr: 2e-4, last_lr: 2e-5, validation_fraction: 0.01,
            out_dir: "/workspace/checkpoints/yumon-code".into(),
            overfit_samples: None, heatmap_every: 250, adaptive_loss: None, adaptive_depth: None, kv_heads: None,
            aux_loss_weight: 0.01,
            z_loss_weight: 0.001,
            init_checkpoint: None,
            dpo_beta: None,
            eval_stage: None,
            optimizer: None,
            token_embed_dim: None,
            router: None,
            experts: None,
            mamba: None, shuffle: None, jl: None, ngram: None, gated_attention: Default::default(), mlp_kind: Default::default(), attention: Default::default(), engram: None, looped: None, dca: None, blt: None, drop_hardest_deciles: 0,
        }
    }
}

impl CodeConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let config: Self = serde_json::from_slice(&std::fs::read(path)
            .with_context(|| format!("reading {}", path.display()))?)?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_experts > 0 && self.top_k > 0 && self.top_k <= self.num_experts,
            "require num_experts > 0 and 1 <= top_k <= num_experts");
        ensure!(self.max_seq_len >= 2, "max_seq_len must be >= 2");
        ensure!(self.overfit_samples != Some(0), "overfit_samples must be positive");
        ensure!(self.pretrain_share >= 0.0 && self.pretrain_share < 1.0, "pretrain_share must be in [0, 1)");
        ensure!(!(self.pretrain_code && self.docs.is_some()), "use either pretrain_code or docs, not both");
        ensure!(!self.pretrain_code || self.curriculum.is_some(),
            "pretrain_code needs `curriculum`; without it `cache` is already the whole training set");
        ensure!(self.pretrain_cache.is_none() || self.pretrain_code, "pretrain_cache needs pretrain_code");
        ensure!(self.pretrain_min_tokens == 0 || self.pretrain_code, "pretrain_min_tokens needs pretrain_code");
        ensure!(self.pretrain_min_tokens < self.max_seq_len, "pretrain_min_tokens must be below max_seq_len");
        if self.pretrain_code || self.docs.is_some() {
            ensure!(self.pretrain_epochs > 0 && self.pretrain_epochs < self.epochs,
                "pretrain_epochs must be at least 1 and leave epochs for the curriculum");
        }
        ensure!(self.vocab_size >= 260, "vocab_size must cover 256 bytes and four special tokens");
        ensure!(self.embed_dim > 0 && self.attn_heads > 0 && self.embed_dim % self.attn_heads == 0,
            "embed_dim must be positive and divisible by attn_heads");
        ensure!((self.embed_dim / self.attn_heads) % 2 == 0, "RoPE requires an even head dimension");
        ensure!(self.n_layers > 0 && self.ff_dim > 0 && self.batch_size > 0 && self.epochs > 0,
            "layers, ff_dim, batch_size and epochs must be positive");
        ensure!(self.first_lr.is_finite() && self.last_lr.is_finite() && self.first_lr > 0.0
            && self.last_lr > 0.0 && self.last_lr <= self.first_lr, "invalid learning-rate range");
        ensure!(self.validation_fraction > 0.0 && self.validation_fraction < 1.0,
            "validation_fraction must be between 0 and 1");
        if let Some(adaptive) = &self.adaptive_loss { adaptive.validate()?; }
        if let Some(optimizer) = &self.optimizer {
            optimizer.validate()?;
            ensure!(*optimizer == super::optimizers::OptimizerConfig::Adamw || self.architecture == CodeArchitecture::Moe,
                "optimizer kinds other than adamw require architecture \"moe\"");
            ensure!(!optimizer.needs_probe() || self.dpo_beta.is_none(),
                "slbfgs probe curvature re-runs the CE loss; use curvature \"ema\" for DPO");
        }
        if self.architecture == CodeArchitecture::Mamba2 {
            self.mamba.clone().unwrap_or_default().validate(self.embed_dim, self.attn_heads)?;
        } else {
            ensure!(self.mamba.is_none(), "mamba settings require architecture \"mamba2\"");
        }
        if let Some(kv) = self.kv_heads {
            ensure!(self.architecture == CodeArchitecture::Moe, "kv_heads requires architecture \"moe\"");
            ensure!(kv > 0 && self.attn_heads % kv == 0, "attn_heads must be a positive multiple of kv_heads");
        }
        if let Some(depth) = &self.adaptive_depth {
            depth.validate()?;
            ensure!(self.architecture == CodeArchitecture::Moe, "adaptive_depth requires architecture \"moe\"");
            ensure!(depth.total_layers() == self.n_layers,
                "adaptive_depth tier layers add up to {}, but n_layers is {}", depth.total_layers(), self.n_layers);
        }
        if self.num_shared_experts > 0 {
            ensure!(self.architecture == CodeArchitecture::Moe, "num_shared_experts requires architecture \"moe\"");
        }
        if let Some(dim) = self.token_embed_dim {
            ensure!(matches!(self.architecture, CodeArchitecture::Moe | CodeArchitecture::DecoderOnly),
                "token_embed_dim requires architecture \"moe\" or \"decoder-only\"");
            ensure!(dim > 0, "token_embed_dim must be positive");
        }
        for (group, cfg) in [(super::optimizers::ParamGroup::Router, &self.router), (super::optimizers::ParamGroup::Experts, &self.experts)] {
            let Some(cfg) = cfg else { continue };
            ensure!(self.architecture == CodeArchitecture::Moe, "{} requires architecture \"moe\"", group.name());
            cfg.validate(group)?;
        }
        if let Some(init) = &self.init_checkpoint {
            ensure!(init.exists(), "init_checkpoint path does not exist: {}", init.display());
        }
        ensure!(self.drop_hardest_deciles < 10, "drop_hardest_deciles must be 0-9");
        ensure!(self.drop_hardest_deciles == 0 || self.curriculum.is_none(),
            "drop_hardest_deciles applies to a difficulty-sorted cache, not a curriculum");
        if let Some(jl) = &self.jl {
            ensure!(self.architecture == CodeArchitecture::DecoderOnly, "jl requires architecture \"decoder-only\"");
            jl.validate(self.embed_dim, self.attn_heads, self.n_layers)?;
        }
        if let Some(ng) = &self.ngram {
            ensure!(self.architecture == CodeArchitecture::DecoderOnly, "ngram requires architecture \"decoder-only\"");
            let jl = self.jl.as_ref().filter(|j| j.active());
            ng.validate(self.n_layers, |l| jl.map_or(self.embed_dim, |j| j.width_at(self.embed_dim, l)))?;
        }
        if let Some(e) = &self.engram {
            ensure!(self.architecture == CodeArchitecture::DecoderOnly, "engram requires architecture \"decoder-only\"");
            e.validate(self.n_layers)?;
        }
        if let Some(c) = &self.looped {
            ensure!(self.architecture == CodeArchitecture::DecoderOnly, "loop requires architecture \"decoder-only\"");
            let mut before: Vec<(&str, usize)> = Vec::new();
            if let Some(n) = &self.ngram { before.extend(n.layers.iter().map(|&l| ("ngram", l))); }
            if let Some(e) = &self.engram { before.extend(e.layers.iter().map(|&l| ("engram", l))); }
            if let Some(r) = self.jl.as_ref().filter(|j| j.active()).and_then(|j| j.site(super::jl::JlSite::Residual)) {
                before.push(("residual jl", r.from_layer));
            }
            c.validate(self.n_layers, &before)?;
        }
        if let Some(d) = &self.dca {
            ensure!(self.architecture == CodeArchitecture::DecoderOnly, "dca requires architecture \"decoder-only\"");
            let residual_jl = self.jl.as_ref().filter(|j| j.active()).and_then(|j| j.site(super::jl::JlSite::Residual)).is_some();
            d.validate(residual_jl, self.looped.as_ref())?;
        }
        ensure!(self.gated_attention.is_none() || self.architecture == CodeArchitecture::DecoderOnly,
            "gated_attention requires architecture \"decoder-only\"");
        ensure!(self.mlp_kind.is_swiglu() || self.architecture == CodeArchitecture::DecoderOnly,
            "mlp_kind requires architecture \"decoder-only\"");
        ensure!(self.attention.is_flash() || self.architecture == CodeArchitecture::DecoderOnly,
            "attention requires architecture \"decoder-only\"");
        if let Some(blt) = &self.blt {
            ensure!(self.architecture == CodeArchitecture::DecoderOnly, "blt requires architecture \"decoder-only\"");
            ensure!(self.jl.is_none() && self.ngram.is_none() && self.adaptive_loss.is_none() && self.optimizer.is_none()
                && self.gated_attention.is_none() && self.mlp_kind.is_swiglu() && self.attention.is_flash() && self.engram.is_none() && self.looped.is_none() && self.dca.is_none(),
                "blt runs take no jl, ngram, engram, loop, dca, gated_attention, mlp_kind, attention, adaptive_loss or optimizer section");
            blt.validate(self)?;
        }
        Ok(())
    }
}

pub fn rust_files(config: &CodeConfig) -> Result<Vec<PathBuf>> {
    ensure!(config.source.is_dir(), "Rust source folder does not exist: {}", config.source.display());
    let mut files = Vec::new();
    for entry in walkdir::WalkDir::new(&config.source).follow_links(false).into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_type().is_dir()
            || !config.exclude_dirs.iter().any(|name| e.file_name() == name.as_str())) {
        let entry = entry.context("walking Rust source folder")?;
        if entry.file_type().is_file() && entry.path().extension().is_some_and(|x| x == "rs") {
            files.push(entry.into_path());
        }
    }
    files.sort();
    ensure!(!files.is_empty(), "No .rs files found in {}", config.source.display());
    Ok(files)
}

/// Byte-level BPE, with no normalization and complete byte coverage.
pub fn train_tokenizer(files: &[PathBuf], vocab_size: usize, output: &str) -> Result<()> {
    ensure!(!Path::new(output).join("tokenizer.json").exists(), "tokenizer already exists: {output}");
    let mut tokenizer = Tokenizer::new(BPE::default());
    tokenizer.with_pre_tokenizer(ByteLevel::new(false, true, true));
    tokenizer.with_decoder(ByteLevel::default());
    let mut trainer: TrainerWrapper = BpeTrainerBuilder::new().vocab_size(vocab_size)
        .initial_alphabet(ByteLevel::alphabet()).min_frequency(2)
        .special_tokens(["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
            .map(|s| AddedToken::from(s, true)).to_vec()).build().into();
    let paths = files.iter().map(|p| p.to_str().map(String::from)
        .context("tokenizer source path is not UTF-8")).collect::<Result<Vec<_>>>()?;
    tokenizer.train_from_files(&mut trainer, paths).map_err(|e| anyhow::anyhow!("{e}"))?;
    BpeTokenizer { vocab_size: tokenizer.get_vocab_size(true), inner: tokenizer }.save(output)
}

pub fn load_tokenizer(path: &str) -> Result<TokenizerKind> {
    let mut tok = BpeTokenizer::load(path)?;
    ensure!(tok.inner.get_normalizer().is_none(), "Code tokenizer must have no normalizer; create one with --train-code-tokenizer");
    ensure!(tok.inner.get_truncation().is_none() && tok.inner.get_padding().is_none(),
        "Code tokenizer must not truncate or pad during encoding");
    let special_variants: [&[&str]; 4] = [
        &["<PAD>", "<pad>"],
        &["<BOS>", "<s>", "<bos>"],
        &["<EOS>", "</s>", "<eos>"],
        &["<UNK>", "<unk>"],
    ];
    for (id, variants) in special_variants.iter().enumerate() {
        let found = variants.iter().any(|&name| tok.inner.token_to_id(name) == Some(id as u32));
        ensure!(found, "invalid special token ID for {}", variants[0]);
    }
    // Source string literals like "<PAD>" must be ordinary code, not control IDs.
    tok.inner.set_encode_special_tokens(true);
    Ok(TokenizerKind::Bpe(tok))
}

/// Extract complete structs, enums and functions using Rust syntax, never brace counting.
/// Methods retain the original impl/trait header and a closing brace. Attributes
/// and doc comments belong to their item; macro bodies are not expanded.
fn rust_units(text: &str) -> Result<Vec<(String, usize)>> {
    use syn::spanned::Spanned;
    fn slice(text: &str, span: proc_macro2::Span) -> Result<&str> {
        text.get(span.byte_range()).context("Rust parser returned an invalid source span")
    }
    fn collect(text: &str, items: &[syn::Item], units: &mut Vec<(String, usize)>) -> Result<()> {
        for item in items {
            match item {
                syn::Item::Struct(_) | syn::Item::Enum(_) | syn::Item::Fn(_) => {
                    units.push((slice(text, item.span())?.to_owned(), item.span().start().line));
                }
                syn::Item::Mod(module) => {
                    if let Some((_, items)) = &module.content { collect(text, items, units)?; }
                }
                syn::Item::Impl(block) => {
                    let header = text.get(item.span().byte_range().start..block.brace_token.span.open().byte_range().end)
                        .context("invalid impl header span")?;
                    for member in &block.items {
                        if let syn::ImplItem::Fn(function) = member {
                            units.push((format!("{header}\n{}\n}}", slice(text, function.span())?), function.span().start().line));
                        }
                    }
                }
                syn::Item::Trait(block) => {
                    let header = text.get(item.span().byte_range().start..block.brace_token.span.open().byte_range().end)
                        .context("invalid trait header span")?;
                    for member in &block.items {
                        if let syn::TraitItem::Fn(function) = member {
                            // Only functions with bodies, not abstract signatures.
                            if function.default.is_some() {
                                units.push((format!("{header}\n{}\n}}", slice(text, function.span())?), function.span().start().line));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
    // syn removes BOM/shebang text before assigning spans. Slice the same
    // substring so item offsets remain accurate (the shebang newline stays).
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let file = syn::parse_file(text).context("parsing Rust source (no partial-block fallback)")?;
    let text = if let Some(shebang) = &file.shebang { &text[shebang.len()..] } else { text };
    let mut units = Vec::new();
    collect(text, &file.items, &mut units)?;
    Ok(units)
}

/// One complete struct/enum/function per sample. Oversized items are reported and
/// skipped, never truncated. Increase max_seq_len to include larger items.
pub fn chunk_source(text: &str, tokenizer: &TokenizerKind, max_seq_len: usize, source: &str) -> Result<Vec<Sample>> {
    ensure!(max_seq_len >= 2, "max_seq_len must be >= 2");
    let TokenizerKind::Bpe(tok) = tokenizer else { anyhow::bail!("Code requires byte-level BPE") };
    let units = rust_units(text).with_context(|| format!("parsing {source}"))?;
    let budget = max_seq_len - 1; // input BOS + code; targets code + EOS
    let mut samples = Vec::new();
    let mut skipped = 0;
    let mut largest = 0;
    for (unit, line) in &units {
        let encoding = tok.inner.encode(unit.as_str(), false).map_err(|e| anyhow::anyhow!("{e}"))?;
        let code = encoding.get_ids();
        ensure!(code.iter().all(|&id| id > 3), "Code contains a control or unknown token");
        ensure!(tok.inner.decode(code, false).map_err(|e| anyhow::anyhow!("{e}"))? == *unit,
            "Tokenizer does not preserve source bytes for {source}:{line}");
        if code.len() > budget {
            skipped += 1;
            largest = largest.max(code.len() + 1);
            if skipped <= 5 {
                eprintln!("[CodeChunks] skipped {source}:{line}: complete item needs max_seq_len >= {} (configured {max_seq_len})", code.len() + 1);
            }
            continue;
        }
        let mut input_ids = vec![BOS_TOKEN];
        input_ids.extend(code.iter().map(|&x| x as usize));
        let mut target_labels: Vec<usize> = code.iter().map(|&x| x as usize).collect();
        target_labels.push(EOS_TOKEN);
        input_ids.resize(max_seq_len, PAD_TOKEN);
        target_labels.resize(max_seq_len, PAD_TOKEN);
        samples.push(Sample { input_ids, target_labels, action: Action::Sit,
            motion_dir: CardinalDir::None, world: WorldContext::default(),
            target_json: String::new(), pair: (source.into(), format!("line {line}")) });
    }
    println!("[CodeChunks] {source}: {} whole items cached, {skipped} oversized items skipped, {} eligible items; largest skipped needs context {largest}", samples.len(), units.len());
    Ok(samples)
}

pub fn prepare(config: &CodeConfig, files: &[PathBuf], tokenizer: &TokenizerKind, limit: Option<usize>) -> Result<Vec<Sample>> {
    let mut samples = Vec::new();
    let mut seen = HashSet::new();
    let mut unparsed = 0;
    for path in files {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        if text.trim().is_empty() || !seen.insert(Sha256::digest(text.as_bytes())) { continue; }
        let relative = path.strip_prefix(&config.source)?.to_string_lossy().replace('\\', "/");
        // Corpora carry deliberately invalid Rust (e.g. syntax-highlighting fixtures).
        if let Err(e) = syn::parse_file(&text) {
            eprintln!("[CodeChunks] skipped {relative}: not valid Rust ({e})");
            unparsed += 1;
            continue;
        }
        samples.extend(chunk_source(&text, tokenizer, config.max_seq_len, &relative)
            .with_context(|| format!("chunking {}", path.display()))?);
    }
    samples.shuffle(&mut StdRng::seed_from_u64(config.seed));
    if let Some(limit) = limit { samples.truncate(limit); }
    ensure!(!samples.is_empty(), "No complete Rust structs/functions fit the context; increase max_seq_len or choose another corpus");
    println!("Prepared {} chunks from {} discovered Rust files (duplicate files removed, {unparsed} unparseable skipped)", samples.len(), files.len());
    Ok(samples)
}

/// Split by source file so neighboring chunks never leak into validation.
pub fn split_validation(samples: Vec<Sample>, config: &CodeConfig) -> Result<(Vec<Sample>, Vec<Sample>)> {
    let held_out = validation_files(&samples, config)?;
    let (validation, training) = samples.into_iter().partition(|s| held_out.contains(&s.pair.0));
    Ok((training, validation))
}

pub fn validation_files(samples: &[Sample], config: &CodeConfig) -> Result<HashSet<String>> {
    validation_file_set(samples.iter().map(|s| s.pair.0.clone()).collect(), config)
}

pub fn validation_file_set(mut files: Vec<String>, config: &CodeConfig) -> Result<HashSet<String>> {
    files.sort(); files.dedup();
    ensure!(files.len() >= 2, "Code training needs at least two distinct nonempty files for held-out validation");
    files.shuffle(&mut StdRng::seed_from_u64(config.seed));
    let count = ((files.len() as f64 * config.validation_fraction).ceil() as usize).clamp(1, files.len() - 1);
    Ok(files[..count].iter().cloned().collect())
}

/// Fit the Code BPE on the training pool of the tier files (held-out files excluded) and
/// write only `<output>/tokenizer.json`. An existing tokenizer needs `replace`; anything
/// tokenized with it (`code.bin`, the Rust books stage) must then be rebuilt.
pub fn train_tokenizer_from_data(config: &CodeConfig, output: &str, replace: bool) -> Result<()> {
    use super::code_data::{self, Kind};
    let root = config.curriculum.as_ref().context("tokenizer training needs `curriculum` (the data directory) in the config")?;
    let target = Path::new(output).join("tokenizer.json");
    ensure!(replace || !target.exists(), "{} exists; pass --replace to overwrite it", target.display());
    let mut records = Vec::new();
    for tier in 0..code_data::TIERS.len() {
        for kind in [Kind::Documented, Kind::Undocumented] {
            records.extend(code_data::scan(&code_data::file(root, kind, tier))?.records);
        }
    }
    ensure!(!records.is_empty(), "no samples in {}; generate documented samples first", root.display());
    let held_out = code_data::held_out_files(records.iter().map(|r| r.path.as_str()), config)?;
    let work = std::env::temp_dir().join(format!("yumon-bpe-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&work)?;
    let corpus = work.join("corpus.txt");
    let mut used = 0;
    {
        use std::io::Write;
        let mut file = std::io::BufWriter::new(std::fs::File::create(&corpus)?);
        for record in records.iter().filter(|r| !held_out.contains(&r.path)) {
            writeln!(file, "{}", record.text)?;
            used += 1;
        }
        file.flush()?;
    }
    println!("Fitting Code BPE on {used} training samples; {} held-out files excluded", held_out.len());
    let fitted = work.join("fit");
    let result = train_tokenizer(&[corpus], config.vocab_size, fitted.to_str().context("temp path must be UTF-8")?)
        .and_then(|()| {
            std::fs::create_dir_all(output)?;
            std::fs::copy(fitted.join("tokenizer.json"), &target)?;
            Ok(())
        });
    let _ = std::fs::remove_dir_all(&work);
    result
}
