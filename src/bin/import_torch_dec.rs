//! Imports a PyTorch decoder (python-train/train_dec.py) as a YumonDecBrain checkpoint.
//!
//!     python python-train/export_burn.py --checkpoint <run> --out <dir>
//!     cargo run --release --bin import_torch_dec -- <dir>
//!
//! Reads <dir>/metadata.json, tokenizer.json and torch_weights.pt (Burn module paths,
//! nn.Linear layout; burn-store's PyTorch adapter transposes Linear weights), fails if any
//! weight besides the tied head's unused placeholder is missing or left over, writes
//! <dir>/model.bin, then reloads it and compares logits on WGPU with parity.json.
use anyhow::{Context, Result, bail, ensure};
use burn::prelude::*;
use burn_store::{ModuleSnapshot, PytorchStore};
use yumon_pet::brain::{
    bpe::{BpeTokenizer, TokenizerKind},
    decoder_model::{DecMetadata, YumonDecBrain},
};

type B = burn_cubecl::CubeBackend<cubecl::wgpu::WgpuRuntime, f32, i32, u32>;

#[derive(serde::Deserialize)]
struct ParityCase {
    tokens: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

fn main() -> Result<()> {
    let dir = std::env::args().nth(1).context("usage: import_torch_dec <dir from export_burn.py>")?;
    let path = std::path::Path::new(&dir);
    let device = Default::default();
    let metadata: DecMetadata = serde_json::from_str(&std::fs::read_to_string(path.join("metadata.json"))?)?;
    let config = metadata.config();
    let mut model = config.init::<B>(&device);

    let mut store = PytorchStore::from_file(path.join("torch_weights.pt")).allow_partial(true);
    let result = model.load_from(&mut store).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    // Tied models keep a 1 x 1 `token_head` that is never used.
    let missing: Vec<_> = result.missing.iter()
        .filter(|(p, _)| !(config.tie_embeddings && p.starts_with("token_head.")))
        .collect();
    if !missing.is_empty() || !result.unused.is_empty() || !result.errors.is_empty() {
        println!("{result}");
        bail!("weights do not match the Burn model: {} missing, {} unused, {} errors",
            missing.len(), result.unused.len(), result.errors.len());
    }
    println!("loaded {} tensors ({} params)", result.applied.len(), config.param_count());

    let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load(&dir)?);
    model.save(&dir, &tokenizer, &metadata)?;
    println!("wrote {}", path.join("model.bin").display());

    // Reload from disk, as the Portal will, and compare with the PyTorch logits.
    let (model, _, _) = YumonDecBrain::<B>::load(&dir, &device)?;
    let cases: Vec<ParityCase> = serde_json::from_str(&std::fs::read_to_string(path.join("parity.json"))?)?;
    let mut worst = 0f32;
    for (i, case) in cases.iter().enumerate() {
        let seq = case.tokens.len();
        let tokens = Tensor::<B, 2, Int>::from_ints(TensorData::new(case.tokens.clone(), [1, seq]), &device);
        let logits: Vec<f32> = model.forward(tokens).into_data().convert::<f32>().to_vec().unwrap();
        let vocab = logits.len() / seq;
        let (mut max_diff, mut argmax_same) = (0f32, 0);
        for (pos, reference) in case.logits.iter().enumerate() {
            let row = &logits[pos * vocab..(pos + 1) * vocab];
            max_diff = row.iter().zip(reference).map(|(a, b)| (a - b).abs()).fold(max_diff, f32::max);
            let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            argmax_same += (argmax(row) == argmax(reference)) as usize;
        }
        println!("parity case {i}: {seq} positions, max |burn - torch| {max_diff:.2e}, argmax equal {argmax_same}/{seq}");
        worst = worst.max(max_diff);
    }
    // fp32 on both sides; anything near 1e-2 means a real mismatch, not rounding.
    ensure!(worst < 1e-2, "logits differ by {worst:.2e}; the Burn model does not match the PyTorch one");
    println!("ok: {dir} is a decoder checkpoint (yumon_portal --checkpoint {dir})");
    Ok(())
}
