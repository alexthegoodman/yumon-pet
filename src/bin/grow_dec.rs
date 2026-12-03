//! Grows a decoder checkpoint to a wider / deeper shape that computes the same logits
//! (src/brain/grow.rs, docs/GROW.md), as the init_checkpoint for a fine-tune at more
//! capacity than the base was trained at.
//!
//!     cargo run --release --bin grow_dec -- --from <base dir> --config <fine-tune config.json> \
//!         --out <dir> [--new-blocks 4,9] [--samples <units.jsonl>]
//!
//! The target shape (embed_dim, attn_heads, ff_dim, n_layers, ngram, engram, loop) comes
//! from the fine-tune config; everything else from the base. The base's max_seq_len is
//! kept (a fine-tune may extend it). Before writing, the base and grown models run the
//! first `--count` texts of `--samples` (JSONL with "text"); logit and argmax agreement
//! are reported, and the mean next-token loss must agree within `--loss-tolerance`.
use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use clap::Parser;
use serde_json::Value;
use yumon_pet::brain::{
    decoder_model::{DecMetadata, YumonDecBrain},
    grow::{GrowPlan, grow},
};

type B = burn_cubecl::CubeBackend<cubecl::wgpu::WgpuRuntime, f32, i32, u32>;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    from: String,
    /// Fine-tune config with the target shape.
    #[arg(long)]
    config: String,
    #[arg(long)]
    out: String,
    /// Target block indices that are new identity blocks (comma separated).
    #[arg(long, value_delimiter = ',')]
    new_blocks: Vec<usize>,
    #[arg(long, default_value = "training-cache/gherkin-3d-v3-test/units.jsonl")]
    samples: String,
    #[arg(long, default_value_t = 8)]
    count: usize,
    /// Max |mean loss difference| (nats per token) allowed.
    #[arg(long, default_value_t = 0.05)]
    loss_tolerance: f64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Truncate parity samples to this many tokens (default: the base's max_seq_len).
    #[arg(long)]
    max_tokens: Option<usize>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = Default::default();
    B::seed(&device, args.seed);
    let (old, tokenizer, base) = YumonDecBrain::<B>::load(&args.from, &device)?;
    let mut meta: DecMetadata = serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(&args.from).join("metadata.json"))?)?;
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(&args.config)?)?;
    let num = |k: &str, d: usize| cfg.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize);
    meta.embed_dim = num("embed_dim", base.embed_dim);
    meta.hidden_units = num("hidden_units", meta.embed_dim);
    meta.attn_heads = num("attn_heads", base.attn_heads);
    meta.ff_dim = num("ff_dim", base.ff_dim);
    meta.n_layers = num("n_layers", base.n_layers);
    meta.ngram = cfg.get("ngram").map(|v| serde_json::from_value(v.clone())).transpose()?;
    meta.engram = cfg.get("engram").map(|v| serde_json::from_value(v.clone())).transpose()?;
    meta.looped = cfg.get("loop").map(|v| serde_json::from_value(v.clone())).transpose()?;
    meta.epochs_trained = 0;
    meta.val_loss = None;
    let target = meta.config();
    let plan = GrowPlan { new_blocks: args.new_blocks.clone(), seed: args.seed, ..Default::default() };
    let model = grow(&old, &target, &plan, &device)?;
    println!("grew {:.2}M -> {:.2}M params: width {} -> {} ({} -> {} heads), ff {} -> {}, blocks {} -> {}",
        base.param_count() as f64 / 1e6, target.param_count() as f64 / 1e6, base.embed_dim, target.embed_dim,
        base.attn_heads, target.attn_heads, base.ff_dim, target.ff_dim, base.n_layers, target.n_layers);

    // Parity on real text: report logit / argmax agreement, gate on next-token loss.
    let texts: Vec<String> = std::fs::read_to_string(&args.samples).with_context(|| args.samples.clone())?
        .lines().take(args.count)
        .map(|l| Ok(serde_json::from_str::<Value>(l)?["text"].as_str().context("no text")?.to_string()))
        .collect::<Result<_>>()?;
    ensure!(!texts.is_empty(), "no samples in {}", args.samples);
    let (mut worst, mut loss_base, mut loss_grown) = (0f32, 0f64, 0f64);
    for (i, text) in texts.iter().enumerate() {
        let ids: Vec<i32> = tokenizer.encode(text).into_iter().take(args.max_tokens.unwrap_or(base.max_seq_len)).map(|t| t as i32).collect();
        let seq = ids.len();
        let run = |m: &YumonDecBrain<B>| -> Vec<f32> {
            let t = Tensor::<B, 2, Int>::from_ints(TensorData::new(ids.clone(), [1, seq]), &device);
            m.forward(t).into_data().convert::<f32>().to_vec().unwrap()
        };
        let (a, b) = (run(&old), run(&model));
        let vocab = a.len() / seq;
        let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
        let nll = |v: &[f32]| -> f64 {
            (0..seq - 1).map(|p| {
                let row = &v[p * vocab..(p + 1) * vocab];
                let top = row.iter().copied().fold(f32::MIN, f32::max) as f64;
                let lse = top + row.iter().map(|&x| (x as f64 - top).exp()).sum::<f64>().ln();
                lse - row[ids[p + 1] as usize] as f64
            }).sum::<f64>() / (seq - 1) as f64
        };
        let same = (0..seq).filter(|&p| argmax(&a[p * vocab..(p + 1) * vocab]) == argmax(&b[p * vocab..(p + 1) * vocab])).count();
        let (la, lb) = (nll(&a), nll(&b));
        println!("sample {i}: {seq} tokens, max |diff| {diff:.2e}, argmax {same}/{seq}, loss base {la:.5} grown {lb:.5}");
        worst = worst.max(diff);
        loss_base += la / texts.len() as f64;
        loss_grown += lb / texts.len() as f64;
    }
    println!("mean loss base {loss_base:.5}, grown {loss_grown:.5}");
    ensure!((loss_base - loss_grown).abs() <= args.loss_tolerance,
        "mean loss differs by {:.4} > {}", (loss_base - loss_grown).abs(), args.loss_tolerance);
    std::fs::create_dir_all(&args.out)?;
    model.save(&args.out, &tokenizer, &meta)?;
    println!("wrote {} (worst logit diff {worst:.2e})", args.out);
    Ok(())
}
