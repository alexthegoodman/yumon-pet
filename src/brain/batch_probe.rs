//! Batch-size probe: checks that the decoder's forward pass treats every row on its
//! own and never reads ahead, at batch sizes up to 128 and the real sequence length.
//!
//! A RunPod run at batch 32 (moon, 2026-11-20) reached val_loss 1.89 in batches of 32
//! while the same held-out samples in a batch of 3 scored 17 nats/token, and its
//! generations got worse as loss fell: something in the CUDA forward let rows see
//! data they should not. These checks run each piece at every batch size:
//!
//! - batch invariance: rows 0, B/2 and B-1 run alone give the same output as in the batch;
//! - causality: changing every position after `t` (in every row) leaves positions <= t alone.
//!
//! Pieces: flash attention vs a plain softmax reference, the N-Grammer layer (16 heads x
//! 256 clusters, so its distance tensor has the run's size), and a small decoder with the
//! run's features (tied, factorized embedding, JL ffn, N-Grammer, elementwise gate). Widths
//! are small; batch, sequence, vocab and n-gram sizes are real, since a kernel bug that
//! depends on tensor size needs the real sizes to show up.
//!
//! `train_code --batch-probe` runs it on the training backend (CUDA on RunPod, WGPU
//! locally); `cargo test --release batch_probe -- --ignored` runs it on WGPU.

use anyhow::Result;
use burn::tensor::{Distribution, Int, Tensor, TensorData, activation::softmax, backend::Backend};

use super::decoder_model::{AttnGate, YumonDecBrainConfig};
use super::flash_attn::backend::{FlashAttention, causal_flash_attention};
use super::jl::JlSet;
use super::samples::TrainingStage;
use super::ngrammer::{NgramConfig, NgramLayer};

pub struct ProbeOptions {
    pub batches: Vec<usize>,
    pub seq: usize,
    pub vocab: usize,
    /// Largest allowed max |a - b| / rms(b). Different batch shapes may tile matmuls
    /// differently, so this is not 0; a leak is orders of magnitude larger.
    pub tolerance: f32,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self { batches: vec![1, 2, 3, 4, 8, 16, 32, 64, 128], seq: 256, vocab: 8192, tolerance: 1e-3 }
    }
}

impl ProbeOptions {
    /// Defaults, overridden by PROBE_BATCHES (comma list), PROBE_SEQ and PROBE_VOCAB.
    pub fn from_env() -> Result<Self> {
        let mut o = Self::default();
        if let Ok(s) = std::env::var("PROBE_BATCHES") {
            o.batches = s.split(',').map(|b| b.trim().parse()).collect::<Result<_, _>>()?;
        }
        if let Ok(s) = std::env::var("PROBE_SEQ") { o.seq = s.parse()?; }
        if let Ok(s) = std::env::var("PROBE_VOCAB") { o.vocab = s.parse()?; }
        Ok(o)
    }
}

/// One result line.
pub struct Check {
    pub piece: &'static str,
    pub batch: usize,
    pub what: String,
    pub error: f32,
    pub ok: bool,
    /// Reported but not counted: a path training does not use (strided-transpose matmul,
    /// already known wrong on WGPU, see `tied_logits`).
    pub info: bool,
}

fn values<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().to_vec().unwrap()
}

/// Max |a - b| divided by the RMS of `b`, so the error is scale-free (fresh logits are
/// ~0.01, where an absolute tolerance would hide a leak). NaN or inf counts as infinite.
fn rel_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    if a.iter().chain(b).any(|x| !x.is_finite()) { return f32::INFINITY; }
    let rms = (b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>() / b.len() as f64).sqrt() as f32;
    let worst = a.iter().zip(b).fold(0.0f32, |w, (x, y)| w.max((x - y).abs()));
    worst / rms.max(1e-12)
}

fn sample_rows(batch: usize) -> Vec<usize> {
    let mut rows = vec![0, batch / 2, batch - 1];
    rows.dedup();
    rows
}

/// Deterministic token ids in [4, vocab), avoiding PAD/BOS/EOS/SEP.
fn tokens(batch: usize, seq: usize, vocab: usize, seed: u64) -> Vec<i32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..batch * seq).map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (4 + (s >> 33) % (vocab as u64 - 4)) as i32
    }).collect()
}

fn naive_causal<B: Backend>(q: Tensor<B, 4>, k: Tensor<B, 4>, v: Tensor<B, 4>) -> Tensor<B, 4> {
    let [_, _, seq, dim] = q.dims();
    let future = Tensor::<B, 2, burn::tensor::Bool>::tril_mask([seq, seq], 0, &q.device()).unsqueeze::<4>();
    let scores = q.matmul(k.transpose()) / (dim as f64).sqrt();
    softmax(scores.mask_fill(future, -1e9), 3).matmul(v)
}

/// Runs every check, printing one line each. Returns all results; `ok` is false on any failure.
pub fn run<B: Backend + FlashAttention>(device: &B::Device, o: &ProbeOptions) -> Vec<Check> {
    let mut out = Vec::new();
    let mut push = |c: Check| {
        println!("{:<6} {:<10} b={:<4} {:<34} max rel err {:.2e}",
            if c.ok { "ok" } else if c.info { "known" } else { "FAIL" }, c.piece, c.batch, c.what, c.error);
        out.push(c);
    };
    let seq = o.seq;
    let t = seq / 2 - 1; // last position that must not change when later ones do
    let check = |piece, batch, what: String, error: f32| Check { piece, batch, what, error, ok: error <= o.tolerance, info: false };

    // Flash attention: [B, 2 heads, seq, 32] (the moon run's head_dim).
    for &b in &o.batches {
        B::seed(device, b as u64);
        let rand = || Tensor::<B, 4>::random([b, 2, seq, 32], Distribution::Normal(0.0, 1.0), device);
        let (q, k, v) = (rand(), rand(), rand());
        let full = causal_flash_attention(q.clone(), k.clone(), v.clone());
        push(check("flash", b, "matches softmax reference".into(),
            rel_error(&values(full.clone()), &values(naive_causal(q.clone(), k.clone(), v.clone())))));
        for r in sample_rows(b) {
            let one = |x: &Tensor<B, 4>| x.clone().slice([r..r + 1]);
            let alone = causal_flash_attention(one(&q), one(&k), one(&v));
            push(check("flash", b, format!("row {r} alone"), rel_error(&values(alone), &values(one(&full)))));
        }
        let noise = Tensor::<B, 4>::random([b, 2, seq - t - 1, 32], Distribution::Normal(0.0, 1.0), device);
        let change = |x: Tensor<B, 4>| x.slice_assign([0..b, 0..2, t + 1..seq, 0..32], noise.clone());
        let changed = causal_flash_attention(change(q), change(k), change(v));
        push(check("flash", b, format!("positions <= {t} after later change"), rel_error(
            &values(changed.slice([0..b, 0..2, 0..t + 1, 0..32])),
            &values(full.slice([0..b, 0..2, 0..t + 1, 0..32])))));
    }

    // N-Grammer: width 64, 16 heads x 256 clusters (head_dim 4), as in the moon config.
    let ngram = NgramConfig { layers: vec![0], num_clusters: 256, heads: 16, loss_weight: 0.25, seed: 1, torus: None, sigma: None, sigma_until: None };
    let layer = NgramLayer::<B>::new(&ngram, 64, 0, device);
    for &b in &o.batches {
        B::seed(device, 1000 + b as u64);
        let x = Tensor::<B, 3>::random([b, seq, 64], Distribution::Normal(0.0, 1.0), device);
        let full = layer.forward(x.clone(), None, None, 0.25, None).x;
        for r in sample_rows(b) {
            let alone = layer.forward(x.clone().slice([r..r + 1]), None, None, 0.25, None).x;
            push(check("ngram", b, format!("row {r} alone"), rel_error(&values(alone), &values(full.clone().slice([r..r + 1])))));
        }
        let noise = Tensor::<B, 3>::random([b, seq - t - 1, 64], Distribution::Normal(0.0, 1.0), device);
        let changed = layer.forward(x.slice_assign([0..b, t + 1..seq, 0..64], noise), None, None, 0.25, None).x;
        push(check("ngram", b, format!("positions <= {t} after later change"), rel_error(
            &values(changed.slice([0..b, 0..t + 1, 0..64])), &values(full.slice([0..b, 0..t + 1, 0..64])))));
    }

    // Small decoder with the moon run's features. Logits are compared per sampled row
    // only, so the full [B, seq, vocab] tensor is never read back.
    let config = YumonDecBrainConfig::new(o.vocab, TrainingStage::Language)
        .with_embed_dim(64).with_n_layers(2).with_attn_heads(2).with_ff_dim(128)
        .with_max_seq_len(seq).with_dropout_rate(0.0)
        .with_tie_embeddings(true).with_token_embed_dim(Some(32))
        .with_jl(Some(JlSet::parse("ffn:16@0").expect("jl spec")))
        .with_ngram(Some(ngram.clone()))
        .with_gated_attention(AttnGate::Elementwise);
    let model = config.init::<B>(device);
    let v = o.vocab;
    for &b in &o.batches {
        let ids = tokens(b, seq, v, b as u64);
        let input = |ids: Vec<i32>, rows: usize| Tensor::<B, 2, Int>::from_ints(TensorData::new(ids, [rows, seq]), device);
        let full = model.forward(input(ids.clone(), b));
        for r in sample_rows(b) {
            let alone = model.forward(input(ids[r * seq..(r + 1) * seq].to_vec(), 1));
            push(check("model", b, format!("row {r} alone"),
                rel_error(&values(alone), &values(full.clone().slice([r..r + 1, 0..seq, 0..v])))));
        }
        let mut later = ids.clone();
        let fresh = tokens(b, seq, v, 7777 + b as u64);
        for row in 0..b {
            for p in t + 1..seq { later[row * seq + p] = fresh[row * seq + p]; }
        }
        let changed = model.forward(input(later, b));
        for r in sample_rows(b) {
            let part = |x: Tensor<B, 3>| values(x.slice([r..r + 1, 0..t + 1, 0..v]));
            push(check("model", b, format!("row {r}: positions <= {t} after later change"),
                rel_error(&part(changed.clone()), &part(full.clone()))));
        }
    }

    // Bisect 1: batched matmul against a shared [k, n] weight, the shape of every
    // Linear, JL map and the tied head. `matmul` broadcasts w.unsqueeze(), `matmul_t`
    // uses a strided transpose (as E^T without the contiguous copy), `linear` is burn's
    // Linear. Each is compared per row with the same product done as one 2D matmul.
    let pair = [2usize, 32];
    for &b in &pair {
        for &k in &[16usize, 32, 64, 128, 256, 512] {
            for &n in &[16usize, 32, 64, 128, 256, 512, o.vocab] {
                B::seed(device, (b * 100_000 + k * 1000 + n) as u64);
                let x = Tensor::<B, 3>::random([b, seq, k], Distribution::Normal(0.0, 1.0), device);
                let w = Tensor::<B, 2>::random([k, n], Distribution::Normal(0.0, 1.0), device);
                let w_t = Tensor::<B, 2>::random([n, k], Distribution::Normal(0.0, 1.0), device);
                let lin = burn::nn::LinearConfig::new(k, n).with_bias(false).init::<B>(device);
                let flat = |x: &Tensor<B, 3>, w: Tensor<B, 2>| x.clone().reshape([b * seq, k]).matmul(w).reshape([b, seq, n]);
                let cases: [(&'static str, Tensor<B, 3>, Tensor<B, 3>); 3] = [
                    ("matmul", x.clone().matmul(w.clone().unsqueeze::<3>()), flat(&x, w.clone())),
                    ("matmul_t", x.clone().matmul(w_t.clone().transpose().unsqueeze::<3>()), flat(&x, w_t.transpose())),
                    ("linear", lin.forward(x.clone()), flat(&x, lin.weight.val())),
                ];
                // Ground truth in f64 on the host for row b-1, first 4 positions: says which of
                // the 3D and 2D products is wrong. Loose tolerance: the GPU may use TF32.
                {
                    let (r, p_n) = (b - 1, 4.min(seq));
                    let xs = values(x.clone().slice([r..r + 1, 0..p_n, 0..k]));
                    let ws = values(w.clone());
                    let host: Vec<f32> = (0..p_n).flat_map(|p| (0..n).map(move |j| (p, j))).map(|(p, j)|
                        (0..k).map(|i| xs[p * k + i] as f64 * ws[i * n + j] as f64).sum::<f64>() as f32).collect();
                    let head = |t: Tensor<B, 3>| values(t.slice([r..r + 1, 0..p_n, 0..n]));
                    for (piece, t) in [("host_3d", x.clone().matmul(w.clone().unsqueeze::<3>())), ("host_2d", flat(&x, w.clone()))] {
                        let e = rel_error(&head(t), &host);
                        push(Check { piece, batch: b, what: format!("k {k} n {n}: row {r} vs f64"), error: e, ok: e <= 2e-2, info: false });
                    }
                }
                for (piece, got, want) in cases {
                    let r = b - 1;
                    let row = |t: Tensor<B, 3>| values(t.slice([r..r + 1, 0..seq, 0..n]));
                    let mut c = check(piece, b, format!("k {k} n {n}: row {r} vs 2D"), rel_error(&row(got), &row(want)));
                    c.info = piece == "matmul_t";
                    push(c);
                }
            }
        }
    }

    // Bisect 2: the small decoder with one feature at a time; rows 1 and B-1 alone vs in batch.
    let base = YumonDecBrainConfig::new(o.vocab, TrainingStage::Language)
        .with_embed_dim(64).with_n_layers(2).with_attn_heads(2).with_ff_dim(128)
        .with_max_seq_len(seq).with_dropout_rate(0.0);
    let variants: [(&'static str, YumonDecBrainConfig); 7] = [
        ("plain", base.clone()),
        ("tied", base.clone().with_tie_embeddings(true)),
        ("tok32", base.clone().with_token_embed_dim(Some(32))),
        ("tied+tok32", base.clone().with_tie_embeddings(true).with_token_embed_dim(Some(32))),
        ("jl", base.clone().with_jl(Some(JlSet::parse("ffn:16@0").expect("jl spec")))),
        ("gate", base.clone().with_gated_attention(AttnGate::Elementwise)),
        ("ngram", base.clone().with_ngram(Some(ngram.clone()))),
    ];
    for (piece, config) in variants {
        let model = config.init::<B>(device);
        for &b in &pair {
            let ids = tokens(b, seq, v, 31 + b as u64);
            let input = |ids: Vec<i32>, rows: usize| Tensor::<B, 2, Int>::from_ints(TensorData::new(ids, [rows, seq]), device);
            let full = model.forward(input(ids.clone(), b));
            for r in [1, b - 1].into_iter().collect::<std::collections::BTreeSet<_>>() {
                let alone = model.forward(input(ids[r * seq..(r + 1) * seq].to_vec(), 1));
                push(check(piece, b, format!("row {r} alone"),
                    rel_error(&values(alone), &values(full.clone().slice([r..r + 1, 0..seq, 0..v])))));
            }
        }
    }
    out
}

/// `run` plus a summary; errors when any check failed.
pub fn run_and_report<B: Backend + FlashAttention>(device: &B::Device, o: &ProbeOptions) -> Result<()> {
    println!("Batch probe: batches {:?}, seq {}, vocab {}, tolerance {:.0e}", o.batches, o.seq, o.vocab, o.tolerance);
    let checks = run::<B>(device, o);
    let failed: Vec<&Check> = checks.iter().filter(|c| !c.ok && !c.info).collect();
    let known = checks.iter().filter(|c| !c.ok && c.info).count();
    println!("{} checks, {} failed, {} known-bad (strided transpose, not used in training)", checks.len(), failed.len(), known);
    for c in &failed {
        println!("  FAIL {} b={} {} ({:.2e})", c.piece, c.batch, c.what, c.error);
    }
    anyhow::ensure!(failed.is_empty(), "batch probe: {} of {} checks failed", failed.len(), checks.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_cubecl::CubeBackend;
    use cubecl::wgpu::WgpuRuntime;

    type Inner = CubeBackend<WgpuRuntime, f32, i32, u32>;

    /// Small sizes so the default test run stays quick.
    #[test]
    fn batch_probe_small() {
        let o = ProbeOptions { batches: vec![1, 3, 8], seq: 40, vocab: 64, ..Default::default() };
        run_and_report::<Inner>(&Default::default(), &o).unwrap();
    }

    /// The causality check must catch attention that reads ahead.
    #[test]
    fn batch_probe_detects_a_leak() {
        let device = Default::default();
        let (b, seq, t) = (4, 40, 19);
        let rand = |n: usize| Tensor::<Inner, 4>::random([b, 2, n, 32], Distribution::Normal(0.0, 1.0), &device);
        let (q, k, v) = (rand(seq), rand(seq), rand(seq));
        let unmasked = |q: Tensor<Inner, 4>, k: Tensor<Inner, 4>, v: Tensor<Inner, 4>|
            softmax(q.matmul(k.transpose()) / 32f64.sqrt(), 3).matmul(v);
        let full = unmasked(q.clone(), k.clone(), v.clone());
        let noise = rand(seq - t - 1);
        let change = |x: Tensor<Inner, 4>| x.slice_assign([0..b, 0..2, t + 1..seq, 0..32], noise.clone());
        let changed = unmasked(change(q), change(k), change(v));
        let early = |x: Tensor<Inner, 4>| values(x.slice([0..b, 0..2, 0..t + 1, 0..32]));
        assert!(rel_error(&early(changed), &early(full)) > 0.1);
    }

    /// Full sizes (batch up to 128, seq 256, vocab 8192); PROBE_* env vars override.
    #[test]
    #[ignore = "heavy GPU probe; run with --ignored"]
    fn batch_probe_full() {
        run_and_report::<Inner>(&Default::default(), &ProbeOptions::from_env().unwrap()).unwrap();
    }
}
