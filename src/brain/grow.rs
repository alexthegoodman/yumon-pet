//! Function-preserving growth of a trained decoder into a wider / deeper one
//! (docs/GROW.md), so a fine-tune can start from the base's behaviour with more
//! capacity than the base was trained at.
//!
//! The grown model computes the same logits as the base (up to RMSNorm's epsilon):
//! - Residual width W -> W'. The base's residual dims are placed inside the wider
//!   stream and every writer to the residual (embed_in, o, MLP w2, N-Grammer out,
//!   Engram value) gets zero columns for the new dims, so they start at zero. Every
//!   RMSNorm over the residual then sees rms scaled by sqrt(W / W'), which its gain
//!   absorbs. Readers (q, k, v, gate, w1, head_down, ...) get fresh weights on the
//!   new dims: they read zeros, so nothing changes, but gradients reach them.
//! - With an N-Grammer the residual splits into `ngram.heads` contiguous chunks, so
//!   the base's dims go to the front of each wider chunk (chunk i keeps its dims),
//!   and the centroids are scaled so every argmin is unchanged.
//! - Attention grows by heads at the same head width (RoPE frequencies and the
//!   1/sqrt(head_dim) scale depend on it): new heads get fresh q/k/v/gate rows and
//!   zero rows in `o`.
//! - MLP hidden units grow with fresh w1 columns and zero w2 rows.
//! - New blocks (`GrowPlan::new_blocks`) are identity: zero `o` and w2.
use super::decoder_model::{MlpKind, YumonDecBrain, YumonDecBrainConfig};
use anyhow::{Context, Result, bail, ensure};
use burn::prelude::*;
use burn_store::{ModuleSnapshot, TensorSnapshot};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::HashMap;

pub struct GrowPlan {
    /// Target block indices that are new (identity) blocks; the base's blocks fill
    /// the other indices in order.
    pub new_blocks: Vec<usize>,
    /// Std of the N-Grammer `out` rows for the new embedding dims. They read zeros,
    /// but if they were zero too (as `out` is at init) neither they nor the new
    /// bigram columns would ever get a gradient.
    pub bridge_std: f32,
    pub seed: u64,
}
impl Default for GrowPlan {
    fn default() -> Self { Self { new_blocks: Vec::new(), bridge_std: 0.02, seed: 0 } }
}

/// What a new entry starts as.
#[derive(Clone, Copy)]
enum Fill { Fresh, Zero, Normal(f32) }

/// Index maps from the base into the target.
struct Maps {
    /// Base residual dim -> target residual dim.
    res: Vec<usize>,
    /// Base block -> target block.
    block: Vec<usize>,
    /// RMSNorm gain scale for norms over the residual: sqrt(W / W').
    res_scale: f32,
    /// N-Grammer head width, base and target.
    dh: (usize, usize),
}

/// Checks the target is a grown copy of `old` and returns the block map.
fn check(old: &YumonDecBrainConfig, new: &YumonDecBrainConfig, plan: &GrowPlan) -> Result<Vec<usize>> {
    ensure!(old.vocab_size == new.vocab_size, "vocab differs");
    ensure!(old.tie_embeddings == new.tie_embeddings, "tie_embeddings differs");
    ensure!(old.effective_token_embed_dim() == new.effective_token_embed_dim(),
        "token embedding width differs ({} vs {}); the table is copied as is", old.effective_token_embed_dim(), new.effective_token_embed_dim());
    ensure!(old.jl.as_ref().is_none_or(|j| !j.active()) && new.jl.as_ref().is_none_or(|j| !j.active()), "JL maps are not supported");
    ensure!(old.gated_attention == new.gated_attention, "gated_attention differs");
    ensure!(old.mlp_kind == new.mlp_kind && old.mlp_kind == MlpKind::Relu2, "only relu2 MLPs are supported");
    let (hd, hd2) = (old.embed_dim / old.attn_heads, new.embed_dim / new.attn_heads);
    ensure!(hd == hd2, "head width must stay {hd} (got {hd2}): RoPE and the score scale depend on it; grow by heads");
    ensure!(new.embed_dim >= old.embed_dim && new.ff_dim >= old.ff_dim && new.n_layers >= old.n_layers, "target must not shrink");
    if old.effective_token_embed_dim() != old.embed_dim {
        ensure!(new.effective_token_embed_dim() != new.embed_dim,
            "the base projects its table {} -> {}; at width {} the target would have no projection to hold it",
            old.effective_token_embed_dim(), old.embed_dim, new.embed_dim);
    }
    ensure!(plan.new_blocks.iter().all(|&b| b < new.n_layers), "new block index out of range");
    let mut new_blocks = plan.new_blocks.clone();
    new_blocks.sort();
    new_blocks.dedup();
    ensure!(new.n_layers - new_blocks.len() == old.n_layers,
        "target has {} blocks; base {} + {} new", new.n_layers, old.n_layers, new_blocks.len());
    let block: Vec<usize> = (0..new.n_layers).filter(|b| !new_blocks.contains(b)).collect();
    let mapped = |layers: &[usize]| layers.iter().map(|&l| block[l]).collect::<Vec<_>>();
    match (&old.ngram, &new.ngram) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            let mut moved = a.clone();
            moved.layers = mapped(&a.layers);
            ensure!(&moved == b, "ngram must equal the base's with layers {:?} (got {:?})", moved.layers, b);
        }
        _ => bail!("ngram present in only one of base / target"),
    }
    match (&old.engram, &new.engram) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            let mut moved = a.clone();
            moved.layers = mapped(&a.layers);
            ensure!(&moved == b, "engram must equal the base's with layers {:?}", moved.layers);
        }
        _ => bail!("engram present in only one of base / target"),
    }
    ensure!(old.dca.is_none() && new.dca.is_none(), "growing DCA models is not supported");
    match (&old.looped, &new.looped) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            ensure!(a.passes == b.passes && a.inject == b.inject, "loop passes / inject differ");
            let [s, e] = a.core;
            ensure!(b.core[0] == block[s], "loop core must start at block {}", block[s]);
            ensure!(b.core[1] >= block[e] && (block[e] + 1..=b.core[1]).all(|i| new_blocks.contains(&i)),
                "loop core must end at block {} or at new blocks right after it", block[e]);
            // Blocks inserted inside the core are identity on every pass.
        }
        _ => bail!("loop present in only one of base / target"),
    }
    Ok(block)
}

fn maps(old: &YumonDecBrainConfig, new: &YumonDecBrainConfig, block: Vec<usize>) -> Maps {
    let chunks = old.ngram.as_ref().map_or(1, |n| n.heads);
    let (c, c2) = (old.embed_dim / chunks, new.embed_dim / chunks);
    Maps {
        res: (0..old.embed_dim).map(|j| (j / c) * c2 + j % c).collect(),
        block,
        res_scale: (old.embed_dim as f32 / new.embed_dim as f32).sqrt(),
        dh: (c, c2),
    }
}

struct Mat<'a> { data: &'a [f32], rows: usize, cols: usize }

/// Writes `old` into `dst` [rows, cols] at (rmap(i), cmap(j)) times `scale`.
/// Entries in target rows no base row maps to take `new_rows`; the rest of the
/// entries in mapped rows take `new_cols`.
#[allow(clippy::too_many_arguments)]
fn place(dst: &mut [f32], cols: usize, old: Mat, rmap: &dyn Fn(usize) -> usize, cmap: &dyn Fn(usize) -> usize,
    scale: f32, new_rows: Fill, new_cols: Fill, rng: &mut StdRng) {
    let rows = dst.len() / cols;
    let mut row_old = vec![None; rows];
    for i in 0..old.rows { row_old[rmap(i)] = Some(i); }
    let mut col_old = vec![None; cols];
    for j in 0..old.cols { col_old[cmap(j)] = Some(j); }
    let mut fill = |v: &mut f32, f: Fill| match f {
        Fill::Fresh => {}
        Fill::Zero => *v = 0.0,
        Fill::Normal(std) => *v = normal(rng) * std,
    };
    for r in 0..rows {
        for c in 0..cols {
            let v = &mut dst[r * cols + c];
            match (row_old[r], col_old[c]) {
                (Some(i), Some(j)) => *v = old.data[i * old.cols + j] * scale,
                (None, _) => fill(v, new_rows),
                (Some(_), None) => fill(v, new_cols),
            }
        }
    }
}

fn floats(s: &TensorSnapshot) -> Result<Vec<f32>> {
    Ok(s.to_data().map_err(|e| anyhow::anyhow!("{e:?}"))?.convert::<f32>().to_vec::<f32>().map_err(|e| anyhow::anyhow!("{e:?}"))?)
}

/// `old` grown to `target`; see the module docs. Fresh entries come from
/// `target.init`, so seed the backend first for a reproducible result.
pub fn grow<B: Backend>(old: &YumonDecBrain<B>, target: &YumonDecBrainConfig, plan: &GrowPlan, device: &B::Device)
    -> Result<YumonDecBrain<B>> {
    let oc = &old.config.0;
    let block = check(oc, target, plan)?;
    let m = maps(oc, target, block);
    let mut rng = StdRng::seed_from_u64(plan.seed);
    let mut model: YumonDecBrain<B> = target.init(device);

    let base: HashMap<String, TensorSnapshot> = old.collect(None, None, false).into_iter().map(|s| (s.full_path(), s)).collect();
    let id = |i: usize| i;
    let res = |i: usize| m.res[i];
    let (dh, dh2) = m.dh;
    let mut out = Vec::new();
    let mut used = std::collections::HashSet::new();
    for snap in model.collect(None, None, false) {
        let path = snap.full_path();
        let parts: Vec<&str> = path.split('.').collect();
        let shape = snap.shape.clone();
        let mut dst = floats(&snap)?;
        let cols = *shape.last().unwrap();
        // The base tensor this one grows from, by path with the block index mapped back.
        let source = |p: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let s = base.get(p).with_context(|| format!("base has no {p} (for {path})"))?;
            Ok((floats(s)?, s.shape.clone()))
        };
        let per_block = matches!(parts[0], "blocks" | "attn_gates" | "relu2_mlps");
        let old_path = if per_block {
            let b: usize = parts[1].parse()?;
            m.block.iter().position(|&t| t == b).map(|o| format!("{}.{o}.{}", parts[0], parts[2..].join(".")))
        } else {
            Some(path.clone())
        };
        let Some(old_path) = old_path else {
            // A new block: identity through zero writers, everything else fresh.
            let leaf = parts[2..].join(".");
            if leaf == "o.weight" || (parts[0] == "relu2_mlps" && leaf == "w2.weight") {
                dst.iter_mut().for_each(|v| *v = 0.0);
            }
            out.push(TensorSnapshot::from_data(TensorData::new(dst, shape), snap.path_stack.clone().unwrap(),
                snap.container_stack.clone().unwrap(), snap.tensor_id.unwrap()));
            continue;
        };
        let key = if per_block { parts[2..].join(".") } else if matches!(parts[0], "ngram" | "engram") { parts[2..].join(".") } else { path.clone() };
        let grown = match (parts[0], key.as_str()) {
            // Unused placeholders: blocks' width-1 MLPs (relu2 runs instead), the tied head's 1 x 1.
            ("blocks", k) if k.starts_with("mlp.") => None,
            ("token_head", _) => None,
            ("blocks", "attn_norm.weight" | "ffn_norm.weight") | ("norm", _) => {
                let (o, _) = source(&old_path)?;
                for (i, v) in o.iter().enumerate() { dst[res(i)] = v * m.res_scale; }
                Some(())
            }
            ("blocks", "q.weight" | "k.weight" | "v.weight") | ("attn_gates", "weight") => {
                let (o, s) = source(&old_path)?;
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &res, &id, 1.0, Fill::Fresh, Fill::Fresh, &mut rng);
                Some(())
            }
            ("blocks", "o.weight") => {
                let (o, s) = source(&old_path)?;
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &id, &res, 1.0, Fill::Zero, Fill::Zero, &mut rng);
                Some(())
            }
            ("relu2_mlps", "w1.weight") => {
                let (o, s) = source(&old_path)?;
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &res, &id, 1.0, Fill::Fresh, Fill::Fresh, &mut rng);
                Some(())
            }
            ("relu2_mlps", "w2.weight") => {
                let (o, s) = source(&old_path)?;
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &id, &res, 1.0, Fill::Zero, Fill::Zero, &mut rng);
                Some(())
            }
            ("embedding", _) => {
                let (o, s) = source(&old_path)?;
                ensure!(s == shape, "embedding shape {s:?} vs {shape:?}");
                dst = o;
                Some(())
            }
            ("embed_in", _) => {
                // A base without the projection used the table directly: identity.
                let (o, s) = match base.get(&old_path) {
                    Some(_) => source(&old_path)?,
                    None => (identity(oc.embed_dim), vec![oc.embed_dim, oc.embed_dim]),
                };
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &id, &res, 1.0, Fill::Zero, Fill::Zero, &mut rng);
                Some(())
            }
            ("head_down", _) => {
                let (o, s) = match base.get(&old_path) {
                    Some(_) => source(&old_path)?,
                    None => (identity(oc.embed_dim), vec![oc.embed_dim, oc.embed_dim]),
                };
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &res, &id, 1.0, Fill::Fresh, Fill::Zero, &mut rng);
                Some(())
            }
            ("ngram", "centroids") => {
                // [heads, clusters, dh] as rows of dh; h is normalized over dh', so scale to keep each argmin.
                let (o, s) = source(&old_path)?;
                let scale = (dh2 as f32 / dh as f32).sqrt();
                place(&mut dst, cols, Mat { data: &o, rows: s[0] * s[1], cols: s[2] }, &id, &id, scale, Fill::Zero, Fill::Zero, &mut rng);
                Some(())
            }
            // Scaled so each row's mean square over dh' equals the base's over dh, so the
            // norm's eps weighs the same; the gain takes the scale back out. Shrinking only
            // the gain is off by eps / mean square, large at these small table values.
            ("ngram", "bigrams.weight") => {
                let (o, s) = source(&old_path)?;
                let scale = (dh2 as f32 / dh as f32).sqrt();
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &id, &id, scale, Fill::Zero, Fill::Zero, &mut rng);
                Some(())
            }
            ("ngram", "norm.weight") => {
                let (o, _) = source(&old_path)?;
                let scale = (dh as f32 / dh2 as f32).sqrt();
                for (i, v) in o.iter().enumerate() { dst[i] = v * scale; }
                Some(())
            }
            ("ngram", "out.weight") => {
                // Input is the bigram embedding laid out in the same head chunks as the residual.
                let (o, s) = source(&old_path)?;
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &res, &res, 1.0,
                    Fill::Normal(plan.bridge_std), Fill::Zero, &mut rng);
                Some(())
            }
            ("engram", "table.weight") => {
                let (o, s) = source(&old_path)?;
                ensure!(s == shape, "engram table shape {s:?} vs {shape:?}");
                dst = o;
                Some(())
            }
            ("engram", "key_proj.weight" | "value_proj.weight") => {
                let (o, s) = source(&old_path)?;
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &id, &res, 1.0, Fill::Zero, Fill::Zero, &mut rng);
                Some(())
            }
            ("engram", "conv") => {
                let (o, s) = source(&old_path)?;
                place(&mut dst, cols, Mat { data: &o, rows: s[0], cols: s[1] }, &id, &res, 1.0, Fill::Zero, Fill::Fresh, &mut rng);
                Some(())
            }
            // gate = <key_norm(k), query_norm(x)> / sqrt(W): the key's rms shrinks by
            // sqrt(W / W') and sqrt(W') grows by its inverse, so its gain stays.
            ("engram", "key_norm.weight") => {
                let (o, _) = source(&old_path)?;
                for (i, v) in o.iter().enumerate() { dst[res(i)] = *v; }
                Some(())
            }
            ("engram", "query_norm.weight" | "conv_norm.weight") => {
                let (o, _) = source(&old_path)?;
                for (i, v) in o.iter().enumerate() { dst[res(i)] = v * m.res_scale; }
                Some(())
            }
            _ => bail!("grow has no rule for {path} (shape {shape:?})"),
        };
        if grown.is_some() { used.insert(old_path); }
        out.push(TensorSnapshot::from_data(TensorData::new(dst, shape), snap.path_stack.clone().unwrap(),
            snap.container_stack.clone().unwrap(), snap.tensor_id.unwrap()));
    }
    let skipped: Vec<_> = base.keys()
        .filter(|p| !used.contains(*p) && !p.starts_with("token_head.") && !(p.starts_with("blocks.") && p.contains(".mlp.")))
        .collect();
    ensure!(skipped.is_empty(), "base tensors not carried over: {skipped:?}");
    let result = model.apply(out, None, None, false);
    ensure!(result.errors.is_empty() && result.unused.is_empty() && result.missing.is_empty(), "applying grown weights: {result}");
    Ok(model)
}

/// One N(0, 1) draw (Box-Muller).
fn normal(rng: &mut StdRng) -> f32 {
    let (u, v): (f32, f32) = (rng.r#gen::<f32>().max(1e-12), rng.r#gen());
    (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
}

fn identity(n: usize) -> Vec<f32> {
    (0..n * n).map(|i| if i / n == i % n { 1.0 } else { 0.0 }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::{
        decoder_model::AttnGate, engram::EngramConfig, flash_attn::backend::FlashAttention, looped::LoopConfig,
        ngrammer::NgramConfig, samples::TrainingStage,
    };
    use burn::backend::autodiff::{Autodiff, checkpoint::strategy::BalancedCheckpointing};
    use burn_cubecl::CubeBackend;
    use cubecl::wgpu::WgpuRuntime;

    type Inner = CubeBackend<WgpuRuntime, f32, i32, u32>;
    type AD = Autodiff<Inner, BalancedCheckpointing>;

    fn base(width: usize, heads: usize, ff: usize, layers: usize) -> YumonDecBrainConfig {
        let mut engram = EngramConfig::parse("3x2x4@1").unwrap().unwrap();
        engram.table_rows = 37;
        engram.kernel = 3;
        engram.som = serde_json::from_str(r#"[{"order": 2, "coarsen": 2}]"#).unwrap();
        let ngram: NgramConfig = serde_json::from_str(r#"{"layers": [0], "num_clusters": 16, "heads": 4, "torus": [4, 4]}"#).unwrap();
        YumonDecBrainConfig::new(64, TrainingStage::Language)
            .with_embed_dim(width).with_attn_heads(heads).with_ff_dim(ff).with_n_layers(layers)
            .with_max_seq_len(24).with_dropout_rate(0.0)
            .with_tie_embeddings(true).with_token_embed_dim(Some(24))
            .with_ngram(Some(ngram)).with_engram(Some(engram))
            .with_gated_attention(AttnGate::Elementwise).with_mlp_kind(MlpKind::Relu2)
            .with_looped(LoopConfig::parse("2x2-3").unwrap())
    }

    fn ids() -> Vec<i32> { (0..20).map(|i| 4 + (i * 7) % 60).collect() }

    fn logits<B: FlashAttention>(model: &YumonDecBrain<B>, ids: &[i32]) -> Vec<f32> {
        let t = Tensor::<B, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &Default::default());
        model.forward(t).into_data().convert::<f32>().to_vec().unwrap()
    }

    /// A trained-looking base: the zero-init pieces (N-Grammer out, Engram value) made
    /// non-zero and every norm gain perturbed, so the test sees all of them.
    fn trained<B: Backend>(config: &YumonDecBrainConfig) -> YumonDecBrain<B> {
        let mut model: YumonDecBrain<B> = config.init(&Default::default());
        let snaps: Vec<TensorSnapshot> = model.collect(None, None, false).into_iter().map(|s| {
            let mut v = floats(&s).unwrap();
            let mut rng = StdRng::seed_from_u64(v.len() as u64);
            let p = s.full_path();
            if p.contains("norm") || p.ends_with("out.weight") || p.ends_with("value_proj.weight") {
                v.iter_mut().for_each(|x| *x += 0.3 * normal(&mut rng));
            }
            // Trained tables are far from N(0, 0.02); at init scale RMSNorm's 1e-6 eps
            // is a visible share of the mean square, and growth halves that.
            if p == "embedding.weight" {
                v.iter_mut().for_each(|x| *x *= 25.0);
            }
            TensorSnapshot::from_data(TensorData::new(v, s.shape.clone()), s.path_stack.clone().unwrap(),
                s.container_stack.clone().unwrap(), s.tensor_id.unwrap())
        }).collect();
        let r = model.apply(snaps, None, None, false);
        assert!(r.errors.is_empty(), "{r}");
        model
    }

    fn assert_same(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len());
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "{what}: max |diff| {worst}");
    }

    /// Wider (more heads, same head width), wider MLPs and new blocks inside the loop
    /// core and at the end all give the base's logits, full forward and KV-cached.
    #[test]
    fn grown_models_match_the_base() {
        let device = Default::default();
        <Inner as Backend>::seed(&device, 7);
        let old = trained::<Inner>(&base(16, 4, 32, 5));
        let want = logits(&old, &ids());
        let mut deep = base(32, 8, 64, 7);
        deep.looped = LoopConfig::parse("2x2-4").unwrap();
        let cases = vec![
            (base(32, 8, 32, 5), GrowPlan::default(), "width"),
            (base(16, 4, 96, 5), GrowPlan::default(), "ff"),
            (base(48, 12, 64, 5), GrowPlan::default(), "width + ff"),
            // Base blocks 0-3 -> 0-3, new 4 (inside the core), base 4 -> 5, new 6.
            (deep, GrowPlan { new_blocks: vec![4, 6], ..Default::default() }, "depth"),
        ];
        for (target, plan, what) in cases {
            let grown = grow(&old, &target, &plan, &device).unwrap();
            assert_eq!(grown.num_params(), target.param_count(), "{what}");
            assert_same(&logits(&grown, &ids()), &want, what);
            let mut cache = grown.new_kv_cache(&device);
            let mut cached = Vec::new();
            for chunk in ids().chunks(6) {
                let t = Tensor::<Inner, 2, Int>::from_ints(TensorData::new(chunk.to_vec(), [1, chunk.len()]), &device);
                cached.extend(grown.forward_cached(t, &mut cache).into_data().convert::<f32>().to_vec::<f32>().unwrap());
            }
            assert_same(&cached, &want, &format!("{what} cached"));
        }
        let bad = |t: YumonDecBrainConfig| grow(&old, &t, &GrowPlan::default(), &device).is_err();
        assert!(bad(base(32, 4, 32, 5)), "head width change");
        assert!(bad(base(24, 6, 32, 5)), "table width 24 = model width leaves no projection");
        assert!(bad(base(16, 4, 32, 6)), "extra block not listed as new");
    }

    /// The new weights that start at zero get a gradient on the first step: the new
    /// heads' and new residual dims' parts of `o`, new MLP units in w2, and the new
    /// bigram dims (through the N-Grammer `out` bridge rows).
    #[test]
    fn new_weights_get_gradients() {
        let device = Default::default();
        <AD as Backend>::seed(&device, 3);
        let old = trained::<AD>(&base(16, 4, 32, 5));
        let grown = grow(&old, &base(32, 8, 64, 5), &GrowPlan::default(), &device).unwrap();
        let t = Tensor::<AD, 2, Int>::from_ints(TensorData::new(ids(), [1, 20]), &device);
        let (logits, aux) = grown.forward_aux(t);
        let next: Vec<i32> = ids()[1..].iter().copied().chain([5]).collect();
        let targets = Tensor::<AD, 1, Int>::from_ints(TensorData::new(next, [20]), &device);
        let loss = burn::nn::loss::CrossEntropyLossConfig::new().init(&device)
            .forward(logits.reshape([20, 64]), targets) + aux.sum();
        let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &grown);
        let snaps = grown.collect(None, None, false);
        let grad = |path: &str| -> (Vec<f32>, usize) {
            let s = snaps.iter().find(|s| s.full_path() == path).unwrap();
            let g: Tensor<Inner, 2> = grads.get(s.tensor_id.unwrap()).unwrap_or_else(|| panic!("no grad for {path}"));
            let cols = g.dims()[1];
            (g.into_data().convert::<f32>().to_vec().unwrap(), cols)
        };
        let region = |(g, cols): &(Vec<f32>, usize), rows: std::ops::Range<usize>, keep: &dyn Fn(usize) -> bool| -> f32 {
            rows.flat_map(|r| (0..*cols).filter(|&c| keep(c)).map(move |c| r * cols + c)).map(|i| g[i].abs()).fold(0.0, f32::max)
        };
        // 4 N-Grammer chunks of 8: 4 base dims then 4 new ones in each.
        let new_res = |c: usize| c % 8 >= 4;
        let o = grad("blocks.1.o.weight");
        assert!(region(&o, 16..32, &|_| true) > 0.0, "new heads' o rows");
        assert!(region(&o, 0..16, &new_res) > 0.0, "o columns for new residual dims");
        let w2 = grad("relu2_mlps.1.w2.weight");
        assert!(region(&w2, 32..64, &|_| true) > 0.0, "new MLP units' w2 rows");
        let bigrams = grad("ngram.0.bigrams.weight");
        let rows = bigrams.0.len() / bigrams.1;
        assert!(region(&bigrams, 0..rows, &|c| c >= 4) > 0.0, "new bigram dims");
    }
}
