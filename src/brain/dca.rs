//! DeepCrossAttention for the dense decoder (docs/DCA.md; Heddes et al. 2025,
//! "DeepCrossAttention: Supercharging Transformer Residual Connections", arXiv 2502.06785).
//!
//! The residual stream is kept as a stack G of separate entries instead of one sum:
//! the embeddings (plus anything added before the first block), optionally the state
//! entering the looped core on pass 1 (`prelude`), the sum of older block outputs, and
//! the last `k` block outputs, newest first (k-DCA). Each block application builds its
//! attention query, key and value inputs from G with three GRN-v3 mixes
//!
//!   mix(G) = sum_i G_i * (b_i + relu(w . norm(G_i)))
//!
//! with b [slots, width] per feature and w [width] scoring each entry per token. The
//! FFN residual base is the query mix, and the block adds attn + mlp to the stack as
//! its newest entry. A last mix feeds the final norm. b starts at 1 (0 for the prelude
//! entry, which repeats the others) and w near 0, so a new model starts as the plain
//! residual stream. w is N(0, 1e-3), not the paper's 0: Burn's relu backward is 0 at 0,
//! so a zero w would never move. `score_norm` RMS-normalizes each entry inside the score
//! (the paper scores raw entries; ours differ in scale by orders of magnitude between
//! the tied embedding and the middle sum).
//!
//! Loop steps (looped.rs) each get their own mixes, so the passes of a shared core see
//! depth differently. DCA replaces loop injection (`inject` must be `none`; `prelude`
//! gives later passes the core's input). Mixing is per token, so the KV cache is unchanged.
//! Specs for `--dca`: `none` or `K[+prelude][+raw]`, e.g. `2+prelude`.
use super::looped::{LoopConfig, LoopInject};
use burn::{
    module::Param,
    prelude::*,
    tensor::activation::relu,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Standard deviation of w at init.
const W_INIT_STD: f64 = 1e-3;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DcaConfig {
    /// Most recent block outputs kept as their own entries.
    pub k: usize,
    /// Keep the state entering the looped core (pass 1) as its own entry.
    #[serde(default)]
    pub prelude: bool,
    /// RMS-normalize each entry inside the input-dependent score.
    #[serde(default = "yes")]
    pub score_norm: bool,
}
fn yes() -> bool { true }

impl DcaConfig {
    /// `none`, or `K` with optional `+prelude` / `+raw` (raw = paper's unnormalized score).
    pub fn parse(spec: &str) -> anyhow::Result<Option<Self>> {
        if spec.trim() == "none" { return Ok(None); }
        let mut parts = spec.split('+');
        let k = parts.next().unwrap_or("").trim().parse::<usize>()
            .map_err(|_| anyhow::anyhow!("bad dca spec {spec:?} (want K[+prelude][+raw])"))?;
        let mut config = Self { k, prelude: false, score_norm: true };
        for part in parts {
            match part.trim() {
                "prelude" => config.prelude = true,
                "raw" => config.score_norm = false,
                other => anyhow::bail!("bad dca option {other:?} (prelude | raw)"),
            }
        }
        Ok(Some(config))
    }

    /// `residual_jl`: the model has a residual JL map (changes width mid-stack).
    pub fn validate(&self, residual_jl: bool, looped: Option<&LoopConfig>) -> anyhow::Result<()> {
        use anyhow::ensure;
        ensure!((1..=16).contains(&self.k), "dca k must be 1..=16");
        ensure!(!residual_jl, "dca needs one residual width; drop the residual JL map");
        match looped {
            Some(c) => ensure!(c.inject == LoopInject::None,
                "dca replaces loop injection; set loop.inject to \"none\" (dca.prelude keeps the core's input)"),
            None => ensure!(!self.prelude, "dca.prelude needs a loop"),
        }
        Ok(())
    }

    /// Entries in the stack: input, prelude (if kept), middle sum, the last k.
    pub fn slots(&self) -> usize { 2 + self.prelude as usize + self.k }
    fn middle(&self) -> usize { 1 + self.prelude as usize }

    /// Mixes for `steps` block applications: q, k, v per step, then the final one.
    pub fn grns(&self, steps: usize) -> usize { 3 * steps + 1 }

    pub fn param_count(&self, steps: usize, width: usize) -> usize {
        self.grns(steps) * (self.slots() + 1) * width
    }

    /// Run-name suffix, e.g. `_dca2p`.
    pub fn tag(&self) -> String {
        format!("_dca{}{}{}", self.k, if self.prelude { "p" } else { "" }, if self.score_norm { "" } else { "_raw" })
    }
}

/// One GRN-v3 mix over the stack.
#[derive(Module, Debug)]
pub struct DcaGrn<B: Backend> {
    /// Static per-entry, per-feature weights [slots, width].
    pub(crate) b: Param<Tensor<B, 2>>,
    /// Input-dependent score direction [width].
    pub(crate) w: Param<Tensor<B, 1>>,
}

impl<B: Backend> DcaGrn<B> {
    pub fn new(config: &DcaConfig, width: usize, device: &B::Device) -> Self {
        let slots = config.slots();
        let b: Vec<f32> = (0..slots * width)
            .map(|i| if config.prelude && i / width == 1 { 0.0 } else { 1.0 }).collect();
        Self {
            b: Param::from_tensor(Tensor::from_data(TensorData::new(b, [slots, width]), device)),
            w: burn::nn::Initializer::Normal { mean: 0.0, std: W_INIT_STD }.init([width], device),
        }
    }

    /// `g` [batch, seq, slots, width] and its score input `g_hat` (same shape) -> [batch, seq, width].
    pub fn mix(&self, g: Tensor<B, 4>, g_hat: Tensor<B, 4>) -> Tensor<B, 3> {
        let [batch, seq, slots, width] = g.dims();
        let score = relu((g_hat * self.w.val().reshape([1, 1, 1, width])).sum_dim(3));
        let weights = self.b.val().reshape([1, 1, slots, width]) + score;
        (g * weights).sum_dim(2).reshape([batch, seq, width])
    }

    /// Zeroes w (tests: the mix is then exactly the plain sum, prelude excluded).
    #[cfg(test)]
    pub fn zero_score(&mut self) {
        self.w = Param::from_tensor(self.w.val().zeros_like());
    }
    /// Adds N(0, std) to b and w (tests: mixes far from the plain sum).
    #[cfg(test)]
    pub fn perturb(&mut self, std: f64) {
        use burn::tensor::Distribution;
        let (b, w) = (self.b.val(), self.w.val());
        self.b = Param::from_tensor(b.clone() + b.random_like(Distribution::Normal(0.0, std)));
        self.w = Param::from_tensor(w.clone() + w.random_like(Distribution::Normal(0.0, std)));
    }
}

/// The residual stream as separate entries.
pub struct DcaStack<B: Backend> {
    config: DcaConfig,
    input: Tensor<B, 3>,
    prelude: Option<Tensor<B, 3>>,
    middle: Option<Tensor<B, 3>>,
    /// Newest first, at most k.
    recent: VecDeque<Tensor<B, 3>>,
    /// Sum of input, middle and recent: the plain residual stream.
    total: Tensor<B, 3>,
}

impl<B: Backend> DcaStack<B> {
    pub fn new(x: Tensor<B, 3>, config: &DcaConfig) -> Self {
        Self { config: config.clone(), input: x.clone(), prelude: None, middle: None, recent: VecDeque::new(), total: x }
    }

    /// The plain residual stream (what a layer before a block reads).
    pub fn sum(&self) -> Tensor<B, 3> { self.total.clone() }

    /// `next` replaces the plain stream (a layer before a block ran on `sum()`);
    /// the change joins the newest entry.
    pub fn update(&mut self, next: Tensor<B, 3>) {
        let delta = next.clone() - self.total.clone();
        match self.recent.front_mut() {
            Some(newest) => *newest = newest.clone() + delta,
            None => self.input = self.input.clone() + delta,
        }
        self.total = next;
    }

    /// At the first core block on pass 1: keep the stream as the prelude entry.
    pub fn pin_prelude(&mut self) {
        if self.config.prelude { self.prelude = Some(self.total.clone()); }
    }

    /// A block's output (attn + mlp) becomes the newest entry; the one falling out
    /// of the last k joins the middle sum.
    pub fn push(&mut self, out: Tensor<B, 3>) {
        self.total = self.total.clone() + out.clone();
        self.recent.push_front(out);
        if self.recent.len() > self.config.k {
            let old = self.recent.pop_back().unwrap();
            self.middle = Some(match self.middle.take() { Some(m) => m + old, None => old });
        }
    }

    /// G [batch, seq, slots, width] (absent entries are zeros) and the score input:
    /// each entry RMS-normalized when `score_norm`, else G itself.
    pub fn stacked(&self) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let zeros = || self.input.zeros_like();
        let mut entries = vec![self.input.clone()];
        if self.config.prelude { entries.push(self.prelude.clone().unwrap_or_else(zeros)); }
        debug_assert_eq!(entries.len(), self.config.middle());
        entries.push(self.middle.clone().unwrap_or_else(zeros));
        entries.extend((0..self.config.k).map(|i| self.recent.get(i).cloned().unwrap_or_else(zeros)));
        let g = Tensor::stack::<4>(entries, 2);
        let g_hat = if self.config.score_norm {
            g.clone() / (g.clone().powf_scalar(2.0).mean_dim(3) + 1e-6).sqrt()
        } else {
            g.clone()
        };
        (g, g_hat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_validate_and_tag() {
        let c = DcaConfig::parse("2+prelude").unwrap().unwrap();
        assert_eq!((c.k, c.prelude, c.score_norm), (2, true, true));
        assert_eq!(c.slots(), 5);
        assert_eq!(c.tag(), "_dca2p");
        assert_eq!(DcaConfig::parse("3+raw").unwrap().unwrap().tag(), "_dca3_raw");
        assert!(DcaConfig::parse("none").unwrap().is_none());
        assert!(DcaConfig::parse("2+x").is_err());
        let looped = |inject| LoopConfig { core: [1, 2], passes: 2, inject };
        assert!(c.validate(false, Some(&looped(LoopInject::None))).is_ok());
        assert!(c.validate(false, Some(&looped(LoopInject::AddNorm))).is_err());
        assert!(c.validate(false, None).is_err(), "prelude without a loop");
        assert!(c.validate(true, Some(&looped(LoopInject::None))).is_err());
        let json: DcaConfig = serde_json::from_str(r#"{"k": 2}"#).unwrap();
        assert_eq!(json, DcaConfig { k: 2, prelude: false, score_norm: true });
        assert_eq!(json.param_count(4, 16), 13 * 5 * 16);
    }
}
