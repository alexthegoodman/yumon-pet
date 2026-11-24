//! Looped depth sharing for the dense decoder (docs/LOOPED.md).
//!
//! Blocks `core[0]..=core[1]` run `passes` times; blocks before the core (the
//! prelude) and after it (the coda) run once. No new weights: pass p reuses the
//! same blocks. Before every pass after the first, the prelude's output e (the
//! residual stream entering the core on pass 0) is injected into the state x:
//!
//! - `none`: x goes straight back in.
//! - `add`: x + e.
//! - `add_norm` (default): x + e rescaled per token to the RMS of x, a
//!   parameter-free stand-in for Dory's add-then-L2-normalize.
//!
//! N-Grammer, Engram and a residual JL map sit before a block, so they may sit
//! before the first core block (they then run once, before the loop) but not
//! inside the core. Each (block, pass) gets its own KV cache slot.
//! Specs for `--loop`: `none` or `PxA-B[:inject]`, e.g. `2x2-5` or `3x2-5:add`.
use burn::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopInject {
    None,
    Add,
    #[default]
    AddNorm,
}
impl LoopInject {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s.trim() {
            "none" => Self::None,
            "add" => Self::Add,
            "add_norm" => Self::AddNorm,
            other => anyhow::bail!("bad loop inject {other:?} (none | add | add_norm)"),
        })
    }
    fn name(self) -> &'static str {
        match self { Self::None => "none", Self::Add => "add", Self::AddNorm => "add_norm" }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopConfig {
    /// First and last block of the looped core (inclusive).
    pub core: [usize; 2],
    /// Times the core runs (1 = the plain model).
    #[serde(default = "default_passes")]
    pub passes: usize,
    /// How the prelude output re-enters the core on later passes.
    #[serde(default)]
    pub inject: LoopInject,
}
fn default_passes() -> usize { 2 }

/// One block application: which block, which pass, which KV cache slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopStep {
    pub layer: usize,
    pub pass: usize,
    pub slot: usize,
}

impl LoopConfig {
    /// `PxA-B` or `PxA-B:inject`; `none` yields None.
    pub fn parse(spec: &str) -> anyhow::Result<Option<Self>> {
        if spec.trim() == "none" { return Ok(None); }
        let (shape, inject) = match spec.split_once(':') {
            Some((s, i)) => (s, LoopInject::parse(i)?),
            None => (spec, LoopInject::default()),
        };
        let num = |s: &str, what: &str| s.trim().parse::<usize>().map_err(|_| anyhow::anyhow!("bad loop {what} {s:?}"));
        let (passes, range) = shape.split_once('x').ok_or_else(|| anyhow::anyhow!("bad loop spec {spec:?} (want PxA-B)"))?;
        let (a, b) = range.split_once('-').ok_or_else(|| anyhow::anyhow!("bad loop core {range:?} (want A-B)"))?;
        Ok(Some(Self { core: [num(a, "core start")?, num(b, "core end")?], passes: num(passes, "passes")?, inject }))
    }

    /// `before` holds the blocks something else sits before (N-Grammer, Engram,
    /// residual JL); none may be inside the core.
    pub fn validate(&self, n_layers: usize, before: &[(&str, usize)]) -> anyhow::Result<()> {
        use anyhow::ensure;
        let [a, b] = self.core;
        ensure!(a <= b && b < n_layers, "loop core {a}-{b} must satisfy start <= end < n_layers {n_layers}");
        ensure!((1..=8).contains(&self.passes), "loop passes must be 1..=8");
        for &(what, l) in before {
            ensure!(!(a < l && l <= b), "{what} before block {l} is inside the loop core {a}-{b}; move it to {a} or outside");
        }
        Ok(())
    }

    pub fn core_len(&self) -> usize { self.core[1] - self.core[0] + 1 }

    /// Block applications per forward pass.
    pub fn applications(&self, n_layers: usize) -> usize { n_layers + (self.passes - 1) * self.core_len() }

    /// Run-name suffix, e.g. `_loop2x2-5` (inject added when not add_norm).
    pub fn tag(&self) -> String {
        let mut tag = format!("_loop{}x{}-{}", self.passes, self.core[0], self.core[1]);
        if self.inject != LoopInject::default() { tag += &format!("_{}", self.inject.name()); }
        tag
    }
}

/// Block applications in order. Without a loop: every block once, slot = layer.
/// Pass p > 0 of core block l uses slot n_layers + (p - 1) * core_len + (l - start).
pub fn steps(looped: Option<&LoopConfig>, n_layers: usize) -> Vec<LoopStep> {
    let once = |layer| LoopStep { layer, pass: 0, slot: layer };
    let Some(c) = looped else { return (0..n_layers).map(once).collect() };
    let [a, b] = c.core;
    let mut out: Vec<LoopStep> = (0..a).map(once).collect();
    for pass in 0..c.passes {
        out.extend((a..=b).map(|layer| LoopStep {
            layer, pass,
            slot: if pass == 0 { layer } else { n_layers + (pass - 1) * c.core_len() + layer - a },
        }));
    }
    out.extend((b + 1..n_layers).map(once));
    out
}

/// KV cache slots a model needs.
pub fn kv_slots(looped: Option<&LoopConfig>, n_layers: usize) -> usize {
    looped.map_or(n_layers, |c| c.applications(n_layers))
}

/// Re-enters the core: x is the state after the previous pass, e the prelude output.
pub fn inject<B: Backend>(mode: LoopInject, x: Tensor<B, 3>, e: Tensor<B, 3>) -> Tensor<B, 3> {
    match mode {
        LoopInject::None => x,
        LoopInject::Add => x + e,
        LoopInject::AddNorm => {
            let rms = |t: Tensor<B, 3>| (t.powf_scalar(2.0).mean_dim(2) + 1e-6).sqrt();
            let target = rms(x.clone());
            let y = x + e;
            let scale = target / rms(y.clone());
            y * scale
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_steps_and_validate() {
        let c = LoopConfig::parse("2x2-5").unwrap().unwrap();
        assert_eq!((c.core, c.passes, c.inject), ([2, 5], 2, LoopInject::AddNorm));
        assert_eq!(LoopConfig::parse("3x1-1:add").unwrap().unwrap().inject, LoopInject::Add);
        assert!(LoopConfig::parse("none").unwrap().is_none());
        assert!(LoopConfig::parse("2x5").is_err());
        let s = steps(Some(&c), 8);
        let layers: Vec<usize> = s.iter().map(|s| s.layer).collect();
        assert_eq!(layers, [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]);
        let mut slots: Vec<usize> = s.iter().map(|s| s.slot).collect();
        assert_eq!(&slots[6..10], &[8, 9, 10, 11]);
        slots.sort();
        assert_eq!(slots, (0..12).collect::<Vec<_>>());
        assert_eq!(kv_slots(Some(&c), 8), 12);
        assert_eq!(steps(None, 3).iter().map(|s| s.slot).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(c.validate(8, &[("ngram", 0), ("engram", 2), ("ngram", 6)]).is_ok());
        assert!(c.validate(8, &[("ngram", 3)]).is_err());
        assert!(c.validate(5, &[]).is_err());
        assert_eq!(c.tag(), "_loop2x2-5");
    }
}
