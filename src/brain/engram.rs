//! Engram layers for the dense decoder (after deepseek-ai/Engram `engram_demo_v1.py`).
//!
//! Before each block listed in `layers`, the surface token ids are hashed into
//! n-gram ids: for every order 2..=`max_ngram`, `mix = t0*m0 ^ t1*m1 ^ ...` over
//! the current and previous tokens (odd per-layer multipliers), then
//! `mix % p_j` per head with a distinct prime table size p_j. The looked-up rows
//! (all orders and heads, concatenated) are a memory read: a key projection is
//! compared with the residual stream to give a scalar gate,
//! `sigmoid(signed_sqrt(<norm(key), norm(x)> / sqrt(width)))`, the gated value
//! projection goes through a short depthwise causal conv (kernel `kernel`,
//! dilation `max_ngram`, SiLU) and `value + conv(value)` is added to x.
//!
//! Differences from the demo: one residual stream (no hyper-connections, so one
//! key projection), no tokenizer compression, bias-free projections, and the value
//! projection starts at zero so a fresh layer is a no-op. Products stay inside
//! i32 (the WGPU Int type): multipliers are below i32::MAX / vocab (vocab rounded
//! up to a power of two).
//!
//! Position 0 pairs with PAD history, as the demo pads with its pad id; cached
//! generation carries each layer's last token ids and conv inputs in the KvCache.
//!
//! SOM heads (`som`, docs/SOM.md): besides surface tokens, n-grams of the N-Grammer's
//! torus cluster ids. Each `{order, coarsen}` key cuts the torus into `coarsen x coarsen`
//! blocks and reads one lookup per N-Grammer head; the key is the n-gram of block ids,
//! exact (dense rows) when (cells + 1)^order fits in `table_rows`, else mod a prime.
//! Coarse blocks of an ordered map hold similar ids, so similar n-grams share a row.
//! Their rows follow the hash heads' in the same table.
//! Specs for `--engram`: `none` or `N[xH[xD]][@L1,L2..]`, e.g. `3x8x16@1`.
use super::model::{RMSNorm, RMSNormConfig};
use super::ngrammer::SomGrid;
use super::tokenizer::PAD_TOKEN;
use burn::{
    module::{Ignored, Param},
    nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig},
    prelude::*,
    tensor::activation::{sigmoid, silu},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngramConfig {
    /// Blocks each Engram layer sits before (the demo uses 1 and 15 of 30).
    #[serde(default = "default_layers")]
    pub layers: Vec<usize>,
    /// Largest n-gram order; orders 2..=max_ngram are looked up.
    #[serde(default = "default_max_ngram")]
    pub max_ngram: usize,
    /// Hash heads per order.
    #[serde(default = "default_heads")]
    pub heads: usize,
    /// Width of each head's table row.
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// Rows per head table, rounded up to distinct primes.
    #[serde(default = "default_table_rows")]
    pub table_rows: usize,
    /// Short conv kernel (dilation = max_ngram).
    #[serde(default = "default_kernel")]
    pub kernel: usize,
    /// Seed of the hash multipliers; layer l uses seed + 10007 l.
    #[serde(default)]
    pub seed: u64,
    /// SOM heads over the N-Grammer's torus ids (needs `ngram.torus`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub som: Vec<SomKey>,
}

/// One SOM head per N-Grammer head: n-grams of order `order` over `coarsen x coarsen`
/// blocks of the torus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SomKey {
    pub order: usize,
    #[serde(default = "one")]
    pub coarsen: usize,
}
fn one() -> usize { 1 }
fn default_layers() -> Vec<usize> { vec![1] }
fn default_max_ngram() -> usize { 3 }
fn default_heads() -> usize { 8 }
fn default_head_dim() -> usize { 16 }
fn default_table_rows() -> usize { 40960 }
fn default_kernel() -> usize { 4 }

impl EngramConfig {
    /// `N`, `NxH`, `NxHxD` or any of them with `@L1,L2`; `none` yields None.
    pub fn parse(spec: &str) -> anyhow::Result<Option<Self>> {
        if spec.trim() == "none" { return Ok(None); }
        let (shape, layers) = spec.split_once('@').unwrap_or((spec, "1"));
        let num = |s: &str, what: &str| s.trim().parse::<usize>().map_err(|_| anyhow::anyhow!("bad engram {what} {s:?}"));
        let parts: Vec<&str> = shape.split('x').collect();
        anyhow::ensure!(parts.len() <= 3, "bad engram shape {shape:?}");
        let mut c = Self::default();
        c.max_ngram = num(parts[0], "order")?;
        if let Some(h) = parts.get(1) { c.heads = num(h, "heads")?; }
        if let Some(d) = parts.get(2) { c.head_dim = num(d, "head_dim")?; }
        c.layers = layers.split(',').map(|l| num(l, "layer")).collect::<anyhow::Result<_>>()?;
        Ok(Some(c))
    }

    pub fn validate(&self, n_layers: usize) -> anyhow::Result<()> {
        use anyhow::ensure;
        ensure!(!self.layers.is_empty(), "engram.layers is empty");
        ensure!((2..=5).contains(&self.max_ngram), "engram.max_ngram must be 2..=5");
        ensure!(self.heads > 0 && self.head_dim > 0, "engram.heads and head_dim must be positive");
        ensure!((2..=1 << 24).contains(&self.table_rows), "engram.table_rows must be 2..=16M");
        ensure!((2..=8).contains(&self.kernel), "engram.kernel must be 2..=8");
        for k in &self.som {
            ensure!((2..=5).contains(&k.order) && k.coarsen >= 1, "engram.som order must be 2..=5 and coarsen >= 1");
        }
        for (i, &l) in self.layers.iter().enumerate() {
            ensure!(l < n_layers, "engram layer {l} must be below n_layers {n_layers}");
            ensure!(!self.layers[..i].contains(&l), "engram layer {l} is listed twice");
        }
        Ok(())
    }

    /// SOM keys against the N-Grammer torus (None = no torus).
    pub fn validate_som(&self, grid: Option<SomGrid>) -> anyhow::Result<()> {
        if self.som.is_empty() { return Ok(()); }
        let Some(g) = grid else { anyhow::bail!("engram.som needs an N-Grammer with a torus (ngram.torus)") };
        for k in &self.som {
            anyhow::ensure!(g.rows % k.coarsen == 0 && g.cols % k.coarsen == 0,
                "engram.som coarsen {} does not divide the {} x {} torus", k.coarsen, g.rows, g.cols);
            let cells = g.coarse_map(k.coarsen).1 as u64;
            anyhow::ensure!((cells + 1).checked_pow(k.order as u32).is_some_and(|s| s <= i32::MAX as u64),
                "engram.som order {} over {} cells overflows i32 keys", k.order, cells);
        }
        Ok(())
    }

    /// Run-name suffix, e.g. `_engram3x8x16_r40960_at1`, `..._som3c2-4c2_at1`.
    pub fn tag(&self) -> String {
        let layers: Vec<String> = self.layers.iter().map(|l| l.to_string()).collect();
        let mut tag = format!("_engram{}x{}x{}_r{}", self.max_ngram, self.heads, self.head_dim, self.table_rows);
        if self.kernel != default_kernel() { tag += &format!("_k{}", self.kernel); }
        if self.seed != 0 { tag += &format!("_s{}", self.seed); }
        if !self.som.is_empty() {
            let keys: Vec<String> = self.som.iter().map(|k| format!("{}c{}", k.order, k.coarsen)).collect();
            tag += &format!("_som{}", keys.join("-"));
        }
        tag + "_at" + &layers.join("-")
    }

    /// Hash heads per layer (all orders).
    pub fn total_heads(&self) -> usize { (self.max_ngram - 1) * self.heads }
    /// SOM lookups per layer: every key once per N-Grammer head.
    pub fn som_lookups(&self, grid: Option<&SomGrid>) -> usize { grid.map_or(0, |g| self.som.len() * g.heads) }
    /// Width of the concatenated lookup (hash heads, then SOM heads).
    pub fn memory_dim(&self, grid: Option<&SomGrid>) -> usize { (self.total_heads() + self.som_lookups(grid)) * self.head_dim }
    /// Rows of each SOM key's table (per N-Grammer head): exact when the n-gram space
    /// fits in `table_rows`, else the first prime above it.
    pub fn som_sizes(&self, grid: &SomGrid) -> Vec<usize> {
        self.som.iter().map(|k| {
            let space = (grid.coarse_map(k.coarsen).1 + 1).pow(k.order as u32);
            if space <= self.table_rows { space } else { next_prime(self.table_rows - 1) }
        }).collect()
    }
    /// SOM rows per layer (all keys and N-Grammer heads).
    pub fn som_rows(&self, grid: Option<&SomGrid>) -> usize {
        grid.map_or(0, |g| self.som_sizes(g).iter().sum::<usize>() * g.heads)
    }

    /// Table size of every head of every layer: primes above `table_rows`, distinct
    /// across the whole config (as the demo's `seen_primes`).
    pub fn primes(&self) -> Vec<Vec<usize>> {
        let mut p = self.table_rows - 1;
        self.layers.iter().map(|_| (0..self.total_heads()).map(|_| { p = next_prime(p); p }).collect()).collect()
    }

    /// Weights of one layer with hash-head table sizes `primes` at the given residual width.
    pub fn layer_param_count(&self, primes: &[usize], width: usize, grid: Option<&SomGrid>) -> usize {
        (primes.iter().sum::<usize>() + self.som_rows(grid)) * self.head_dim
            + 2 * self.memory_dim(grid) * width + 3 * width + self.kernel * width
    }
}
impl Default for EngramConfig {
    fn default() -> Self {
        Self { layers: default_layers(), max_ngram: default_max_ngram(), heads: default_heads(), head_dim: default_head_dim(),
            table_rows: default_table_rows(), kernel: default_kernel(), seed: 0, som: Vec::new() }
    }
}

fn next_prime(after: usize) -> usize {
    let is_prime = |n: usize| n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| n % d != 0);
    (after + 1..).find(|&n| is_prime(n)).unwrap()
}

/// Hash constants of one layer (rebuilt from the config at init, not stored).
#[derive(Debug, Clone)]
struct EngramHash {
    max_ngram: usize,
    heads: usize,
    /// One odd multiplier per shift (0 = current token).
    multipliers: Vec<i32>,
    /// Table size per head, order-major (order 2 heads first).
    primes: Vec<i32>,
    /// First row of each head in the shared table.
    offsets: Vec<i32>,
    /// SOM lookups, key-major then N-Grammer head.
    som: Vec<SomHead>,
    /// Cluster ids kept from earlier chunks (largest SOM order - 1).
    som_history: usize,
    /// Cluster id standing for "before the sequence" (= clusters per head).
    som_bos: i32,
}

#[derive(Debug, Clone)]
struct SomHead {
    order: usize,
    /// Which N-Grammer head's ids it reads.
    ng_head: usize,
    /// Block id of each cluster id (and of `som_bos`, the last entry).
    map: Vec<i32>,
    /// Blocks + 1 (the n-gram key's radix).
    base: i32,
    /// Table rows; the key is taken mod `size` unless `dense`.
    size: i32,
    dense: bool,
    offset: i32,
}

#[derive(Module, Debug)]
pub struct EngramLayer<B: Backend> {
    /// All heads' rows, head j at `offsets[j]`.
    table: Embedding<B>,
    key_proj: Linear<B>,
    value_proj: Linear<B>,
    key_norm: RMSNorm<B>,
    query_norm: RMSNorm<B>,
    conv_norm: RMSNorm<B>,
    /// Depthwise conv weights [kernel, width]; tap j reads position t - (kernel-1-j) * dilation.
    conv: Param<Tensor<B, 2>>,
    hash: Ignored<EngramHash>,
    kernel: usize,
}

/// Carry for cached decoding: the last `max_ngram - 1` token ids [batch, n-1],
/// the last `(kernel - 1) * max_ngram` normed conv inputs [batch, len, width] and,
/// with SOM heads, the last cluster ids [batch, history, N-Grammer heads].
#[derive(Debug, Clone)]
pub struct EngramState<B: Backend> {
    ids: Tensor<B, 2, Int>,
    conv: Tensor<B, 3>,
    codes: Option<Tensor<B, 3, Int>>,
}

impl<B: Backend> EngramLayer<B> {
    /// `index` = position of `layer` in `config.layers`; `grid` = the N-Grammer torus
    /// (needed when `config.som` is set).
    pub fn new(config: &EngramConfig, width: usize, vocab: usize, index: usize, grid: Option<SomGrid>, device: &B::Device) -> Self {
        let layer = config.layers[index];
        let primes = &config.primes()[index];
        let bound = i32::MAX as u64 / vocab.next_power_of_two() as u64;
        let mut rng = StdRng::seed_from_u64(config.seed.wrapping_add(10007 * layer as u64));
        let multipliers = (0..config.max_ngram).map(|_| (rng.gen_range(0..(bound / 2).max(1)) * 2 + 1) as i32).collect();
        let offsets = primes.iter().scan(0usize, |acc, &p| { let o = *acc; *acc += p; Some(o as i32) }).collect();
        let mut rows: usize = primes.iter().sum();
        let grid = if config.som.is_empty() { None } else {
            config.validate_som(grid).expect("invalid engram.som");
            grid
        };
        let mut som = Vec::new();
        if let Some(g) = &grid {
            for (key, size) in config.som.iter().zip(config.som_sizes(g)) {
                let (map, cells) = g.coarse_map(key.coarsen);
                for ng_head in 0..g.heads {
                    som.push(SomHead { order: key.order, ng_head, map: map.clone(), base: cells as i32 + 1, size: size as i32,
                        dense: size == (cells + 1).pow(key.order as u32), offset: rows as i32 });
                    rows += size;
                }
            }
        }
        let som_history = config.som.iter().map(|k| k.order - 1).max().unwrap_or(0);
        let som_bos = grid.map_or(0, |g| g.clusters() as i32);
        let memory = config.memory_dim(grid.as_ref());
        let bound = 1.0 / (config.kernel as f64).sqrt();
        Self {
            table: EmbeddingConfig::new(rows, config.head_dim)
                .with_initializer(Initializer::Normal { mean: 0.0, std: 1.0 }).init(device),
            key_proj: LinearConfig::new(memory, width).with_bias(false).init(device),
            value_proj: LinearConfig::new(memory, width).with_bias(false).with_initializer(Initializer::Zeros).init(device),
            key_norm: RMSNormConfig::new(width).init(device),
            query_norm: RMSNormConfig::new(width).init(device),
            conv_norm: RMSNormConfig::new(width).init(device),
            conv: Initializer::Uniform { min: -bound, max: bound }.init([config.kernel, width], device),
            hash: Ignored(EngramHash {
                max_ngram: config.max_ngram, heads: config.heads, multipliers,
                primes: primes.iter().map(|&p| p as i32).collect(), offsets, som, som_history, som_bos,
            }),
            kernel: config.kernel,
        }
    }

    #[cfg(test)]
    pub(crate) fn randomize_value(&mut self, seed: u64) {
        let [a, b] = self.value_proj.weight.dims();
        let data = super::jl::gaussian_matrix(a, b, seed);
        self.value_proj.weight = Param::from_tensor(Tensor::from_data(TensorData::new(data, [a, b]), &self.value_proj.weight.device()));
    }
    #[cfg(test)]
    pub(crate) fn table_weight(&self) -> Tensor<B, 2> { self.table.weight.val() }
    #[cfg(test)]
    pub(crate) fn conv_weight(&self) -> Tensor<B, 2> { self.conv.val() }
    #[cfg(test)]
    pub(crate) fn key_weight(&self) -> Tensor<B, 2> { self.key_proj.weight.val() }

    #[cfg(test)]
    pub(crate) fn multipliers(&self) -> Vec<i32> { self.hash.multipliers.clone() }

    /// Hash multipliers (one per shift, 0 = current token) and the table size of each head,
    /// order-major. The multipliers come from StdRng and are not in the record, so exporters
    /// (export_dec_safetensors) read them here.
    pub fn hash_constants(&self) -> (&[i32], &[i32]) { (&self.hash.multipliers, &self.hash.primes) }

    fn dilation(&self) -> usize { self.hash.max_ngram }
    fn history(&self) -> usize { (self.kernel - 1) * self.dilation() }

    /// Row ids [batch, seq, heads] of the shared table for `tokens` [batch, seq],
    /// with `prev` [batch, n-1] the tokens before them.
    pub fn hash_ids(&self, tokens: Tensor<B, 2, Int>, prev: Tensor<B, 2, Int>) -> Tensor<B, 3, Int> {
        let h = &self.hash.0;
        let [_, seq] = tokens.dims();
        let n = h.max_ngram;
        let full = Tensor::cat(vec![prev, tokens], 1);
        // shift k: the token k positions back, times its multiplier.
        let shifted: Vec<Tensor<B, 2, Int>> = (0..n)
            .map(|k| full.clone().narrow(1, n - 1 - k, seq).mul_scalar(h.multipliers[k])).collect();
        let mut heads = Vec::with_capacity(h.primes.len());
        let mut mix = shifted[0].clone();
        for order in 2..=n {
            mix = mix.bitwise_xor(shifted[order - 1].clone());
            for j in 0..h.heads {
                let head = (order - 2) * h.heads + j;
                // mix mod p via integer division: Burn 0.20's Int `remainder` on WGPU is wrong
                // for large values (1,569,846,105 mod 101 gave -26), `div` is exact.
                let p = h.primes[head];
                let rem = mix.clone() - mix.clone().div_scalar(p).mul_scalar(p);
                heads.push(rem.add_scalar(h.offsets[head]));
            }
        }
        Tensor::stack(heads, 2)
    }

    /// Row ids [batch, seq, SOM lookups] for N-Grammer cluster ids `codes`
    /// [batch, seq, N-Grammer heads], with `prev` [batch, history, heads] the ids before them.
    pub fn som_ids(&self, codes: Tensor<B, 3, Int>, prev: Tensor<B, 3, Int>) -> Tensor<B, 3, Int> {
        let h = &self.hash.0;
        let [batch, seq, _] = codes.dims();
        let hist = h.som_history;
        let full = Tensor::cat(vec![prev, codes], 1);
        let device = full.device();
        let mut out = Vec::with_capacity(h.som.len());
        for s in &h.som {
            let raw = full.clone().narrow(2, s.ng_head, 1).reshape([batch * (hist + seq)]);
            let map = Tensor::<B, 1, Int>::from_ints(s.map.as_slice(), &device);
            let cells = map.select(0, raw).reshape([batch, hist + seq]);
            // key = sum_k cell[t - k] * base^k, k < order.
            let mut key = cells.clone().narrow(1, hist, seq);
            let mut radix = 1i32;
            for k in 1..s.order {
                radix *= s.base;
                key = key + cells.clone().narrow(1, hist - k, seq).mul_scalar(radix);
            }
            if !s.dense {
                // mod via integer division (see hash_ids).
                key = key.clone() - key.div_scalar(s.size).mul_scalar(s.size);
            }
            out.push(key.add_scalar(s.offset));
        }
        Tensor::stack(out, 2)
    }

    /// `state`: carry from the previous chunk; None at the start of a sequence.
    /// `codes`: the N-Grammer's cluster ids [batch, seq, heads], required with SOM heads.
    pub fn forward(&self, x: Tensor<B, 3>, tokens: Tensor<B, 2, Int>, codes: Option<Tensor<B, 3, Int>>, state: Option<EngramState<B>>)
        -> (Tensor<B, 3>, EngramState<B>) {
        let [batch, seq, width] = x.dims();
        let device = x.device();
        let n = self.hash.max_ngram;
        let hist = self.history();
        let (prev, prev_conv, prev_codes) = match state {
            Some(s) => (s.ids, s.conv, s.codes),
            None => (Tensor::full([batch, n - 1], PAD_TOKEN as i32, &device), Tensor::zeros([batch, hist, width], &device), None),
        };
        let full_ids = Tensor::cat(vec![prev.clone(), tokens.clone()], 1);
        let mut ids = self.hash_ids(tokens, prev);
        let mut next_codes = None;
        if !self.hash.som.is_empty() {
            let codes = codes.expect("Engram SOM heads need the N-Grammer's cluster ids");
            let ng_heads = codes.dims()[2];
            let sh = self.hash.som_history;
            let prev_codes = prev_codes.unwrap_or_else(|| Tensor::full([batch, sh, ng_heads], self.hash.som_bos, &device));
            next_codes = Some(Tensor::cat(vec![prev_codes.clone(), codes.clone()], 1).narrow(1, seq, sh));
            ids = Tensor::cat(vec![ids, self.som_ids(codes, prev_codes)], 2);
        }
        let heads = ids.dims()[2];
        let memory = self.table.forward(ids.reshape([batch, seq * heads])).reshape([batch, seq, heads * self.table.weight.dims()[1]]);

        let key = self.key_norm.forward(self.key_proj.forward(memory.clone()));
        let query = self.query_norm.forward(x.clone());
        let gate = (key * query).sum_dim(2) / (width as f64).sqrt();
        let gate = sigmoid(gate.clone().sign() * gate.abs().clamp_min(1e-6).sqrt());
        let value = self.value_proj.forward(memory) * gate;

        let normed = Tensor::cat(vec![prev_conv, self.conv_norm.forward(value.clone())], 1);
        let w = self.conv.val();
        let d = self.dilation();
        let mut conv = normed.clone().narrow(1, 0, seq) * w.clone().narrow(0, 0, 1).reshape([1, 1, width]);
        for j in 1..self.kernel {
            conv = conv + normed.clone().narrow(1, j * d, seq) * w.clone().narrow(0, j, 1).reshape([1, 1, width]);
        }
        let state = EngramState { ids: full_ids.narrow(1, seq, n - 1), conv: normed.narrow(1, seq, hist), codes: next_codes };
        (x + value.clone() + silu(conv), state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_specs_and_primes() {
        let c = EngramConfig::parse("3x8x16@1,5").unwrap().unwrap();
        assert_eq!((c.max_ngram, c.heads, c.head_dim, c.layers.clone()), (3, 8, 16, vec![1, 5]));
        assert_eq!(c.tag(), "_engram3x8x16_r40960_at1-5");
        let c = EngramConfig::parse("2").unwrap().unwrap();
        assert_eq!((c.max_ngram, c.heads, c.layers.clone()), (2, 8, vec![1]));
        assert!(EngramConfig::parse("none").unwrap().is_none());
        assert!(EngramConfig::parse("3x").is_err());
        let c = EngramConfig::parse("3x8x16@1,5").unwrap().unwrap();
        let primes: Vec<usize> = c.primes().concat();
        assert_eq!(primes.len(), 2 * 16);
        assert!(primes[0] >= 40960 && primes.windows(2).all(|w| w[0] < w[1]), "distinct, increasing");
        assert!(c.validate(6).is_ok());
        assert!(EngramConfig::parse("3@6").unwrap().unwrap().validate(6).is_err());
        assert!(EngramConfig::parse("6").unwrap().unwrap().validate(6).is_err());
        assert!(EngramConfig::parse("3@1,1").unwrap().unwrap().validate(6).is_err());
    }

    #[test]
    fn som_keys_config() {
        let e: EngramConfig = serde_json::from_str(
            r#"{"layers": [1], "table_rows": 8192, "som": [{"order": 3, "coarsen": 2}, {"order": 4, "coarsen": 2}, {"order": 3}]}"#).unwrap();
        assert!(e.validate(6).is_ok());
        assert_eq!(e.tag(), "_engram3x8x16_r8192_som3c2-4c2-3c1_at1");
        let g = SomGrid { heads: 4, rows: 8, cols: 4 };
        assert!(e.validate_som(Some(g)).is_ok());
        assert!(e.validate_som(None).is_err(), "needs a torus");
        assert!(e.validate_som(Some(SomGrid { heads: 4, rows: 5, cols: 4 })).is_err(), "2 does not divide 5");
        // 8 blocks: 9^3 = 729 and 9^4 = 6561 are dense; 33^3 is hashed into the prime above 8192.
        assert_eq!(e.som_sizes(&g), vec![729, 6561, 8209]);
        assert_eq!(e.som_rows(Some(&g)), (729 + 6561 + 8209) * 4);
        assert_eq!(e.memory_dim(Some(&g)), (2 * 8 + 3 * 4) * 16);
        assert_eq!(e.memory_dim(None), 2 * 8 * 16);
        let plain = EngramConfig::parse("3").unwrap().unwrap();
        assert!(!serde_json::to_string(&plain).unwrap().contains("som"));
        let bad: EngramConfig = serde_json::from_str(r#"{"som": [{"order": 6}]}"#).unwrap();
        assert!(bad.validate(6).is_err());
    }
}
