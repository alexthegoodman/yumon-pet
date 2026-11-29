//! N-Grammer layers for the dense decoder (after lucidrains/n-grammer-pytorch,
//! Roy et al. 2022, "N-Grammer: Augmenting Transformers with latent n-grams").
//!
//! Before each block listed in `layers`, the residual stream x [batch, seq, width]
//! is split into `heads` sub-vectors. Each sub-vector is rms-normalised and snapped
//! to its nearest of `num_clusters` centroids (product quantization), giving a
//! latent token id per head. The bigram (previous id, this id) indexes a learned
//! embedding table per head; the rms-normed bigram embeddings are projected and
//! added to x. The projection starts at zero, so a fresh layer is a no-op.
//!
//! Position 0 uses a BOS state as its previous id (id `num_clusters`), and cached
//! generation carries each layer's last ids in the `KvCache`.
//!
//! The upstream module updates its centroids with an EMA k-means step. Here they are
//! ordinary parameters trained by an auxiliary loss, `loss_weight * mean |c[id] - h|^2`
//! with h detached (the assignment itself has no gradient), which the trainer adds
//! to the LM loss; the bigram table and projection learn from the LM loss.
//!
//! With `torus` the centroids form a self-organizing map (docs/SOM.md): each head's
//! ids sit on a 2D torus and the loss pulls the winner's neighbours too, weighted by
//! a Gaussian of torus distance whose radius shrinks over training. Nearby ids then
//! stand for similar inputs, which Engram's SOM heads use to share rows.
//! Specs for `--ngram`: `none` or `K[xH][@L1,L2..]`, e.g. `64x4@0`.
use super::model::{RMSNorm, RMSNormConfig};
use burn::{
    module::Param,
    nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig},
    prelude::*,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgramConfig {
    /// Blocks each N-Grammer layer sits before (0 = on the token embeddings).
    #[serde(default = "default_layers")]
    pub layers: Vec<usize>,
    /// Centroids per head.
    #[serde(default = "default_clusters")]
    pub num_clusters: usize,
    /// Product-quantization heads; the width at each layer must divide by it.
    #[serde(default = "default_heads")]
    pub heads: usize,
    /// Weight of the centroid (k-means) loss added to the LM loss.
    #[serde(default = "default_loss_weight")]
    pub loss_weight: f64,
    /// Seed of the initial centroids; layer i uses seed + i.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Self-organizing map: each head's centroids sit on a `[rows, cols]` torus
    /// (rows * cols = num_clusters, id = row * cols + col) and the centroid loss
    /// pulls the winner's lattice neighbours too (see `som_kernel`). Training only:
    /// the forward pass and the record are the same as without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torus: Option<[usize; 2]>,
    /// Neighbourhood radius in lattice cells, `[start, end]`, shrunk geometrically
    /// over the first `sigma_until` of training and held at `end` after.
    /// Default `[max(rows, cols) / 2, 0.5]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<[f64; 2]>,
    /// Fraction of training over which sigma shrinks (default 0.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_until: Option<f64>,
}
fn default_layers() -> Vec<usize> { vec![0] }
fn default_clusters() -> usize { 64 }
fn default_heads() -> usize { 4 }
fn default_loss_weight() -> f64 { 0.25 }
fn default_seed() -> u64 { 1 }

/// The torus every head's centroids sit on (`NgramConfig::grid`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SomGrid {
    pub heads: usize,
    pub rows: usize,
    pub cols: usize,
}
impl SomGrid {
    pub fn clusters(&self) -> usize { self.rows * self.cols }
    /// Squared torus distance between cluster ids `a` and `b`.
    pub fn dist2(&self, a: usize, b: usize) -> f64 {
        let wrap = |x: usize, y: usize, n: usize| { let d = x.abs_diff(y); d.min(n - d) as f64 };
        let dr = wrap(a / self.cols, b / self.cols, self.rows);
        let dc = wrap(a % self.cols, b % self.cols, self.cols);
        dr * dr + dc * dc
    }
    /// Coarse cell of each id when the torus is cut into `f x f` blocks, plus the
    /// cell count; the id `clusters()` (no previous token) maps to that count.
    pub fn coarse_map(&self, f: usize) -> (Vec<i32>, usize) {
        let cols = self.cols / f;
        let cells = (self.rows / f) * cols;
        let mut map: Vec<i32> = (0..self.clusters()).map(|id| ((id / self.cols / f) * cols + (id % self.cols) / f) as i32).collect();
        map.push(cells as i32);
        (map, cells)
    }
}

/// Row-normalised neighbourhood weights [k * k] on the torus at radius `sigma`:
/// row i is exp(-d(i, j)^2 / 2 sigma^2) / sum_j. As sigma -> 0 it becomes the identity
/// (plain k-means loss).
pub fn som_kernel(grid: &SomGrid, sigma: f64) -> Vec<f32> {
    let k = grid.clusters();
    let mut out = Vec::with_capacity(k * k);
    for i in 0..k {
        let row: Vec<f64> = (0..k).map(|j| (-grid.dist2(i, j) / (2.0 * sigma * sigma)).exp()).collect();
        let sum: f64 = row.iter().sum();
        out.extend(row.iter().map(|w| (w / sum) as f32));
    }
    out
}

impl NgramConfig {
    /// `K`, `KxH` or either with `@L1,L2`; `none` yields None.
    pub fn parse(spec: &str) -> anyhow::Result<Option<Self>> {
        if spec.trim() == "none" { return Ok(None); }
        let (shape, layers) = spec.split_once('@').unwrap_or((spec, "0"));
        let (k, h) = shape.split_once('x').unwrap_or((shape, "4"));
        let num = |s: &str, what: &str| s.trim().parse::<usize>().map_err(|_| anyhow::anyhow!("bad ngram {what} {s:?}"));
        let layers = layers.split(',').map(|l| num(l, "layer")).collect::<anyhow::Result<_>>()?;
        Ok(Some(Self { layers, num_clusters: num(k, "clusters")?, heads: num(h, "heads")?,
            loss_weight: default_loss_weight(), seed: default_seed(), torus: None, sigma: None, sigma_until: None }))
    }

    /// The SOM torus, when `torus` is set.
    pub fn grid(&self) -> Option<SomGrid> {
        self.torus.map(|[rows, cols]| SomGrid { heads: self.heads, rows, cols })
    }

    /// Neighbourhood radius at training `progress` (0..=1); None without a torus.
    pub fn sigma_at(&self, progress: f64) -> Option<f64> {
        let grid = self.grid()?;
        let [start, end] = self.sigma.unwrap_or([grid.rows.max(grid.cols) as f64 / 2.0, 0.5]);
        let t = (progress / self.sigma_until.unwrap_or(0.5)).clamp(0.0, 1.0);
        Some(start * (end / start).powf(t))
    }

    /// Width of the residual stream before block `layer`.
    pub fn validate(&self, n_layers: usize, width_at: impl Fn(usize) -> usize) -> anyhow::Result<()> {
        use anyhow::ensure;
        ensure!(!self.layers.is_empty(), "ngram.layers is empty");
        ensure!(self.heads > 0, "ngram.heads must be positive");
        ensure!((2..=256).contains(&self.num_clusters), "ngram.num_clusters must be 2..=256");
        ensure!(self.loss_weight >= 0.0, "ngram.loss_weight must not be negative");
        for (i, &l) in self.layers.iter().enumerate() {
            ensure!(l < n_layers, "ngram layer {l} must be below n_layers {n_layers}");
            ensure!(!self.layers[..i].contains(&l), "ngram layer {l} is listed twice");
            ensure!(width_at(l) % self.heads == 0, "width {} before block {l} does not split into {} ngram heads", width_at(l), self.heads);
        }
        if let Some([rows, cols]) = self.torus {
            ensure!(rows >= 2 && cols >= 2 && rows * cols == self.num_clusters,
                "ngram.torus {rows} x {cols} must have both sides >= 2 and cover num_clusters {}", self.num_clusters);
        } else {
            ensure!(self.sigma.is_none() && self.sigma_until.is_none(), "ngram.sigma needs ngram.torus");
        }
        if let Some([start, end]) = self.sigma {
            ensure!(start > 0.0 && end > 0.0, "ngram.sigma must be positive");
        }
        if let Some(u) = self.sigma_until {
            ensure!(u > 0.0 && u <= 1.0, "ngram.sigma_until must be in (0, 1]");
        }
        Ok(())
    }

    /// Run-name suffix, e.g. `_ngram64x4_at0-3`, `_ngram32x4_at0_som8x4`.
    pub fn tag(&self) -> String {
        let layers: Vec<String> = self.layers.iter().map(|l| l.to_string()).collect();
        let mut tag = format!("_ngram{}x{}_at{}", self.num_clusters, self.heads, layers.join("-"));
        if self.seed != default_seed() { tag += &format!("_s{}", self.seed); }
        if let Some([rows, cols]) = self.torus {
            tag += &format!("_som{rows}x{cols}");
            if let Some([start, end]) = self.sigma { tag += &format!("_sig{start}-{end}"); }
            if let Some(u) = self.sigma_until { tag += &format!("_until{u}"); }
        }
        tag
    }

    /// Bigram table rows per head: (previous state incl. BOS) x current id.
    pub fn table_rows(&self) -> usize { self.heads * (self.num_clusters + 1) * self.num_clusters }

    /// Weights at a layer of the given width: centroids, bigram table, projection.
    pub fn param_count(&self, width: usize) -> usize {
        let head_dim = width / self.heads;
        self.heads * self.num_clusters * head_dim + self.table_rows() * head_dim + head_dim + width * width
    }
}

#[derive(Module, Debug)]
pub struct NgramLayer<B: Backend> {
    /// [heads, clusters, head_dim]
    centroids: Param<Tensor<B, 3>>,
    /// Rows `(h * (K + 1) + prev) * K + id`.
    bigrams: Embedding<B>,
    norm: RMSNorm<B>,
    out: Linear<B>,
    clusters: usize,
    heads: usize,
}

/// What a layer hands back: the new residual, its last ids per head ([batch, heads],
/// the carry for cached decoding) and the centroid loss (weighted, [1]).
pub struct NgramOut<B: Backend> {
    pub x: Tensor<B, 3>,
    pub last: Tensor<B, 2, Int>,
    pub loss: Tensor<B, 1>,
    /// Cluster id of every position per head [batch, seq, heads] (Engram's SOM keys).
    pub ids: Tensor<B, 3, Int>,
}

/// SOM settings for one forward: the torus and the current neighbourhood radius.
#[derive(Debug, Clone, Copy)]
pub struct Som {
    pub grid: SomGrid,
    pub sigma: f64,
}

impl<B: Backend> NgramLayer<B> {
    pub fn new(config: &NgramConfig, width: usize, layer: usize, device: &B::Device) -> Self {
        let (k, h) = (config.num_clusters, config.heads);
        let dh = width / h;
        let data = super::jl::gaussian_matrix(h * k, dh, config.seed.wrapping_add(layer as u64));
        // gaussian_matrix is N(0, 1/dh); rescale to unit variance like the normed inputs.
        let scale = (dh as f32).sqrt();
        let centroids = Tensor::from_data(TensorData::new(data.into_iter().map(|v| v * scale).collect(), [h, k, dh]), device);
        Self {
            centroids: Param::from_tensor(centroids),
            bigrams: EmbeddingConfig::new(config.table_rows(), dh)
                .with_initializer(Initializer::Normal { mean: 0.0, std: 0.02 }).init(device),
            norm: RMSNormConfig::new(dh).init(device),
            out: LinearConfig::new(width, width).with_bias(false).with_initializer(Initializer::Zeros).init(device),
            clusters: k,
            heads: h,
        }
    }

    #[cfg(test)]
    pub(crate) fn centroids(&self) -> Tensor<B, 3> { self.centroids.val() }
    #[cfg(test)]
    pub(crate) fn bigrams_weight(&self) -> Tensor<B, 2> { self.bigrams.weight.val() }

    /// Test helper: gives the output projection non-zero weights so the layer has an effect.
    #[cfg(test)]
    pub(crate) fn randomize_out(&mut self, seed: u64) {
        let [a, b] = self.out.weight.dims();
        let data = super::jl::gaussian_matrix(a, b, seed);
        self.out.weight = Param::from_tensor(Tensor::from_data(TensorData::new(data, [a, b]), &self.out.weight.device()));
    }

    /// `prev`: ids before this chunk ([batch, heads]); None at the start of a sequence.
    /// `mask`: optional non-pad token mask ([batch, seq], 1.0 = real token, 0.0 = PAD);
    /// when provided, PAD positions are excluded from the centroid loss and its denominator.
    /// `loss_weight` scales the returned centroid loss. With `som`, the loss is the
    /// neighbourhood-weighted `sum_j w(id, j) |c_j - h|^2` instead of the winner's alone.
    pub fn forward(&self, x: Tensor<B, 3>, prev: Option<Tensor<B, 2, Int>>, mask: Option<Tensor<B, 2>>, loss_weight: f64,
        som: Option<Som>) -> NgramOut<B> {
        let [batch, seq, width] = x.dims();
        let (heads, k) = (self.heads, self.clusters);
        let dh = width / heads;
        let device = x.device();

        // [heads, batch * seq, dh], rms-normalised, detached: assignment only.
        let rows = batch * seq;
        let h = x.clone().detach().reshape([batch, seq, heads, dh]);
        let rms = (h.clone().powf_scalar(2.0).mean_dim(3) + 1e-6).sqrt();
        let h = (h / rms).swap_dims(0, 2).swap_dims(1, 2).reshape([heads, rows, dh]);

        let c = self.centroids.val();
        // argmin |h - c|^2 = argmin (|c|^2 - 2 h.c). The transpose is copied contiguous
        // first (strided-transpose matmul is wrong on WGPU for some widths, see tied_logits).
        let c_t = c.clone().detach().swap_dims(1, 2).reshape([heads * dh * k]).reshape([heads, dh, k]);
        let dist = c.clone().detach().powf_scalar(2.0).sum_dim(2).reshape([heads, 1, k]) - h.clone().matmul(c_t) * 2.0;
        let ids = dist.argmin(2).reshape([heads, rows]); // [heads, rows] Int

        // Centroid loss: pull each used centroid toward the vectors assigned to it.
        let head_base = Tensor::<B, 1, Int>::from_ints((0..heads as i32).map(|i| i * k as i32).collect::<Vec<_>>().as_slice(), &device)
            .reshape([heads, 1]);
        let loss = match som {
            None => {
                let flat = (ids.clone() + head_base).reshape([heads * rows]);
                let q = c.reshape([heads * k, dh]).select(0, flat).reshape([heads, rows, dh]);
                let sq_err = (q - h.clone()).powf_scalar(2.0);
                match mask {
                    Some(m) => {
                        let m = m.reshape([1, rows, 1]);
                        let sum = (sq_err.mean_dim(2) * m.clone()).sum();
                        let count = (m.sum() * (heads as f64)).clamp_min(1.0);
                        (sum / count).reshape([1]) * loss_weight
                    }
                    None => sq_err.mean().reshape([1]) * loss_weight,
                }
            }
            Some(s) => {
                // |h - c_j|^2 / dh for every centroid j (gradient to c only), weighted by
                // the winner's row of the torus kernel. sigma -> 0 gives the plain loss.
                let c_t = c.clone().swap_dims(1, 2).reshape([heads * dh * k]).reshape([heads, dh, k]);
                let d = (h.clone().powf_scalar(2.0).sum_dim(2) + c.powf_scalar(2.0).sum_dim(2).reshape([heads, 1, k])
                    - h.clone().matmul(c_t) * 2.0) / dh as f64;
                let kernel = Tensor::<B, 2>::from_data(TensorData::new(som_kernel(&s.grid, s.sigma), [k, k]), &device);
                let w = kernel.select(0, ids.clone().reshape([heads * rows])).reshape([heads, rows, k]);
                let per_row = (w * d).sum_dim(2); // [heads, rows, 1]
                match mask {
                    Some(m) => {
                        let m = m.reshape([1, rows, 1]);
                        let count = (m.clone().sum() * (heads as f64)).clamp_min(1.0);
                        ((per_row * m).sum() / count).reshape([1]) * loss_weight
                    }
                    None => per_row.mean().reshape([1]) * loss_weight,
                }
            }
        };

        // [batch, seq, heads] ids, previous ids shifted in (BOS state = k).
        let ids = ids.swap_dims(0, 1).reshape([batch, seq, heads]);
        let last = ids.clone().narrow(1, seq - 1, 1).reshape([batch, heads]);
        let first = match prev {
            Some(p) => p.reshape([batch, 1, heads]),
            None => Tensor::<B, 3, Int>::full([batch, 1, heads], k as i32, &device),
        };
        let prev_ids = if seq > 1 { Tensor::cat(vec![first, ids.clone().narrow(1, 0, seq - 1)], 1) } else { first };
        let head_off = Tensor::<B, 1, Int>::from_ints(
            (0..heads as i32).map(|i| i * ((k + 1) * k) as i32).collect::<Vec<_>>().as_slice(), &device)
            .reshape([1, 1, heads]);
        let rows_idx = (prev_ids * (k as i32) + ids.clone() + head_off).reshape([batch, seq * heads]);

        let emb = self.bigrams.forward(rows_idx).reshape([batch, seq, heads, dh]);
        let emb = self.norm.forward(emb).reshape([batch, seq, width]);
        NgramOut { x: x + self.out.forward(emb), last, loss, ids }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    #[test]
    fn parse_specs() {
        let c = NgramConfig::parse("64x4@0,3").unwrap().unwrap();
        assert_eq!((c.num_clusters, c.heads, c.layers.clone()), (64, 4, vec![0, 3]));
        assert_eq!(c.tag(), "_ngram64x4_at0-3");
        let c = NgramConfig::parse("32").unwrap().unwrap();
        assert_eq!((c.num_clusters, c.heads, c.layers), (32, 4, vec![0]));
        assert!(NgramConfig::parse("none").unwrap().is_none());
        assert!(NgramConfig::parse("x").is_err());
    }

    #[test]
    fn validate_limits() {
        let ok = |s: &str| NgramConfig::parse(s).unwrap().unwrap().validate(6, |_| 128);
        assert!(ok("64x4@0").is_ok());
        assert!(ok("64x4@0,5").is_ok());
        assert!(ok("64x4@6").is_err());
        assert!(ok("64x4@1,1").is_err());
        assert!(ok("64x3").is_err(), "128 / 3");
        assert!(ok("1x4").is_err());
        let one: NgramConfig = serde_json::from_str(r#"{"num_clusters": 16}"#).unwrap();
        assert_eq!((one.heads, one.layers), (4, vec![0]));
    }

    fn som_config(json: &str) -> NgramConfig { serde_json::from_str(json).unwrap() }

    #[test]
    fn som_config_tag_and_schedule() {
        let c = som_config(r#"{"num_clusters": 32, "torus": [8, 4]}"#);
        assert!(c.validate(6, |_| 64).is_ok());
        assert_eq!(c.tag(), "_ngram32x4_at0_som8x4");
        // Default [4, 0.5] over the first half, geometric.
        assert!((c.sigma_at(0.0).unwrap() - 4.0).abs() < 1e-12);
        assert!((c.sigma_at(0.25).unwrap() - (4.0f64 * 0.5).sqrt()).abs() < 1e-12);
        assert!((c.sigma_at(0.5).unwrap() - 0.5).abs() < 1e-12);
        assert!((c.sigma_at(1.0).unwrap() - 0.5).abs() < 1e-12);
        assert!(NgramConfig::parse("32").unwrap().unwrap().sigma_at(0.0).is_none());
        let c = som_config(r#"{"num_clusters": 32, "torus": [8, 4], "sigma": [2, 0.25], "sigma_until": 0.2}"#);
        assert_eq!(c.tag(), "_ngram32x4_at0_som8x4_sig2-0.25_until0.2");
        assert!((c.sigma_at(0.2).unwrap() - 0.25).abs() < 1e-12);
        let bad = |json: &str| som_config(json).validate(6, |_| 64).is_err();
        assert!(bad(r#"{"num_clusters": 32, "torus": [8, 8]}"#), "torus must cover the clusters");
        assert!(bad(r#"{"num_clusters": 32, "torus": [32, 1]}"#), "sides >= 2");
        assert!(bad(r#"{"num_clusters": 32, "sigma": [2, 1]}"#), "sigma without torus");
        assert!(bad(r#"{"num_clusters": 32, "torus": [8, 4], "sigma": [0, 1]}"#));
        assert!(bad(r#"{"num_clusters": 32, "torus": [8, 4], "sigma_until": 0}"#));
        // An old config without the keys round-trips without them.
        let plain = NgramConfig::parse("32").unwrap().unwrap();
        assert!(!serde_json::to_string(&plain).unwrap().contains("torus"));
    }

    #[test]
    fn torus_distance_kernel_and_coarse_cells() {
        let g = SomGrid { heads: 1, rows: 8, cols: 4 };
        assert_eq!(g.dist2(0, 1), 1.0);
        assert_eq!(g.dist2(0, 3), 1.0, "columns wrap");
        assert_eq!(g.dist2(0, 28), 1.0, "rows wrap (row 7)");
        assert_eq!(g.dist2(0, 4 * 4 + 2), 16.0 + 4.0);
        let k = som_kernel(&g, 1.0);
        for i in 0..32 {
            let row = &k[i * 32..(i + 1) * 32];
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(row.iter().all(|&w| w <= row[i]), "the winner weighs most");
        }
        let tiny = som_kernel(&g, 0.01);
        assert!((tiny[5 * 32 + 5] - 1.0).abs() < 1e-6, "sigma -> 0 is the plain loss");
        let (map, cells) = g.coarse_map(2);
        assert_eq!(cells, 8);
        assert_eq!(map.len(), 33);
        assert_eq!(&map[..8], &[0, 0, 1, 1, 0, 0, 1, 1]);
        assert_eq!(map[8], 2);
        assert_eq!(map[32], 8, "no previous token");
        assert_eq!(g.coarse_map(1).0[..32], (0..32).collect::<Vec<i32>>()[..]);
    }

    /// At sigma -> 0 the SOM loss is the plain winner-only loss (value and gradient).
    #[test]
    fn som_loss_reduces_to_plain() {
        use burn::backend::Autodiff;
        use burn_cubecl::CubeBackend;
        use cubecl::wgpu::WgpuRuntime;
        type Ad = Autodiff<CubeBackend<WgpuRuntime, f32, i32, u32>>;
        let device = Default::default();
        let config = som_config(r#"{"num_clusters": 8, "heads": 2, "torus": [4, 2]}"#);
        let layer = NgramLayer::<Ad>::new(&config, 8, 0, &device);
        let x = Tensor::<Ad, 3>::random([2, 5, 8], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let mask = Tensor::<Ad, 2>::from_floats([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]], &device);
        let som = Som { grid: config.grid().unwrap(), sigma: 0.01 };
        let plain = layer.forward(x.clone(), None, Some(mask.clone()), 0.25, None).loss;
        let tiny = layer.forward(x.clone(), None, Some(mask.clone()), 0.25, Some(som)).loss;
        let v = |t: Tensor<Ad, 1>| t.into_data().convert::<f32>().to_vec::<f32>().unwrap();
        assert!((v(plain.clone())[0] - v(tiny.clone())[0]).abs() < 1e-5);
        let gp: Vec<f32> = layer.centroids.val().grad(&plain.backward()).unwrap().into_data().convert::<f32>().to_vec().unwrap();
        let gt: Vec<f32> = layer.centroids.val().grad(&tiny.backward()).unwrap().into_data().convert::<f32>().to_vec().unwrap();
        assert!(gp.iter().zip(&gt).all(|(a, b)| (a - b).abs() < 1e-5));
        let wide = layer.forward(x, None, Some(mask), 0.25, Some(Som { sigma: 2.0, ..som })).loss;
        assert!(v(wide)[0] > v(plain)[0], "a wide neighbourhood also pulls far centroids");
    }

    /// Points on a 2D torus in R^4, (cos a, sin a, cos b, sin b): a SOM over an 8 x 8
    /// lattice should lay its ids out along (a, b), so lattice neighbours end up much
    /// closer than average; the plain loss gives no such order.
    #[test]
    fn som_orders_the_codebook() {
        use burn::backend::Autodiff;
        use burn_cubecl::CubeBackend;
        use cubecl::wgpu::WgpuRuntime;
        type Ad = Autodiff<CubeBackend<WgpuRuntime, f32, i32, u32>>;
        let device = Default::default();
        let config = som_config(r#"{"num_clusters": 64, "heads": 1, "torus": [8, 8]}"#);
        let grid = config.grid().unwrap();
        let mut rng = StdRng::seed_from_u64(7);
        let train = |som: bool, rng: &mut StdRng| -> f64 {
            let mut layer = NgramLayer::<Ad>::new(&config, 4, 0, &device);
            let steps = 400;
            for step in 0..steps {
                let n = 256;
                let data: Vec<f32> = (0..n).flat_map(|_| {
                    let (a, b) = (rng.gen_range(0.0..std::f32::consts::TAU), rng.gen_range(0.0..std::f32::consts::TAU));
                    [a.cos(), a.sin(), b.cos(), b.sin()]
                }).collect();
                let x = Tensor::<Ad, 3>::from_data(TensorData::new(data, [1, n, 4]), &device);
                let som = som.then(|| Som { grid, sigma: config.sigma_at(step as f64 / steps as f64).unwrap() });
                let loss = layer.forward(x, None, None, 1.0, som).loss;
                let g = layer.centroids.val().grad(&loss.backward()).unwrap();
                let c = layer.centroids.val().inner() - g * 40.0;
                layer.centroids = Param::from_tensor(Tensor::from_inner(c).require_grad());
            }
            let c: Vec<f32> = layer.centroids.val().into_data().convert::<f32>().to_vec().unwrap();
            let dist = |i: usize, j: usize| (0..4).map(|d| (c[i * 4 + d] - c[j * 4 + d]).powi(2)).sum::<f32>().sqrt() as f64;
            let (mut near, mut nn, mut all, mut na) = (0.0, 0, 0.0, 0);
            for i in 0..64 {
                for j in i + 1..64 {
                    all += dist(i, j); na += 1;
                    if grid.dist2(i, j) == 1.0 { near += dist(i, j); nn += 1; }
                }
            }
            (near / nn as f64) / (all / na as f64)
        };
        let ordered = train(true, &mut rng);
        let plain = train(false, &mut rng);
        println!("neighbour / mean centroid distance: som {ordered:.3}, plain {plain:.3}");
        assert!(ordered < 0.6, "som {ordered}");
        assert!(plain > 0.8, "plain {plain}");
    }
}
