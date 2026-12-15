//! Dense decoder-only transformer: [prompt][separator][reply] in one causal
//! sequence, pre-norm blocks of RoPE self-attention and a SwiGLU MLP.
//! Attention runs through the causal FlashAttention op (flash_attn/backend.rs),
//! so no [seq, seq] score matrix is stored for backward and the whole graph
//! works with `Autodiff<_, BalancedCheckpointing>`.
//!
//! Padding: batches are right-padded (see `build_moe_batch` in train.rs), so
//! with a causal mask no real token ever attends to a PAD key. PAD rows get
//! valid but meaningless outputs and are excluded from the loss. A batch with
//! PAD before real tokens would need a key mask this op doesn't take.
//!
//! RoPE is applied with elementwise ops (`apply_rope`) rather than
//! burn::nn::RotaryEncoding, which rotates via a [seq, dim/2, 2] x [2, 4]
//! matmul batched over batch*heads. On the non-fusion backend that matmul's
//! autotune key ignores the batch size, so a choice cached at a small batch
//! (matmul_naive) panics at batch*heads*seq >= 65536 ("Cube count too big").
//! Elementwise ops are also memory-bound, so BalancedCheckpointing recomputes
//! them instead of storing the rotated copies.
use super::{
    bpe::{BpeTokenizer, TokenizerKind},
    fixer::fix_json_syntax,
    flash_attn::backend::{FlashAttention, causal_flash_attention},
    selective_attn::{causal_selective_attention, causal_selective_attention_with_state},
    jl::{JlProjection, JlSet, JlSite},
    ngrammer::{NgramConfig, NgramLayer, Som},
    engram::{EngramConfig, EngramLayer, EngramState},
    looped::{self, LoopConfig, LoopStep},
    dca::{DcaConfig, DcaGrn, DcaStack},
    model::{GenerationResult, MLP, MLPConfig, RMSNorm, RMSNormConfig, Relu2Mlp, TEMPERATURE, TOP_K},
    samples::{Action, CardinalDir, TrainingStage},
    tokenizer::{BOS_TOKEN, EOS_TOKEN, PAD_TOKEN},
};
use anyhow::Result;
use burn::{
    module::Ignored,
    nn::{Dropout, DropoutConfig, Embedding, EmbeddingConfig, Linear, LinearConfig},
    prelude::*,
    record::{BinBytesRecorder, BinFileRecorder, FullPrecisionSettings, Recorder},
    tensor::{FloatDType, activation::softmax},
};
use serde::{Deserialize, Serialize};

#[derive(Module, Debug)]
pub(crate) struct DecBlock<B: Backend> {
    attn_norm: RMSNorm<B>,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    o: Linear<B>,
    ffn_norm: RMSNorm<B>,
    mlp: MLP<B>,
    heads: usize,
}

/// The brain-owned maps a block applies: JL maps (see jl.rs) and the attention
/// gate. Residual maps sit between blocks and are applied by the brain.
struct BlockMaps<'a, B: Backend> {
    /// head_dim -> dim for q, k (after RoPE) and v.
    attention: Option<&'a JlProjection<B>>,
    /// Normed MLP input, width -> dim.
    ffn: Option<&'a JlProjection<B>>,
    /// Normed attention input -> gate logits (config.gated_attention).
    gate: Option<&'a Linear<B>>,
    /// Runs in place of the block's SwiGLU `mlp` (config.mlp_kind = relu2).
    relu2: Option<&'a Relu2Mlp<B>>,
    /// Attention variant (config.attention).
    attn_kind: AttnKind,
}

/// Gated attention (Qiu et al. 2025, "Gated Attention for Large Language Models"):
/// each head's attention output is multiplied by sigmoid(W_g norm(x)) before the
/// output projection, with W_g reading the same normed input as q/k/v. The gate
/// depends only on the query row, so the KV cache is unchanged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttnGate {
    #[default]
    None,
    /// One scalar per head: width -> heads.
    Headwise,
    /// One value per head channel: width -> heads * head_dim.
    Elementwise,
}
impl AttnGate {
    pub fn is_none(&self) -> bool { *self == AttnGate::None }
    /// Run-name suffix.
    pub fn tag(self) -> &'static str {
        match self { AttnGate::None => "", AttnGate::Headwise => "_gateh", AttnGate::Elementwise => "_gatee" }
    }
    pub fn parse(spec: &str) -> Result<Self> {
        serde_json::from_value(serde_json::Value::String(spec.to_ascii_lowercase()))
            .map_err(|_| anyhow::anyhow!("gate must be none, headwise or elementwise, got {spec:?}"))
    }
    /// Gate outputs for a block with `heads` heads of attention width `head`.
    fn width(self, heads: usize, head: usize) -> usize {
        match self { AttnGate::None => 0, AttnGate::Headwise => heads, AttnGate::Elementwise => heads * head }
    }
}
/// The block MLP. `relu2` (Primer's squared ReLU) drops SwiGLU's third projection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MlpKind {
    #[default]
    Swiglu,
    /// w2(relu(w1 x)^2).
    Relu2,
}
impl MlpKind {
    pub fn is_swiglu(&self) -> bool { *self == MlpKind::Swiglu }
    /// Run-name suffix.
    pub fn tag(self) -> &'static str {
        match self { MlpKind::Swiglu => "", MlpKind::Relu2 => "_relu2" }
    }
    pub fn parse(spec: &str) -> Result<Self> {
        serde_json::from_value(serde_json::Value::String(spec.to_ascii_lowercase()))
            .map_err(|_| anyhow::anyhow!("mlp must be swiglu or relu2, got {spec:?}"))
    }
}
/// Attention variant: `flash` (causal FlashAttention) or `selective` (arXiv:2410.02703).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttnKind {
    #[default]
    Flash,
    Selective,
}
impl AttnKind {
    pub fn is_flash(&self) -> bool { *self == AttnKind::Flash }
    /// Run-name suffix.
    pub fn tag(self) -> &'static str {
        match self { AttnKind::Flash => "", AttnKind::Selective => "_sel" }
    }
    pub fn parse(spec: &str) -> Result<Self> {
        serde_json::from_value(serde_json::Value::String(spec.to_ascii_lowercase()))
            .map_err(|_| anyhow::anyhow!("attention must be flash or selective, got {spec:?}"))
    }
}
// Manual impls: a derive would require B: Copy.
impl<B: Backend> Clone for BlockMaps<'_, B> {
    fn clone(&self) -> Self { *self }
}
impl<B: Backend> Copy for BlockMaps<'_, B> {}
/// RoPE base, as in burn::nn::RotaryEncodingConfig's default.
const ROPE_THETA: f64 = 10_000.0;

/// cos/sin of position * theta^(-2i/dim) for pair i, shaped [1, 1, seq, dim/2, 1].
pub(super) struct RopeTables<B: Backend> {
    cos: Tensor<B, 5>,
    sin: Tensor<B, 5>,
}
impl<B: Backend> RopeTables<B> {
    pub(super) fn new(seq: usize, dim: usize, device: &B::Device) -> Self {
        let half = dim / 2;
        let (mut cos, mut sin) = (Vec::with_capacity(seq * half), Vec::with_capacity(seq * half));
        for pos in 0..seq {
            for i in 0..half {
                let angle = pos as f64 * ROPE_THETA.powf(-((2 * i) as f64) / dim as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        let table = |v: Vec<f32>| Tensor::from_data(TensorData::new(v, [1, 1, seq, half, 1]), device);
        Self { cos: table(cos), sin: table(sin) }
    }

    /// Multimodal Rotary Position Embedding (M-RoPE) for (t, y, x) 3D coordinate trajectories.
    /// coords: [batch][seq] of (t, y, x) coordinates.
    pub fn new_mrope(
        coords: &[Vec<(f32, f32, f32)>],
        dim: usize,
        device: &B::Device,
    ) -> Self {
        let batch = coords.len();
        assert!(batch > 0, "mrope requires at least 1 batch sequence");
        let seq = coords[0].len();
        let half = dim / 2;
        assert!(half > 0, "mrope head dim must be at least 2");

        let (dt_pairs, dy_pairs, dx_pairs) = if half >= 3 {
            let dt = (half + 1) / 2;
            let rem = half - dt;
            let dy = rem / 2;
            let dx = rem - dy;
            if dy == 0 {
                (dt.saturating_sub(1), 1, 1)
            } else {
                (dt, dy, dx)
            }
        } else {
            (half, 0, 0)
        };

        let total = batch * seq * half;
        let mut cos_vec = Vec::with_capacity(total);
        let mut sin_vec = Vec::with_capacity(total);

        for b in 0..batch {
            assert_eq!(coords[b].len(), seq, "all batch sequences must have identical seq len");
            for pos in 0..seq {
                let (t, y, x) = coords[b][pos];

                // 1. T axis (temporal / sequence)
                for i in 0..dt_pairs {
                    let d = (2 * dt_pairs) as f64;
                    let angle = t as f64 * ROPE_THETA.powf(-((2 * i) as f64) / d);
                    cos_vec.push(angle.cos() as f32);
                    sin_vec.push(angle.sin() as f32);
                }

                // 2. Y axis (spatial height / row)
                for i in 0..dy_pairs {
                    let d = (2 * dy_pairs) as f64;
                    let angle = y as f64 * ROPE_THETA.powf(-((2 * i) as f64) / d);
                    cos_vec.push(angle.cos() as f32);
                    sin_vec.push(angle.sin() as f32);
                }

                // 3. X axis (spatial width / col)
                for i in 0..dx_pairs {
                    let d = (2 * dx_pairs) as f64;
                    let angle = x as f64 * ROPE_THETA.powf(-((2 * i) as f64) / d);
                    cos_vec.push(angle.cos() as f32);
                    sin_vec.push(angle.sin() as f32);
                }
            }
        }

        let table = |v: Vec<f32>| {
            Tensor::from_data(TensorData::new(v, [batch, 1, seq, half, 1]), device)
        };
        Self {
            cos: table(cos_vec),
            sin: table(sin_vec),
        }
    }
}

/// Rotates interleaved pairs (x[2i], x[2i+1]) of x: [batch, heads, seq, dim],
/// the same convention as burn::nn::RotaryEncoding.
pub(super) fn apply_rope<B: Backend>(x: Tensor<B, 4>, rope: &RopeTables<B>) -> Tensor<B, 4> {
    let [batch, heads, seq, dim] = x.dims();
    let pairs = x.reshape([batch, heads, seq, dim / 2, 2]);
    let x0 = pairs.clone().narrow(4, 0, 1);
    let x1 = pairs.narrow(4, 1, 1);
    let r0 = x0.clone() * rope.cos.clone() - x1.clone() * rope.sin.clone();
    let r1 = x0 * rope.sin.clone() + x1 * rope.cos.clone();
    Tensor::cat(vec![r0, r1], 4).reshape([batch, heads, seq, dim])
}

impl<B: Backend> RopeTables<B> {
    /// Positions `start..start + len` of this table.
    pub(super) fn slice(&self, start: usize, len: usize) -> Self {
        Self { cos: self.cos.clone().narrow(2, start, len), sin: self.sin.clone().narrow(2, start, len) }
    }
}

/// One layer's cached keys (RoPE applied) and values, each [1, kv_heads, len, head_dim].
pub(super) type KvSlot<B> = Option<(Tensor<B, 4>, Tensor<B, 4>)>;

/// Keys and values of every token decoded so far, per layer. Generation feeds
/// the prompt once, then one token per step, instead of rerunning the prefix.
pub struct KvCache<B: Backend> {
    layers: Vec<KvSlot<B>>,
    len: usize,
    rope: RopeTables<B>,
    /// RoPE at the narrower head width of blocks after a JL residual projection.
    narrow_rope: Option<RopeTables<B>>,
    /// Last cluster ids per head of each N-Grammer layer ([1, heads]), for the next chunk's first bigram.
    ngram_last: Vec<Option<Tensor<B, 2, Int>>>,
    /// Last token ids and conv inputs of each Engram layer.
    engram: Vec<Option<EngramState<B>>>,
    /// Running cumulative penalty row `F_last` per layer slot for selective attention.
    selective_f: Vec<Option<Tensor<B, 3>>>,
}
impl<B: Backend> KvCache<B> {
    pub fn new(layers: usize, max_seq_len: usize, head_dim: usize, device: &B::Device) -> Self {
        Self { layers: (0..layers).map(|_| None).collect(), len: 0, rope: RopeTables::new(max_seq_len, head_dim, device), narrow_rope: None, ngram_last: Vec::new(), engram: Vec::new(), selective_f: (0..layers).map(|_| None).collect() }
    }
    pub fn new_mrope(layers: usize, coords: &[Vec<(f32, f32, f32)>], head_dim: usize, device: &B::Device) -> Self {
        Self { layers: (0..layers).map(|_| None).collect(), len: 0, rope: RopeTables::new_mrope(coords, head_dim, device), narrow_rope: None, ngram_last: Vec::new(), engram: Vec::new(), selective_f: (0..layers).map(|_| None).collect() }
    }
    pub(super) fn with_narrow_rope(mut self, rope: RopeTables<B>) -> Self {
        self.narrow_rope = Some(rope);
        self
    }
    /// RoPE for the next `len` positions.
    pub(super) fn next_rope(&self, len: usize) -> RopeTables<B> { self.rope.slice(self.len, len) }
    pub(super) fn next_narrow_rope(&self, len: usize) -> Option<RopeTables<B>> {
        self.narrow_rope.as_ref().map(|r| r.slice(self.len, len))
    }
    pub(super) fn layer(&mut self, layer: usize) -> &mut KvSlot<B> { &mut self.layers[layer] }
    pub(super) fn slots(&mut self, layer: usize) -> (&mut KvSlot<B>, &mut Option<Tensor<B, 3>>) {
        if self.selective_f.len() <= layer { self.selective_f.resize_with(layer + 1, || None); }
        (&mut self.layers[layer], &mut self.selective_f[layer])
    }
    fn ngram_slot(&mut self, index: usize) -> &mut Option<Tensor<B, 2, Int>> {
        if self.ngram_last.len() <= index { self.ngram_last.resize_with(index + 1, || None); }
        &mut self.ngram_last[index]
    }
    fn engram_slot(&mut self, index: usize) -> &mut Option<EngramState<B>> {
        if self.engram.len() <= index { self.engram.resize_with(index + 1, || None); }
        &mut self.engram[index]
    }
    pub(super) fn advance(&mut self, len: usize) { self.len += len; }
    pub fn len(&self) -> usize { self.len }
}

/// Grouped-query attention: each KV head serves `groups` consecutive query heads,
/// [batch, kv_heads, seq, dim] -> [batch, kv_heads * groups, seq, dim].
pub(super) fn repeat_kv<B: Backend>(x: Tensor<B, 4>, groups: usize) -> Tensor<B, 4> {
    if groups == 1 { return x; }
    let [batch, kv_heads, seq, dim] = x.dims();
    x.unsqueeze_dim::<5>(2).expand([batch, kv_heads, groups, seq, dim]).reshape([batch, kv_heads * groups, seq, dim])
}

/// Appends new keys/values to a layer's cache; returns all of them and how many came before.
pub(super) fn append_kv<B: Backend>(slot: &mut KvSlot<B>, k: Tensor<B, 4>, v: Tensor<B, 4>)
    -> (Tensor<B, 4>, Tensor<B, 4>, usize) {
    let (k, v, start) = match slot.take() {
        None => (k, v, 0),
        Some((past_k, past_v)) => {
            let start = past_k.dims()[2];
            (Tensor::cat(vec![past_k, k], 2), Tensor::cat(vec![past_v, v], 2), start)
        }
    };
    *slot = Some((k.clone(), v.clone()));
    (k, v, start)
}

/// Causal attention of new queries q [1, heads, t, dim] over the cached and new keys
/// (k, v: [1, kv_heads, t, dim] for the new positions, appended to `slot`). The prompt
/// runs through flash attention; later steps use grouped matmuls against the cache,
/// so the cache stays at kv_heads.
pub(super) fn cached_attention<B: FlashAttention>(
    q: Tensor<B, 4>, k: Tensor<B, 4>, v: Tensor<B, 4>, slot: &mut KvSlot<B>,
) -> Tensor<B, 4> {
    let [batch, heads, t, dim] = q.dims();
    assert_eq!(batch, 1, "KV-cached attention decodes one sequence");
    let kv_heads = k.dims()[1];
    let groups = heads / kv_heads;
    let (k, v, start) = append_kv(slot, k, v);
    if start == 0 {
        return causal_flash_attention(q, repeat_kv(k, groups), repeat_kv(v, groups));
    }
    let len = start + t;
    let dtype = q.dtype();
    let device = q.device();
    // Row g * t + i is query head g of the group at position start + i.
    let q = q.reshape([1, kv_heads, groups * t, dim]).cast(FloatDType::F32);
    let mut scores = q.matmul(k.cast(FloatDType::F32).swap_dims(2, 3)) / (dim as f64).sqrt();
    if t > 1 {
        let future: Vec<bool> = (0..groups * t).flat_map(|r| (0..len).map(move |c| c > start + r % t)).collect();
        let future = Tensor::<B, 2, Bool>::from_data(TensorData::new(future, [groups * t, len]), &device);
        scores = scores.mask_fill(future.unsqueeze::<4>(), -1e9);
    }
    softmax(scores, 3).matmul(v.cast(FloatDType::F32)).cast(dtype).reshape([1, heads, t, dim])
}

/// Cached causal selective attention (arXiv:2410.02703) using `f_slot` to carry the
/// running cumulative penalty row `F_last: [1, 1, cached_len]` across decode steps.
pub(super) fn cached_selective_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    slot: &mut KvSlot<B>,
    f_slot: &mut Option<Tensor<B, 3>>,
) -> Tensor<B, 4> {
    let [batch, heads, t, dim] = q.dims();
    assert_eq!(batch, 1, "KV-cached attention decodes one sequence");
    let kv_heads = k.dims()[1];
    let groups = heads / kv_heads;
    let (k, v, start) = append_kv(slot, k, v);
    if start == 0 {
        let (out, f_last) = causal_selective_attention_with_state(q, repeat_kv(k, groups), repeat_kv(v, groups));
        *f_slot = Some(f_last);
        return out;
    }
    let len = start + t;
    let dtype = q.dtype();
    let device = q.device();
    let q_f32 = q.reshape([1, kv_heads, groups * t, dim]).cast(FloatDType::F32);
    let mut scores = q_f32.matmul(k.cast(FloatDType::F32).swap_dims(2, 3)) / (dim as f64).sqrt();
    let head0 = scores.clone().slice([0..1, 0..1, 0..t, 0..len]).reshape([1, t, len]);
    let s_keep: Vec<f32> = (0..t)
        .flat_map(|r| (0..len).map(move |j| if j > 0 && j < start + r { 1.0 } else { 0.0 }))
        .collect();
    let s_mask = Tensor::<B, 3>::from_data(TensorData::new(s_keep, [1, t, len]), &device);
    let s_new = burn::tensor::activation::relu(head0) * s_mask;
    let f_prev = f_slot.take().expect("selective attention cache missing f_last");
    let f_prev_padded = Tensor::cat(vec![f_prev, Tensor::zeros([1, 1, t], &device)], 2);
    let f_new = f_prev_padded + s_new.cumsum(1);
    *f_slot = Some(f_new.clone().slice([0..1, (t - 1)..t, 0..len]));
    let f_sub = if groups == 1 {
        f_new.unsqueeze_dim::<4>(1)
    } else {
        f_new.unsqueeze_dim::<4>(1).expand([1, groups, t, len]).reshape([1, 1, groups * t, len])
    };
    scores = scores - f_sub;
    if t > 1 {
        let future: Vec<bool> = (0..groups * t).flat_map(|r| (0..len).map(move |c| c > start + r % t)).collect();
        let future = Tensor::<B, 2, Bool>::from_data(TensorData::new(future, [groups * t, len]), &device);
        scores = scores.mask_fill(future.unsqueeze::<4>(), -1e9);
    }
    softmax(scores, 3).matmul(v.cast(FloatDType::F32)).cast(dtype).reshape([1, heads, t, dim])
}

/// A block's attention inputs: q, k, v and the optional gate.
struct Qkv<B: Backend> {
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    gate: Option<Tensor<B, 4>>,
}

impl<B: FlashAttention> DecBlock<B> {
    /// Per-head q, k (RoPE applied) and v, [batch, heads, seq, dim], through the
    /// block's attention JL map if it has one, plus the attention gate
    /// [batch, heads, seq, 1 or dim] when the block has one.
    fn qkv(&self, x: &Tensor<B, 3>, rope: &RopeTables<B>, maps: BlockMaps<B>) -> Qkv<B> {
        let norm = self.attn_norm.forward(x.clone());
        self.qkv_normed([norm.clone(), norm.clone(), norm], rope, maps)
    }
    /// `qkv` from separately normed query, key and value inputs (DCA); the gate reads the query's.
    fn qkv_normed(&self, [nq, nk, nv]: [Tensor<B, 3>; 3], rope: &RopeTables<B>, maps: BlockMaps<B>) -> Qkv<B> {
        let [batch, seq, width] = nq.dims();
        let hd = width / self.heads;
        let split = |t: Tensor<B, 3>| t.reshape([batch, seq, self.heads, hd]).swap_dims(1, 2);
        let gate = maps.gate.map(|g| {
            let logits = g.forward(nq.clone());
            let per_head = logits.dims()[2] / self.heads;
            burn::tensor::activation::sigmoid(logits.reshape([batch, seq, self.heads, per_head]).swap_dims(1, 2))
        });
        let q = apply_rope(split(self.q.forward(nq)), rope);
        let k = apply_rope(split(self.k.forward(nk)), rope);
        let v = split(self.v.forward(nv));
        let (q, k, v) = match maps.attention {
            Some(p) => {
                // Attention scales scores by 1/sqrt(dim); this restores 1/sqrt(head_dim),
                // so (qR).(kR) is scored like the unprojected q.k it estimates.
                let rescale = (p.out_dim() as f64 / hd as f64).sqrt();
                (p.forward(q) * rescale, p.forward(k), p.forward(v))
            }
            None => (q, k, v),
        };
        Qkv { q, k, v, gate }
    }
    /// Residual add of the (gated) attention output [batch, heads, seq, dim], then the
    /// MLP (or `mlp` in its place). Returns the block output, MLP input and MLP output.
    fn finish(&self, x: Tensor<B, 3>, attn: Tensor<B, 4>, gate: Option<Tensor<B, 4>>, maps: BlockMaps<B>,
        mlp: Option<&WirMlp<B>>) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>) {
        let (x, _, mlp_in, mlp_out) = self.attend_mlp(x, attn, gate, maps, mlp);
        (x + mlp_out.clone(), mlp_in, mlp_out)
    }
    /// x + the (gated) attention output, then the MLP's input and output. Returns
    /// (x + attention, attention, MLP input, MLP output).
    fn attend_mlp(&self, x: Tensor<B, 3>, attn: Tensor<B, 4>, gate: Option<Tensor<B, 4>>, maps: BlockMaps<B>,
        mlp: Option<&WirMlp<B>>) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>) {
        let [batch, heads, seq, dim] = attn.dims();
        let attn = match gate {
            Some(g) => attn * g,
            None => attn,
        };
        let attn = self.o.forward(attn.swap_dims(1, 2).reshape([batch, seq, heads * dim]));
        let x = x + attn.clone();
        let mut mlp_in = self.ffn_norm.forward(x.clone());
        if let Some(p) = maps.ffn {
            mlp_in = p.forward(mlp_in);
        }
        let mlp_out = match (mlp, maps.relu2) {
            (Some(m), _) => m.forward(mlp_in.clone()),
            (None, Some(m)) => m.forward(mlp_in.clone()),
            (None, None) => self.mlp.forward(mlp_in.clone()),
        };
        (x, attn, mlp_in, mlp_out)
    }
    /// DCA block (dca.rs): attention reads the query, key and value mixes, the MLP's
    /// residual base is the query mix, and the result is attention + MLP (the block's
    /// new stack entry). `slot` = cached decoding.
    fn forward_dca(&self, [xq, xk, xv]: [Tensor<B, 3>; 3], rope: &RopeTables<B>, maps: BlockMaps<B>,
        slots: Option<(&mut KvSlot<B>, &mut Option<Tensor<B, 3>>)>) -> Tensor<B, 3> {
        let normed = [self.attn_norm.forward(xq.clone()), self.attn_norm.forward(xk), self.attn_norm.forward(xv)];
        let Qkv { q, k, v, gate } = self.qkv_normed(normed, rope, maps);
        let attn = match (slots, maps.attn_kind) {
            (Some((slot, _)), AttnKind::Flash) => cached_attention(q, k, v, slot),
            (Some((slot, f_slot)), AttnKind::Selective) => cached_selective_attention(q, k, v, slot, f_slot),
            (None, AttnKind::Flash) => causal_flash_attention(q, k, v),
            (None, AttnKind::Selective) => causal_selective_attention(q, k, v),
        };
        let (_, attn, _, mlp_out) = self.attend_mlp(xq, attn, gate, maps, None);
        attn + mlp_out
    }
    fn forward_cached(&self, x: Tensor<B, 3>, rope: &RopeTables<B>, maps: BlockMaps<B>,
        slot: &mut KvSlot<B>, f_slot: &mut Option<Tensor<B, 3>>) -> Tensor<B, 3> {
        let Qkv { q, k, v, gate } = self.qkv(&x, rope, maps);
        let attn = match maps.attn_kind {
            AttnKind::Flash => cached_attention(q, k, v, slot),
            AttnKind::Selective => cached_selective_attention(q, k, v, slot, f_slot),
        };
        self.finish(x, attn, gate, maps, None).0
    }
    fn forward(&self, x: Tensor<B, 3>, rope: &RopeTables<B>, maps: BlockMaps<B>) -> Tensor<B, 3> {
        let Qkv { q, k, v, gate } = self.qkv(&x, rope, maps);
        let attn = match maps.attn_kind {
            AttnKind::Flash => causal_flash_attention(q, k, v),
            AttnKind::Selective => causal_selective_attention(q, k, v),
        };
        self.finish(x, attn, gate, maps, None).0
    }
    /// Causal block with no JL maps (used by blt.rs).
    pub(crate) fn forward_plain(&self, x: Tensor<B, 3>, rope: &RopeTables<B>) -> Tensor<B, 3> {
        self.forward(x, rope, BlockMaps { attention: None, ffn: None, gate: None, relu2: None, attn_kind: AttnKind::Flash })
    }
    /// `forward_plain` for new positions after those cached in `slot` (used by blt.rs).
    pub(crate) fn forward_cached_plain(&self, x: Tensor<B, 3>, rope: &RopeTables<B>, slot: &mut KvSlot<B>) -> Tensor<B, 3> {
        let mut unused = None;
        self.forward_cached(x, rope, BlockMaps { attention: None, ffn: None, gate: None, relu2: None, attn_kind: AttnKind::Flash }, slot, &mut unused)
    }
}

impl<B: Backend> DecBlock<B> {
    /// A plain pre-norm block: RoPE attention over `heads` and a SwiGLU MLP of width `ff`.
    pub(crate) fn new(width: usize, heads: usize, ff: usize, device: &B::Device) -> Self {
        assert!(width % heads == 0 && (width / heads) % 2 == 0, "block width must split into even heads");
        let linear = |from: usize, to: usize| LinearConfig::new(from, to).with_bias(false).init(device);
        DecBlock {
            attn_norm: RMSNormConfig::new(width).init(device),
            q: linear(width, width),
            k: linear(width, width),
            v: linear(width, width),
            o: linear(width, width),
            ffn_norm: RMSNormConfig::new(width).init(device),
            mlp: MLPConfig::new(width, ff).init(device),
            heads,
        }
    }
}

/// A one-hidden-layer network standing in for a block's MLP, in nn.Linear layout:
/// w1 [h, d], b1 [h], w2 [d, h], b2 [d]. Hidden units are relu(w1 x + b1), or with
/// `up` = (w3 [h, d], b3 [h]) SwiGLU units silu(w1 x + b1) * (w3 x + b3). Used to run
/// WIR-compiled weights inside the real model (`wir_decoder`).
pub struct WirMlp<B: Backend> {
    pub w1: Tensor<B, 2>,
    pub b1: Tensor<B, 1>,
    pub w2: Tensor<B, 2>,
    pub b2: Tensor<B, 1>,
    pub up: Option<(Tensor<B, 2>, Tensor<B, 1>)>,
}
impl<B: Backend> WirMlp<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq, width] = x.dims();
        let x = x.reshape([batch * seq, width]);
        let z = x.clone().matmul(self.w1.clone().transpose()) + self.b1.clone().unsqueeze();
        let h = match &self.up {
            None => burn::tensor::activation::relu(z),
            Some((w3, b3)) => {
                burn::tensor::activation::silu(z) * (x.matmul(w3.clone().transpose()) + b3.clone().unsqueeze())
            }
        };
        let y = h.matmul(self.w2.clone().transpose()) + self.b2.clone().unsqueeze();
        y.reshape([batch, seq, self.w2.dims()[0]])
    }
}

impl<B: FlashAttention> DecBlock<B> {
    /// `forward` with the MLP optionally replaced; also returns the MLP's input and output.
    /// With an FFN JL map, the MLP input is the projected one.
    fn forward_probe(&self, x: Tensor<B, 3>, rope: &RopeTables<B>, maps: BlockMaps<B>, mlp: Option<&WirMlp<B>>)
        -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>) {
        let Qkv { q, k, v, gate } = self.qkv(&x, rope, maps);
        let attn = match maps.attn_kind {
            AttnKind::Flash => causal_flash_attention(q, k, v),
            AttnKind::Selective => causal_selective_attention(q, k, v),
        };
        self.finish(x, attn, gate, maps, mlp)
    }
}

#[derive(Module, Debug)]
pub struct YumonDecBrain<B: Backend> {
    pub config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    pub token_head: Linear<B>,
    /// JL maps (config.jl), in this order: one for `residual`, then one per
    /// affected block for `attention`, then for `ffn`. Older records load as
    /// `LegacyDecBrain`.
    jl: Vec<JlProjection<B>>,
    /// Factorized embedding (config.token_embed_dim): table width -> model width.
    embed_in: Option<Linear<B>>,
    /// Tied head when the head width differs from the table width: head -> table.
    /// The projections are the last fields so older records load as `JlDecBrain`.
    head_down: Option<Linear<B>>,
    /// N-Grammer layers (config.ngram), in layer order.
    ngram: Vec<NgramLayer<B>>,
    /// Attention gates (config.gated_attention), one per block.
    attn_gates: Vec<Linear<B>>,
    /// Squared-ReLU MLPs (config.mlp_kind = relu2), one per block; each block's own
    /// `mlp` is then an unused width-1 placeholder. Last field, so older records load
    /// through the shorter layouts below.
    relu2_mlps: Vec<Relu2Mlp<B>>,
    /// Engram layers (config.engram), in layer order. Older records load as `Relu2DecBrain`.
    engram: Vec<EngramLayer<B>>,
    /// DeepCrossAttention mixes (config.dca): q, k, v per loop step, then the final
    /// one. Last field, so older records load as `EngramDecBrain`.
    dca: Vec<DcaGrn<B>>,
}

/// Tied-head logits `x E^T`: x [batch, seq, d], table E [vocab, d].
/// Burn 0.20 / CubeCL 0.9 matmul against the strided `E.transpose()` is wrong on
/// WGPU when d is not a multiple of 16 (d = 8 or 24 with vocab >= 4096: off by
/// ~0.6; 16 and 32 exact), so the flat reshape round trip copies it contiguous first.
pub(crate) fn tied_logits<B: Backend>(x: Tensor<B, 3>, table: Tensor<B, 2>) -> Tensor<B, 3> {
    let [batch, seq, d] = x.dims();
    let [vocab, _] = table.dims();
    let table_t = table.transpose().reshape([d * vocab]).reshape([d, vocab]);
    x.reshape([batch * seq, d]).matmul(table_t).reshape([batch, seq, vocab])
}

/// Record layout before DCA mixes (with Engram layers).
#[derive(Module, Debug)]
struct EngramDecBrain<B: Backend> {
    config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    token_head: Linear<B>,
    jl: Vec<JlProjection<B>>,
    embed_in: Option<Linear<B>>,
    head_down: Option<Linear<B>>,
    ngram: Vec<NgramLayer<B>>,
    attn_gates: Vec<Linear<B>>,
    relu2_mlps: Vec<Relu2Mlp<B>>,
    engram: Vec<EngramLayer<B>>,
}

/// Record layout before Engram layers (with squared-ReLU MLPs).
#[derive(Module, Debug)]
struct Relu2DecBrain<B: Backend> {
    config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    token_head: Linear<B>,
    jl: Vec<JlProjection<B>>,
    embed_in: Option<Linear<B>>,
    head_down: Option<Linear<B>>,
    ngram: Vec<NgramLayer<B>>,
    attn_gates: Vec<Linear<B>>,
    relu2_mlps: Vec<Relu2Mlp<B>>,
}

/// Record layout before squared-ReLU MLPs (with attention gates).
#[derive(Module, Debug)]
struct GatedDecBrain<B: Backend> {
    config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    token_head: Linear<B>,
    jl: Vec<JlProjection<B>>,
    embed_in: Option<Linear<B>>,
    head_down: Option<Linear<B>>,
    ngram: Vec<NgramLayer<B>>,
    attn_gates: Vec<Linear<B>>,
}

/// Record layout before attention gates (with N-Grammer layers).
#[derive(Module, Debug)]
struct NgramDecBrain<B: Backend> {
    config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    token_head: Linear<B>,
    jl: Vec<JlProjection<B>>,
    embed_in: Option<Linear<B>>,
    head_down: Option<Linear<B>>,
    ngram: Vec<NgramLayer<B>>,
}

/// Record layout before N-Grammer layers (with the embedding projections).
#[derive(Module, Debug)]
struct ProjDecBrain<B: Backend> {
    config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    token_head: Linear<B>,
    jl: Vec<JlProjection<B>>,
    embed_in: Option<Linear<B>>,
    head_down: Option<Linear<B>>,
}

/// Record layout before the embedding projections.
#[derive(Module, Debug)]
struct JlDecBrain<B: Backend> {
    config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    token_head: Linear<B>,
    jl: Vec<JlProjection<B>>,
}

/// Record layout before the JL experiment.
#[derive(Module, Debug)]
struct LegacyDecBrain<B: Backend> {
    config: Ignored<YumonDecBrainConfig>,
    embedding: Embedding<B>,
    blocks: Vec<DecBlock<B>>,
    norm: RMSNorm<B>,
    dropout: Dropout,
    token_head: Linear<B>,
}

/// Loads a record; the config picks the layout. A shorter layout also reads newer
/// records whose trailing fields are empty (bincode ignores the trailing bytes), so
/// the full layout is only needed with DCA mixes, `EngramDecBrain` with Engram
/// layers, `Relu2DecBrain` with
/// squared-ReLU MLPs, `GatedDecBrain` with
/// attention gates, `NgramDecBrain` with
/// N-Grammer layers, `ProjDecBrain` with embedding projections, `JlDecBrain` with JL
/// maps, and `LegacyDecBrain` otherwise. (Try-then-fall-back is not an option:
/// BinBytesRecorder panics on a short record instead of returning an error.)
fn load_dec_record<B: Backend, R: Recorder<B>>(recorder: &R, args: R::LoadArgs,
    config: &YumonDecBrainConfig, device: &B::Device) -> Result<YumonDecBrainRecord<B>> {
    let err = |e| anyhow::anyhow!("load: {e:?}");
    if config.dca.is_some() {
        return recorder.load(args, device).map_err(err);
    }
    if config.engram.is_some() {
        let old = recorder.load::<EngramDecBrainRecord<B>>(args, device).map_err(err)?;
        return Ok(YumonDecBrainRecord {
            config: old.config, embedding: old.embedding, blocks: old.blocks, norm: old.norm,
            dropout: old.dropout, token_head: old.token_head, jl: old.jl, embed_in: old.embed_in,
            head_down: old.head_down, ngram: old.ngram, attn_gates: old.attn_gates, relu2_mlps: old.relu2_mlps,
            engram: old.engram, dca: Vec::new(),
        });
    }
    if !config.mlp_kind.is_swiglu() {
        let old = recorder.load::<Relu2DecBrainRecord<B>>(args, device).map_err(err)?;
        return Ok(YumonDecBrainRecord {
            config: old.config, embedding: old.embedding, blocks: old.blocks, norm: old.norm,
            dropout: old.dropout, token_head: old.token_head, jl: old.jl, embed_in: old.embed_in,
            head_down: old.head_down, ngram: old.ngram, attn_gates: old.attn_gates, relu2_mlps: old.relu2_mlps,
            engram: Vec::new(), dca: Vec::new(),
        });
    }
    if !config.gated_attention.is_none() {
        let old = recorder.load::<GatedDecBrainRecord<B>>(args, device).map_err(err)?;
        return Ok(YumonDecBrainRecord {
            config: old.config, embedding: old.embedding, blocks: old.blocks, norm: old.norm,
            dropout: old.dropout, token_head: old.token_head, jl: old.jl, embed_in: old.embed_in,
            head_down: old.head_down, ngram: old.ngram, attn_gates: old.attn_gates, relu2_mlps: Vec::new(), engram: Vec::new(), dca: Vec::new(),
        });
    }
    if config.active_ngram().is_some() {
        let old = recorder.load::<NgramDecBrainRecord<B>>(args, device).map_err(err)?;
        return Ok(YumonDecBrainRecord {
            config: old.config, embedding: old.embedding, blocks: old.blocks, norm: old.norm,
            dropout: old.dropout, token_head: old.token_head, jl: old.jl, embed_in: old.embed_in,
            head_down: old.head_down, ngram: old.ngram, attn_gates: Vec::new(), relu2_mlps: Vec::new(), engram: Vec::new(), dca: Vec::new(),
        });
    }
    if config.embed_in_dims().is_some() || config.head_down_dims().is_some() {
        let old = recorder.load::<ProjDecBrainRecord<B>>(args, device).map_err(err)?;
        return Ok(YumonDecBrainRecord {
            config: old.config, embedding: old.embedding, blocks: old.blocks, norm: old.norm,
            dropout: old.dropout, token_head: old.token_head, jl: old.jl, embed_in: old.embed_in,
            head_down: old.head_down, ngram: Vec::new(), attn_gates: Vec::new(), relu2_mlps: Vec::new(), engram: Vec::new(), dca: Vec::new(),
        });
    }
    if config.active_jl().is_some() {
        let old = recorder.load::<JlDecBrainRecord<B>>(args, device).map_err(err)?;
        return Ok(YumonDecBrainRecord {
            config: old.config, embedding: old.embedding, blocks: old.blocks, norm: old.norm,
            dropout: old.dropout, token_head: old.token_head, jl: old.jl, embed_in: None, head_down: None, ngram: Vec::new(), attn_gates: Vec::new(), relu2_mlps: Vec::new(), engram: Vec::new(), dca: Vec::new(),
        });
    }
    let old = recorder.load::<LegacyDecBrainRecord<B>>(args, device).map_err(err)?;
    Ok(YumonDecBrainRecord {
        config: old.config, embedding: old.embedding, blocks: old.blocks, norm: old.norm,
        dropout: old.dropout, token_head: old.token_head, jl: Vec::new(), embed_in: None, head_down: None, ngram: Vec::new(), attn_gates: Vec::new(), relu2_mlps: Vec::new(), engram: Vec::new(), dca: Vec::new(),
    })
}
#[derive(Config, Debug)]
pub struct YumonDecBrainConfig {
    pub vocab_size: usize,
    pub training_stage: TrainingStage,
    #[config(default = 0.05)]
    pub dropout_rate: f64,
    #[config(default = 256)]
    pub embed_dim: usize,
    #[config(default = 256)]
    pub hidden_units: usize,
    #[config(default = 2)]
    pub n_layers: usize,
    #[config(default = 4)]
    pub attn_heads: usize,
    #[config(default = 1024)]
    pub ff_dim: usize,
    #[config(default = 320)]
    pub max_seq_len: usize,
    /// Johnson-Lindenstrauss projection experiment (jl.rs, docs/JL.md).
    #[config(default = "None")]
    pub jl: Option<JlSet>,
    /// Logits from the token embedding table (h E^T) instead of a separate head.
    #[config(default = false)]
    pub tie_embeddings: bool,
    /// Token embedding table width when it differs from `embed_dim` (the model
    /// width); a learned projection maps it to the model width.
    #[config(default = "None")]
    pub token_embed_dim: Option<usize>,
    /// N-Grammer layers (ngrammer.rs).
    #[config(default = "None")]
    pub ngram: Option<NgramConfig>,
    /// Sigmoid gate on each head's attention output (`AttnGate`).
    #[config(default = "AttnGate::None")]
    pub gated_attention: AttnGate,
    /// Block MLP (`MlpKind`).
    #[config(default = "MlpKind::Swiglu")]
    pub mlp_kind: MlpKind,
    /// Attention variant (`AttnKind`): `flash` (default) or `selective`.
    #[config(default = "AttnKind::Flash")]
    pub attention: AttnKind,
    /// Engram layers (engram.rs).
    #[config(default = "None")]
    pub engram: Option<EngramConfig>,
    /// Looped core blocks (looped.rs, docs/LOOPED.md).
    #[config(default = "None")]
    pub looped: Option<LoopConfig>,
    /// DeepCrossAttention (dca.rs, docs/DCA.md).
    #[config(default = "None")]
    pub dca: Option<DcaConfig>,
}

/// Widths of one block: residual, MLP hidden, per-head attention, MLP input.
struct BlockWidths { width: usize, ff: usize, head: usize, mlp_in: usize }

impl YumonDecBrainConfig {
    /// The JL config when it adds a projection.
    fn active_jl(&self) -> Option<&JlSet> { self.jl.as_ref().filter(|j| j.active()) }
    fn active_ngram(&self) -> Option<&NgramConfig> { self.ngram.as_ref() }
    /// Index into `YumonDecBrain.ngram` of the layer before block `layer`.
    fn ngram_index(&self, layer: usize) -> Option<usize> {
        self.active_ngram().and_then(|n| n.layers.iter().position(|&l| l == layer))
    }
    /// Index into `YumonDecBrain.engram` of the layer before block `layer`.
    fn engram_index(&self, layer: usize) -> Option<usize> {
        self.engram.as_ref().and_then(|e| e.layers.iter().position(|&l| l == layer))
    }
    /// Block applications in order (each block once without a loop).
    pub fn loop_steps(&self) -> Vec<LoopStep> { looped::steps(self.looped.as_ref(), self.n_layers) }
    /// Blocks something sits before (N-Grammer, Engram, residual JL), for loop validation.
    fn layers_before(&self) -> Vec<(&'static str, usize)> {
        let mut out: Vec<(&'static str, usize)> = Vec::new();
        if let Some(n) = &self.ngram { out.extend(n.layers.iter().map(|&l| ("ngram", l))); }
        if let Some(e) = &self.engram { out.extend(e.layers.iter().map(|&l| ("engram", l))); }
        if let Some(from) = self.jl_from(JlSite::Residual) { out.push(("residual jl", from)); }
        out
    }
    pub fn validate_loop(&self) -> anyhow::Result<()> {
        match &self.looped {
            Some(c) => c.validate(self.n_layers, &self.layers_before()),
            None => Ok(()),
        }
    }
    /// The active map at `site`.
    pub fn jl_site(&self, site: JlSite) -> Option<&crate::brain::jl::JlConfig> {
        self.active_jl().and_then(|j| j.site(site))
    }
    fn jl_from(&self, site: JlSite) -> Option<usize> {
        self.jl_site(site).map(|j| j.from_layer)
    }
    /// `site`'s target width when its map covers block `layer`.
    fn jl_covers(&self, site: JlSite, layer: usize) -> Option<usize> {
        self.jl_site(site).filter(|j| layer >= j.from_layer && layer < self.n_layers).map(|j| j.dim)
    }
    /// Residual width before block `layer` (`n_layers` = at the head).
    pub fn width_at(&self, layer: usize) -> usize {
        self.active_jl().map_or(self.embed_dim, |j| j.width_at(self.embed_dim, layer))
    }
    fn block_widths(&self, layer: usize) -> BlockWidths {
        let width = self.width_at(layer);
        let ff = match self.jl_site(JlSite::Residual) {
            Some(r) if width != self.embed_dim => r.narrow_ff_dim(self.embed_dim, self.ff_dim),
            _ => self.ff_dim,
        };
        let head = self.jl_covers(JlSite::Attention, layer).unwrap_or(width / self.attn_heads);
        let mlp_in = self.jl_covers(JlSite::Ffn, layer).unwrap_or(width);
        BlockWidths { width, ff, head, mlp_in }
    }
    /// Width of the token embedding table.
    pub fn effective_token_embed_dim(&self) -> usize {
        self.token_embed_dim.unwrap_or(self.embed_dim)
    }
    /// (from, to) of the table -> model width projection, when factorized.
    fn embed_in_dims(&self) -> Option<(usize, usize)> {
        let table = self.effective_token_embed_dim();
        (table != self.embed_dim).then_some((table, self.embed_dim))
    }
    /// (from, to) of the head -> table projection: tied, and the head width
    /// (embed_dim, or a residual JL map's width) differs from the table's.
    fn head_down_dims(&self) -> Option<(usize, usize)> {
        let (head, table) = (self.width_at(self.n_layers), self.effective_token_embed_dim());
        (self.tie_embeddings && head != table).then_some((head, table))
    }
    /// Maps per site in `YumonDecBrain.jl`: residual, attention, ffn.
    fn jl_counts(&self) -> [usize; 3] {
        let per_block = |site| self.jl_from(site).map_or(0, |from| self.n_layers - from);
        [self.jl_from(JlSite::Residual).is_some() as usize, per_block(JlSite::Attention), per_block(JlSite::Ffn)]
    }
    pub fn init<B: Backend>(&self, device: &B::Device) -> YumonDecBrain<B> {
        assert!(self.n_layers > 0 && self.max_seq_len > 0 && self.vocab_size > 0);
        assert!(self.attn_heads > 0 && self.embed_dim > 0 && self.embed_dim % self.attn_heads == 0);
        assert!(
            (self.embed_dim / self.attn_heads) % 2 == 0,
            "RoPE requires even head width"
        );
        if let Some(jl) = &self.jl {
            jl.validate(self.embed_dim, self.attn_heads, self.n_layers).expect("invalid jl config");
        }
        if let Some(ng) = &self.ngram {
            ng.validate(self.n_layers, |l| self.width_at(l)).expect("invalid ngram config");
        }
        if let Some(e) = &self.engram {
            e.validate(self.n_layers).expect("invalid engram config");
            e.validate_som(self.ngram.as_ref().and_then(|n| n.grid())).expect("invalid engram.som");
            if !e.som.is_empty() {
                let ng = self.ngram.as_ref().expect("engram.som needs ngram");
                for &l in &e.layers {
                    assert!(ng.layers.iter().any(|&n| n <= l), "engram.som at block {l} needs an N-Grammer layer at or before it");
                }
            }
        }
        self.validate_loop().expect("invalid loop config");
        if let Some(d) = &self.dca {
            d.validate(self.jl_from(JlSite::Residual).is_some(), self.looped.as_ref()).expect("invalid dca config");
        }
        let linear = |from: usize, to: usize| LinearConfig::new(from, to).with_bias(false).init(device);
        let mut jl = Vec::new();
        if let Some(set) = self.active_jl() {
            if let Some(from) = self.jl_from(JlSite::Residual) {
                jl.push(set.projection(JlSite::Residual, self.embed_dim, from, device));
            }
            if let Some(from) = self.jl_from(JlSite::Attention) {
                jl.extend((from..self.n_layers)
                    .map(|l| set.projection(JlSite::Attention, self.width_at(l) / self.attn_heads, l, device)));
            }
            if let Some(from) = self.jl_from(JlSite::Ffn) {
                jl.extend((from..self.n_layers).map(|l| set.projection(JlSite::Ffn, self.width_at(l), l, device)));
            }
        }
        let out_width = self.width_at(self.n_layers);
        // N(0, 1/fan_in) keeps the activation scale through each projection.
        let projection = |(from, to): (usize, usize)| LinearConfig::new(from, to)
            .with_initializer(burn::nn::Initializer::Normal { mean: 0.0, std: 1.0 / (from as f64).sqrt() })
            .with_bias(false)
            .init(device);
        let embedding = EmbeddingConfig::new(self.vocab_size, self.effective_token_embed_dim());
        // A tied table is also the head: N(0, 0.02) keeps the first logits small.
        let embedding = if self.tie_embeddings {
            embedding.with_initializer(burn::nn::Initializer::Normal { mean: 0.0, std: 0.02 })
        } else {
            embedding
        };
        YumonDecBrain {
            config: Ignored(self.clone()),
            embedding: embedding.init(device),
            blocks: (0..self.n_layers)
                .map(|layer| {
                    let w = self.block_widths(layer);
                    DecBlock {
                        attn_norm: RMSNormConfig::new(w.width).init(device),
                        q: linear(w.width, w.width),
                        k: linear(w.width, w.width),
                        v: linear(w.width, w.width),
                        o: linear(self.attn_heads * w.head, w.width),
                        ffn_norm: RMSNormConfig::new(w.width).init(device),
                        // Width 1 placeholder when relu2_mlps holds the real MLPs.
                        mlp: MLPConfig::new(w.width, if self.mlp_kind.is_swiglu() { w.ff } else { 1 })
                            .with_d_input(Some(w.mlp_in)).init(device),
                        heads: self.attn_heads,
                    }
                })
                .collect(),
            norm: RMSNormConfig::new(out_width).init(device),
            dropout: DropoutConfig::new(self.dropout_rate).init(),
            // Unused 1 x 1 placeholder when tied.
            token_head: if self.tie_embeddings {
                LinearConfig::new(1, 1).init(device)
            } else {
                LinearConfig::new(out_width, self.vocab_size).init(device)
            },
            jl,
            embed_in: self.embed_in_dims().map(projection),
            head_down: self.head_down_dims().map(projection),
            ngram: self.active_ngram().map_or_else(Vec::new, |n| {
                n.layers.iter().map(|&l| NgramLayer::new(n, self.width_at(l), l, device)).collect()
            }),
            attn_gates: self.gate_dims().into_iter().map(|(from, to)| linear(from, to)).collect(),
            relu2_mlps: if self.mlp_kind.is_swiglu() { Vec::new() } else {
                (0..self.n_layers).map(|layer| {
                    let w = self.block_widths(layer);
                    Relu2Mlp::new(w.mlp_in, w.ff, w.width, 0.02, device)
                }).collect()
            },
            engram: self.engram.as_ref().map_or_else(Vec::new, |e| {
                let grid = self.ngram.as_ref().and_then(|n| n.grid());
                (0..e.layers.len()).map(|i| EngramLayer::new(e, self.width_at(e.layers[i]), self.vocab_size, i, grid, device)).collect()
            }),
            dca: self.dca_grns(device),
        }
    }
    /// The DCA mixes, created last so the other weights match the seed's plain model.
    fn dca_grns<B: Backend>(&self, device: &B::Device) -> Vec<DcaGrn<B>> {
        self.dca.as_ref().map_or_else(Vec::new, |d| {
            (0..d.grns(self.loop_steps().len())).map(|_| DcaGrn::new(d, self.embed_dim, device)).collect()
        })
    }
    /// Weights in the DCA mixes.
    pub fn dca_param_count(&self) -> usize {
        self.dca.as_ref().map_or(0, |d| d.param_count(self.loop_steps().len(), self.embed_dim))
    }
    /// Weights in block `w`'s MLP (with the width-1 placeholder for relu2).
    fn mlp_param_count(&self, w: &BlockWidths) -> usize {
        match self.mlp_kind {
            MlpKind::Swiglu => 2 * w.mlp_in * w.ff + w.ff * w.width,
            MlpKind::Relu2 => (w.mlp_in + w.width) * w.ff + 2 * w.mlp_in + w.width,
        }
    }
    /// (from, to) of each block's attention gate; empty without gating.
    fn gate_dims(&self) -> Vec<(usize, usize)> {
        if self.gated_attention.is_none() { return Vec::new(); }
        (0..self.n_layers).map(|l| {
            let w = self.block_widths(l);
            (w.width, self.gated_attention.width(self.attn_heads, w.head))
        }).collect()
    }
    /// Weights in the attention gates.
    pub fn gate_param_count(&self) -> usize {
        self.gate_dims().iter().map(|(from, to)| from * to).sum()
    }
    /// Weights in the model, embeddings, head and JL maps included.
    pub fn param_count(&self) -> usize {
        let (v, h) = (self.vocab_size, self.attn_heads);
        let blocks: usize = (0..self.n_layers).map(|layer| {
            let w = self.block_widths(layer);
            3 * w.width * w.width + h * w.head * w.width + 2 * w.width + self.mlp_param_count(&w)
        }).sum();
        let out = self.width_at(self.n_layers);
        // Tied: only the 1 x 1 placeholder (weight and bias).
        let head = if self.tie_embeddings { 2 } else { out * v + v };
        let projections: usize = [self.embed_in_dims(), self.head_down_dims()].into_iter().flatten()
            .map(|(from, to)| from * to).sum();
        v * self.effective_token_embed_dim() + projections + blocks + out + head + self.jl_param_count() + self.ngram_param_count()
            + self.gate_param_count() + self.engram_param_count() + self.dca_param_count()
    }
    /// Weights in the Engram layers (tables, projections, norms, convs).
    pub fn engram_param_count(&self) -> usize {
        let grid = self.ngram.as_ref().and_then(|n| n.grid());
        self.engram.as_ref().map_or(0, |e| {
            e.layers.iter().zip(e.primes()).map(|(&l, ps)| e.layer_param_count(&ps, self.width_at(l), grid.as_ref())).sum()
        })
    }
    /// Weights in the JL maps (frozen unless jl.trainable).
    pub fn jl_param_count(&self) -> usize {
        let residual = self.jl_site(JlSite::Residual).map_or(0, |r| self.embed_dim * r.dim);
        let blocks: usize = (0..self.n_layers).map(|l| {
            let width = self.width_at(l);
            self.jl_covers(JlSite::Attention, l).map_or(0, |k| width / self.attn_heads * k)
                + self.jl_covers(JlSite::Ffn, l).map_or(0, |k| width * k)
        }).sum();
        residual + blocks
    }
    /// Weights in the N-Grammer layers (centroids, bigram tables, projections).
    pub fn ngram_param_count(&self) -> usize {
        self.active_ngram().map_or(0, |n| n.layers.iter().map(|&l| n.param_count(self.width_at(l))).sum())
    }
    /// Per-head width of blocks after a residual JL map, if any.
    fn narrow_head_dim(&self) -> Option<usize> {
        self.jl_site(JlSite::Residual).filter(|r| r.from_layer < self.n_layers).map(|r| r.dim / self.attn_heads)
    }
}
impl<B: FlashAttention> YumonDecBrain<B> {
    /// Logits with any block's MLP replaced by a ReLU network, plus every block's
    /// (MLP input, MLP output) as run. No dropout. `mlps` is indexed by layer.
    pub fn forward_probe(&self, tokens: Tensor<B, 2, Int>, mlps: &[Option<WirMlp<B>>])
        -> (Tensor<B, 3>, Vec<(Tensor<B, 3>, Tensor<B, 3>)>) {
        assert!(self.config.looped.is_none(), "forward_probe traces one application per block; this model is looped");
        assert!(self.config.dca.is_none(), "forward_probe traces one residual stream; this model uses DCA");
        let [_, seq] = tokens.dims();
        let ropes = self.ropes(seq, &tokens.device());
        let mut x = self.embed(tokens.clone());
        let mut trace = Vec::with_capacity(self.blocks.len());
        let mut codes = None;
        for (layer, block) in self.blocks.iter().enumerate() {
            x = self.residual_jl(layer, x);
            x = self.ngram_train(layer, x, None, &mut None, 1.0, &mut codes);
            x = self.engram_train(layer, x, &tokens, &codes);
            let (next, mlp_in, mlp_out) = block.forward_probe(x, ropes.at(layer), self.block_maps(layer),
                mlps.get(layer).and_then(Option::as_ref));
            trace.push((mlp_in, mlp_out));
            x = next;
        }
        x = self.residual_jl(self.blocks.len(), x);
        (self.head(x), trace)
    }

    /// Token embeddings at model width (through `embed_in` when factorized).
    /// The Engram layers, in `config.engram.layers` order.
    pub fn engram_layers(&self) -> &[EngramLayer<B>] { &self.engram }
    fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let x = self.embedding.forward(tokens);
        match &self.embed_in {
            Some(up) => up.forward(x),
            None => x,
        }
    }
    /// Final norm, then the head (or the embedding table when tied).
    fn head(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = self.norm.forward(x);
        if !self.config.tie_embeddings {
            return self.token_head.forward(x);
        }
        tied_logits(self.tied_features(x), self.embedding.weight.val())
    }
    /// Normed hidden states at table width (through `head_down` when factorized).
    fn tied_features(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        match &self.head_down {
            Some(down) => down.forward(x),
            None => x,
        }
    }

    /// Grows a tied table to `vocab` rows. New rows start at the mean of the old rows
    /// plus N(0, `noise`) (a fixed-seed generator), so new tokens begin as an
    /// average token instead of a random direction. Used to add special tokens to a
    /// pretrained decoder: every old id keeps its row.
    pub fn grow_vocab(mut self, vocab: usize, noise: f32, device: &B::Device) -> Self {
        assert!(self.config.tie_embeddings, "grow_vocab needs a tied table (the head is the table)");
        let [old, width] = self.embedding.weight.dims();
        assert!(vocab >= old, "cannot shrink the table");
        if vocab == old { return self; }
        // Detached: on an autodiff backend the new Param must start from untracked tensors.
        let table = self.embedding.weight.val().detach();
        let mean = table.clone().mean_dim(0);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut unit = || {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let extra: Vec<f32> = (0..(vocab - old) * width).map(|_| {
            // Box-Muller
            let (a, b) = (unit().max(1e-12), unit());
            ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32 * noise
        }).collect();
        let noise = Tensor::<B, 2>::from_data(TensorData::new(extra, [vocab - old, width]), device);
        let rows = mean.expand([vocab - old, width]) + noise;
        self.embedding.weight = burn::module::Param::from_tensor(Tensor::cat(vec![table, rows], 0).detach());
        self.config.0.vocab_size = vocab;
        self
    }

    /// Hidden states -> logits over only `rows` of the tied table: [batch, seq, rows.len()].
    /// Column j is token `rows[j]`. Lets a specialist write from a small slice of the
    /// vocabulary while still reading all of it.
    pub fn logits_rows(&self, x_tokens: Tensor<B, 2, Int>, rows: Tensor<B, 1, Int>) -> Tensor<B, 3> {
        assert!(self.config.tie_embeddings, "logits_rows needs a tied table");
        let [_, seq] = x_tokens.dims();
        assert!(seq > 0 && seq <= self.config.max_seq_len);
        let ropes = self.ropes(seq, &x_tokens.device());
        let x = self.dropout.forward(self.embed(x_tokens.clone()));
        let x = self.trunk(x, &x_tokens, &ropes, &mut Pass::Full { mask: None, aux: &mut None, progress: 1.0 });
        self.rows_head(x, rows)
    }
    fn rows_head(&self, x: Tensor<B, 3>, rows: Tensor<B, 1, Int>) -> Tensor<B, 3> {
        let x = self.tied_features(self.norm.forward(x));
        tied_logits(x, self.embedding.weight.val().select(0, rows))
    }

    /// Greedy decoding restricted to `rows`: feeds `prompt` once, then one token per
    /// step through the KV cache, until `stop` or `max_new` tokens. Returns the token ids
    /// written (without `stop`). `rows` must contain `stop`.
    pub fn greedy_rows(&self, prompt: &[u32], rows: &[u32], stop: u32, max_new: usize,
        device: &B::Device) -> Vec<u32> {
        assert!(!prompt.is_empty() && prompt.len() < self.config.max_seq_len);
        let row_ids = Tensor::<B, 1, Int>::from_ints(
            rows.iter().map(|&r| r as i32).collect::<Vec<_>>().as_slice(), device);
        let mut cache = self.new_kv_cache(device);
        let mut input: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut out = Vec::new();
        while out.len() < max_new && cache.len() + input.len() <= self.config.max_seq_len {
            let t = input.len();
            let tokens = Tensor::<B, 2, Int>::from_ints(TensorData::new(input.clone(), [1, t]), device);
            let hidden = self.hidden_cached(tokens, &mut cache);
            let last = hidden.narrow(1, t - 1, 1);
            let logits = self.rows_head(last, row_ids.clone());
            let best = logits.argmax(2).into_data().convert::<i64>().to_vec::<i64>().unwrap()[0] as usize;
            let token = rows[best];
            if token == stop { break; }
            out.push(token);
            input = vec![token as i32];
        }
        out
    }
    /// Like `greedy_rows`, but each token is sampled from the top `top_k` of the softmax at
    /// `temperature` (xorshift generator seeded with `seed`, so a run repeats exactly).
    pub fn sample_rows(&self, prompt: &[u32], rows: &[u32], stop: u32, max_new: usize,
        temperature: f32, top_k: usize, seed: u64, device: &B::Device) -> Vec<u32> {
        assert!(!prompt.is_empty() && prompt.len() < self.config.max_seq_len);
        let row_ids = Tensor::<B, 1, Int>::from_ints(
            rows.iter().map(|&r| r as i32).collect::<Vec<_>>().as_slice(), device);
        let mut cache = self.new_kv_cache(device);
        let mut input: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut out = Vec::new();
        let mut state = seed | 1;
        let mut unit = move || {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let inv_t = 1.0 / temperature.max(1e-4);
        while out.len() < max_new && cache.len() + input.len() <= self.config.max_seq_len {
            let t = input.len();
            let tokens = Tensor::<B, 2, Int>::from_ints(TensorData::new(input.clone(), [1, t]), device);
            let hidden = self.hidden_cached(tokens, &mut cache);
            let last = hidden.narrow(1, t - 1, 1);
            let logits = self.rows_head(last, row_ids.clone());
            let logits: Vec<f32> = logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
            order.truncate(top_k.clamp(1, logits.len()));
            let top = logits[order[0]];
            let weights: Vec<f64> = order.iter().map(|&i| (((logits[i] - top) * inv_t) as f64).exp()).collect();
            let mut pick = unit() * weights.iter().sum::<f64>();
            let mut best = order[0];
            for (&i, w) in order.iter().zip(&weights) {
                if pick < *w { best = i; break; }
                pick -= w;
            }
            let token = rows[best];
            if token == stop { break; }
            out.push(token);
            input = vec![token as i32];
        }
        out
    }
    /// `forward_cached` up to the final residual (before the norm and head).
    fn hidden_cached(&self, tokens: Tensor<B, 2, Int>, cache: &mut KvCache<B>) -> Tensor<B, 3> {
        let [_, t] = tokens.dims();
        assert!(t > 0 && cache.len() + t <= self.config.max_seq_len);
        let ropes = Ropes {
            wide: cache.next_rope(t),
            narrow: cache.next_narrow_rope(t),
            from: self.config.jl_from(JlSite::Residual).unwrap_or(usize::MAX),
        };
        let x = self.embed(tokens.clone());
        self.trunk(x, &tokens, &ropes, &mut Pass::Cached(cache))
    }

    /// The N-Grammer layer before block `layer`, over a whole sequence; adds its
    /// centroid loss to `aux`. `mask` is `[batch, seq]` (1.0 = real token, 0.0 = PAD).
    /// `progress` (0..=1) sets the SOM radius; `codes` gets the layer's cluster ids.
    fn ngram_train(&self, layer: usize, x: Tensor<B, 3>, mask: Option<Tensor<B, 2>>, aux: &mut Option<Tensor<B, 1>>,
        progress: f64, codes: &mut Option<Tensor<B, 3, Int>>) -> Tensor<B, 3> {
        let Some(i) = self.config.ngram_index(layer) else { return x };
        let ng = self.config.active_ngram().unwrap();
        let som = ng.grid().map(|grid| Som { grid, sigma: ng.sigma_at(progress).unwrap() });
        let out = self.ngram[i].forward(x, None, mask, ng.loss_weight, som);
        *aux = Some(match aux.take() { Some(a) => a + out.loss, None => out.loss });
        *codes = Some(out.ids);
        out.x
    }
    /// The N-Grammer layer before block `layer` for cached decoding (one sequence):
    /// the first new token pairs with the last id the previous chunk left.
    fn ngram_cached(&self, layer: usize, x: Tensor<B, 3>, cache: &mut KvCache<B>, codes: &mut Option<Tensor<B, 3, Int>>) -> Tensor<B, 3> {
        let Some(i) = self.config.ngram_index(layer) else { return x };
        let slot = cache.ngram_slot(i);
        let out = self.ngram[i].forward(x, slot.take(), None, 0.0, None);
        *slot = Some(out.last);
        *codes = Some(out.ids);
        out.x
    }

    /// The Engram layer before block `layer`, over whole sequences; `codes` = the
    /// latest N-Grammer layer's cluster ids (for SOM heads).
    fn engram_train(&self, layer: usize, x: Tensor<B, 3>, tokens: &Tensor<B, 2, Int>, codes: &Option<Tensor<B, 3, Int>>) -> Tensor<B, 3> {
        let Some(i) = self.config.engram_index(layer) else { return x };
        self.engram[i].forward(x, tokens.clone(), codes.clone(), None).0
    }
    /// The Engram layer before block `layer` for cached decoding: the new tokens' n-grams
    /// and conv taps reach back into what the previous chunk left.
    fn engram_cached(&self, layer: usize, x: Tensor<B, 3>, tokens: &Tensor<B, 2, Int>, codes: &Option<Tensor<B, 3, Int>>,
        cache: &mut KvCache<B>) -> Tensor<B, 3> {
        let Some(i) = self.config.engram_index(layer) else { return x };
        let slot = cache.engram_slot(i);
        let (x, state) = self.engram[i].forward(x, tokens.clone(), codes.clone(), slot.take());
        *slot = Some(state);
        x
    }

    /// Embeddings -> the residual stream before the final norm: every loop step's
    /// residual JL map, N-Grammer and Engram layers (pass 0), loop injection and block,
    /// with the stream either one sum or a DCA stack. `Pass::Cached` advances the cache.
    fn trunk(&self, x: Tensor<B, 3>, tokens: &Tensor<B, 2, Int>, ropes: &Ropes<B>, pass: &mut Pass<'_, B>) -> Tensor<B, 3> {
        let t = tokens.dims()[1];
        let mut stream = match &self.config.dca {
            Some(d) => Stream::Dca(DcaStack::new(x, d)),
            None => Stream::Plain(x),
        };
        let mut prelude = None;
        let mut codes = None;
        for (i, step) in self.config.loop_steps().into_iter().enumerate() {
            let layer = step.layer;
            if step.pass == 0 {
                if self.config.jl_from(JlSite::Residual) == Some(layer) {
                    stream = stream.map(|x| self.residual_jl(layer, x));
                }
                if self.config.ngram_index(layer).is_some() {
                    stream = stream.map(|x| match &mut *pass {
                        Pass::Full { mask, aux, progress } => self.ngram_train(layer, x, mask.clone(), aux, *progress, &mut codes),
                        Pass::Cached(cache) => self.ngram_cached(layer, x, cache, &mut codes),
                    });
                }
                if self.config.engram_index(layer).is_some() {
                    stream = stream.map(|x| match &mut *pass {
                        Pass::Full { .. } => self.engram_train(layer, x, tokens, &codes),
                        Pass::Cached(cache) => self.engram_cached(layer, x, tokens, &codes, cache),
                    });
                }
            }
            let (block, rope, maps) = (&self.blocks[layer], ropes.at(layer), self.block_maps(layer));
            stream = match stream {
                Stream::Plain(x) => {
                    let x = self.loop_entry(step, x, &mut prelude);
                    Stream::Plain(match &mut *pass {
                        Pass::Full { .. } => block.forward(x, rope, maps),
                        Pass::Cached(cache) => {
                            let (slot, f_slot) = cache.slots(step.slot);
                            block.forward_cached(x, rope, maps, slot, f_slot)
                        }
                    })
                }
                Stream::Dca(mut stack) => {
                    if self.config.looped.as_ref().is_some_and(|c| c.core[0] == layer && step.pass == 0) {
                        stack.pin_prelude();
                    }
                    let (g, g_hat) = stack.stacked();
                    let mix = |j: usize| self.dca[3 * i + j].mix(g.clone(), g_hat.clone());
                    let inputs = [mix(0), mix(1), mix(2)];
                    stack.push(match &mut *pass {
                        Pass::Full { .. } => block.forward_dca(inputs, rope, maps, None),
                        Pass::Cached(cache) => block.forward_dca(inputs, rope, maps, Some(cache.slots(step.slot))),
                    });
                    Stream::Dca(stack)
                }
            };
        }
        let x = match stream {
            Stream::Plain(x) => self.residual_jl(self.blocks.len(), x),
            Stream::Dca(stack) => {
                let (g, g_hat) = stack.stacked();
                self.dca.last().expect("dca mixes").mix(g, g_hat)
            }
        };
        if let Pass::Cached(cache) = pass { cache.advance(t); }
        x
    }

    /// Adds fresh DCA mixes to a model trained without them (b = 1, w ~ 0: it starts as
    /// the plain residual stream, up to the tiny w). Retrofits a base checkpoint.
    pub fn with_dca(mut self, dca: DcaConfig, device: &B::Device) -> Self {
        assert!(self.config.dca.is_none(), "model already has DCA mixes");
        dca.validate(self.config.jl_from(JlSite::Residual).is_some(), self.config.looped.as_ref()).expect("invalid dca config");
        self.config.0.dca = Some(dca);
        self.dca = self.config.0.dca_grns(device);
        self
    }

    /// At the first core block: keeps the prelude output on pass 0, injects it on later passes.
    fn loop_entry(&self, step: LoopStep, x: Tensor<B, 3>, prelude: &mut Option<Tensor<B, 3>>) -> Tensor<B, 3> {
        let Some(c) = &self.config.looped else { return x };
        if step.layer != c.core[0] { return x; }
        if step.pass == 0 {
            if c.passes > 1 && c.inject != looped::LoopInject::None { *prelude = Some(x.clone()); }
            return x;
        }
        match prelude {
            Some(e) => looped::inject(c.inject, x, e.clone()),
            None => x,
        }
    }

    /// The JL map block `layer` applies itself.
    fn block_maps(&self, layer: usize) -> BlockMaps<'_, B> {
        let [residual, attention, _] = self.config.jl_counts();
        let map = |site, offset| self.config.jl_from(site).filter(|&from| layer >= from)
            .map(|from| &self.jl[offset + layer - from]);
        BlockMaps {
            attention: map(JlSite::Attention, residual),
            ffn: map(JlSite::Ffn, residual + attention),
            gate: self.attn_gates.get(layer),
            relu2: self.relu2_mlps.get(layer),
            attn_kind: self.config.attention,
        }
    }
    /// Applies the residual JL map when it sits before block `layer`
    /// (`n_layers` = before the final norm).
    fn residual_jl(&self, layer: usize, x: Tensor<B, 3>) -> Tensor<B, 3> {
        match self.config.jl_from(JlSite::Residual) {
            Some(from) if from == layer => self.jl[0].forward(x),
            _ => x,
        }
    }
    fn ropes(&self, seq: usize, device: &B::Device) -> Ropes<B> {
        Ropes {
            wide: RopeTables::new(seq, self.config.embed_dim / self.config.attn_heads, device),
            narrow: self.config.narrow_head_dim().map(|hd| RopeTables::new(seq, hd, device)),
            from: self.config.jl_from(JlSite::Residual).unwrap_or(usize::MAX),
        }
    }

    /// Block `layer`'s SwiGLU weights (w1, w3, w2), Burn `[in, out]` layout.
    pub fn mlp_weights(&self, layer: usize) -> (Tensor<B, 2>, Tensor<B, 2>, Tensor<B, 2>) {
        assert!(self.config.mlp_kind.is_swiglu(), "mlp_weights reads SwiGLU MLPs; this model uses {:?}", self.config.mlp_kind);
        self.blocks[layer].mlp.swiglu_weights()
    }

    /// Logits [batch, seq, vocab]. Right-padded input only (see module docs).
    pub fn forward(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> { self.forward_aux(tokens).0 }

    /// `forward` plus the N-Grammer centroid loss (zeros without N-Grammer layers),
    /// with the SOM radius of the end of training.
    pub fn forward_aux(&self, tokens: Tensor<B, 2, Int>) -> (Tensor<B, 3>, Tensor<B, 1>) { self.forward_aux_at(tokens, 1.0) }

    /// `forward_aux` at training `progress` (0..=1), which only sets the SOM radius.
    pub fn forward_aux_at(&self, tokens: Tensor<B, 2, Int>, progress: f64) -> (Tensor<B, 3>, Tensor<B, 1>) {
        let device = tokens.device();
        let [_, seq] = tokens.dims();
        assert!(seq > 0 && seq <= self.config.max_seq_len);
        let ropes = self.ropes(seq, &tokens.device());
        let x = self.dropout.forward(self.embed(tokens.clone()));
        let mask = self.config.active_ngram()
            .map(|_| tokens.clone().not_equal_elem(PAD_TOKEN as i32).float());
        let mut aux = None;
        let x = self.trunk(x, &tokens, &ropes, &mut Pass::Full { mask, aux: &mut aux, progress });
        (self.head(x), aux.unwrap_or_else(|| Tensor::zeros([1], &device)))
    }

    /// Logits [1, t, vocab] for `t` new tokens after those already in `cache`.
    pub fn forward_cached(&self, tokens: Tensor<B, 2, Int>, cache: &mut KvCache<B>) -> Tensor<B, 3> {
        let [_, t] = tokens.dims();
        assert!(t > 0 && cache.len() + t <= self.config.max_seq_len);
        let ropes = Ropes {
            wide: cache.next_rope(t),
            narrow: cache.next_narrow_rope(t),
            from: self.config.jl_from(JlSite::Residual).unwrap_or(usize::MAX),
        };
        let x = self.embed(tokens.clone());
        let x = self.trunk(x, &tokens, &ropes, &mut Pass::Cached(cache));
        self.head(x)
    }

    pub fn new_kv_cache(&self, device: &B::Device) -> KvCache<B> {
        let slots = looped::kv_slots(self.config.looped.as_ref(), self.blocks.len());
        let cache = KvCache::new(slots, self.config.max_seq_len,
            self.config.embed_dim / self.config.attn_heads, device);
        match self.config.narrow_head_dim() {
            Some(hd) => cache.with_narrow_rope(RopeTables::new(self.config.max_seq_len, hd, device)),
            None => cache,
        }
    }

    pub fn new_kv_cache_mrope(&self, coords: &[Vec<(f32, f32, f32)>], device: &B::Device) -> KvCache<B> {
        let slots = looped::kv_slots(self.config.looped.as_ref(), self.blocks.len());
        let cache = KvCache::new_mrope(slots, coords,
            self.config.embed_dim / self.config.attn_heads, device);
        match self.config.narrow_head_dim() {
            Some(hd) => cache.with_narrow_rope(RopeTables::new_mrope(coords, hd, device)),
            None => cache,
        }
    }

    pub fn generate_unmasked_parsed(
        &self,
        tokenizer: &TokenizerKind,
        seed_text: &str,
        max_tokens: usize,
        device: &B::Device,
    ) -> GenerationResult {
        let mut cache = self.new_kv_cache(device);
        generate_causal_cached(
            |tokens| self.forward_cached(tokens, &mut cache),
            self.config.training_stage,
            self.config.max_seq_len,
            tokenizer,
            seed_text,
            max_tokens,
            device,
        )
    }

    // ── Checkpoint I/O ────────────────────────────────────────────────────────

    pub fn save(&self, directory: &str, tokenizer: &TokenizerKind, metadata: &DecMetadata) -> Result<()> {
        let dir = std::path::Path::new(directory);
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("metadata.json"), serde_json::to_string_pretty(metadata)?)?;
        match tokenizer {
            TokenizerKind::Bpe(t) => t.save(directory)?,
            TokenizerKind::Char(_) => anyhow::bail!("decoder checkpoints require a BPE tokenizer"),
        }
        let recorder = BinFileRecorder::<FullPrecisionSettings>::new();
        self.clone()
            .save_file(dir.join("model"), &recorder)
            .map_err(|e| anyhow::anyhow!("save_file: {e:?}"))?;
        Ok(())
    }

    pub fn load(directory: &str, device: &B::Device) -> Result<(Self, TokenizerKind, YumonDecBrainConfig)> {
        let dir = std::path::Path::new(directory);
        let metadata: DecMetadata =
            serde_json::from_str(&std::fs::read_to_string(dir.join("metadata.json"))?)?;
        let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load(directory)?);
        let recorder = BinFileRecorder::<FullPrecisionSettings>::new();
        let config = metadata.config();
        let record = load_dec_record(&recorder, dir.join("model"), &config, device)?;
        let model = config.init::<B>(device).load_record(record);
        Ok((model, tokenizer, config))
    }

    pub fn load_from_bytes(
        model_bytes: &[u8],
        tokenizer_bytes: &[u8],
        metadata_json: &str,
        device: &B::Device,
    ) -> Result<(Self, TokenizerKind, YumonDecBrainConfig)> {
        let metadata: DecMetadata = serde_json::from_str(metadata_json)?;
        let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load_from_bytes(tokenizer_bytes)?);
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let config = metadata.config();
        let record = load_dec_record(&recorder, model_bytes.to_vec(), &config, device)?;
        let model = config.init::<B>(device).load_record(record);
        Ok((model, tokenizer, config))
    }

    pub fn load_safetensors(
        directory: impl AsRef<std::path::Path>,
        device: &B::Device,
    ) -> Result<(Self, TokenizerKind, YumonDecBrainConfig)> {
        super::safetensors_loader::load_safetensors(directory.as_ref(), device)
    }
}

// ─── Metadata ─────────────────────────────────────────────────────────────────

#[derive(Debug, Serialize, Deserialize)]
pub struct DecMetadata {
    pub dropout_rate: f64,
    pub vocab_size: usize,
    pub epochs_trained: usize,
    /// Per-token training loss.
    pub final_loss: f32,
    /// Per-token loss on the held-out split, when one was evaluated.
    #[serde(default)]
    pub val_loss: Option<f32>,
    pub batch_size: usize,
    pub training_stage: TrainingStage,
    pub embed_dim: usize,
    pub hidden_units: usize,
    pub n_layers: usize,
    pub attn_heads: usize,
    pub ff_dim: usize,
    pub max_seq_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jl: Option<JlSet>,
    /// Absent in checkpoints from before decoder tying (all untied).
    #[serde(default)]
    pub tie_embeddings: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_embed_dim: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram: Option<NgramConfig>,
    #[serde(default, skip_serializing_if = "AttnGate::is_none")]
    pub gated_attention: AttnGate,
    #[serde(default, skip_serializing_if = "MlpKind::is_swiglu")]
    pub mlp_kind: MlpKind,
    #[serde(default, skip_serializing_if = "AttnKind::is_flash")]
    pub attention: AttnKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engram: Option<EngramConfig>,
    #[serde(default, rename = "loop", skip_serializing_if = "Option::is_none")]
    pub looped: Option<LoopConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dca: Option<DcaConfig>,
}
impl DecMetadata {
    pub fn config(&self) -> YumonDecBrainConfig {
        YumonDecBrainConfig {
            vocab_size: self.vocab_size,
            training_stage: self.training_stage,
            dropout_rate: self.dropout_rate,
            embed_dim: self.embed_dim,
            hidden_units: self.hidden_units,
            n_layers: self.n_layers,
            attn_heads: self.attn_heads,
            ff_dim: self.ff_dim,
            max_seq_len: self.max_seq_len,
            jl: self.jl.clone(),
            tie_embeddings: self.tie_embeddings,
            token_embed_dim: self.token_embed_dim,
            ngram: self.ngram.clone(),
            gated_attention: self.gated_attention,
            mlp_kind: self.mlp_kind,
            attention: self.attention,
            engram: self.engram.clone(),
            looped: self.looped.clone(),
            dca: self.dca.clone(),
        }
    }
}

/// How `trunk` runs: over whole sequences (training and eval; the N-Grammer adds its
/// centroid loss to `aux`, `progress` sets the SOM radius) or cached decoding.
enum Pass<'a, B: Backend> {
    Full { mask: Option<Tensor<B, 2>>, aux: &'a mut Option<Tensor<B, 1>>, progress: f64 },
    Cached(&'a mut KvCache<B>),
}

/// The residual stream: one sum, or DCA's stack of entries.
enum Stream<B: Backend> {
    Plain(Tensor<B, 3>),
    Dca(DcaStack<B>),
}
impl<B: Backend> Stream<B> {
    /// Runs a layer that sits before a block on the plain stream (a DCA stack's sum).
    fn map(self, f: impl FnOnce(Tensor<B, 3>) -> Tensor<B, 3>) -> Self {
        match self {
            Stream::Plain(x) => Stream::Plain(f(x)),
            Stream::Dca(mut stack) => {
                let next = f(stack.sum());
                stack.update(next);
                Stream::Dca(stack)
            }
        }
    }
}

/// RoPE tables for the wide blocks and, after a residual JL map, the narrow ones.
struct Ropes<B: Backend> {
    wide: RopeTables<B>,
    narrow: Option<RopeTables<B>>,
    /// First narrow block.
    from: usize,
}
impl<B: Backend> Ropes<B> {
    fn at(&self, layer: usize) -> &RopeTables<B> {
        if layer >= self.from { self.narrow.as_ref().unwrap_or(&self.wide) } else { &self.wide }
    }
}

// ─── Generation (shared with the MoE decoder) ────────────────────────────────

/// Top-k sampling from BOS + prompt + separator until EOS/PAD, the token
/// budget, or `max_seq_len`, then JSON-repair and field extraction.
/// No KV cache: each step reruns the full prefix (models with learned positions).
pub(crate) fn generate_causal<B: Backend>(
    forward: impl Fn(Tensor<B, 2, Int>) -> Tensor<B, 3>,
    training_stage: TrainingStage,
    max_seq_len: usize,
    tokenizer: &TokenizerKind,
    seed_text: &str,
    max_tokens: usize,
    device: &B::Device,
) -> GenerationResult {
    generate_with(|ids, _| forward(ids_tensor(ids, device)), training_stage, max_seq_len, tokenizer, seed_text, max_tokens)
}

/// `generate_causal` for KV-cached models: `step` gets only the tokens it has
/// not seen (the whole prompt first, then one token) and returns their logits.
pub(crate) fn generate_causal_cached<B: Backend>(
    mut step: impl FnMut(Tensor<B, 2, Int>) -> Tensor<B, 3>,
    training_stage: TrainingStage,
    max_seq_len: usize,
    tokenizer: &TokenizerKind,
    seed_text: &str,
    max_tokens: usize,
    device: &B::Device,
) -> GenerationResult {
    generate_with(|ids, done| step(ids_tensor(&ids[done..], device)), training_stage, max_seq_len, tokenizer, seed_text, max_tokens)
}

fn ids_tensor<B: Backend>(ids: &[usize], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_ints(TensorData::new(ids.iter().map(|&t| t as i32).collect::<Vec<_>>(), [1, ids.len()]), device)
}

/// When set, generation continues the prompt as written: no chat separator is appended.
/// Training sets it for plain-continuation eval stages (pseudo-code, raw code), whose
/// samples never contain a separator.
pub static RAW_CONTINUATION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sampling loop shared by both: `step(ids, done)` returns logits whose last row
/// predicts the token after `ids`; the first `done` ids went to earlier steps.
fn generate_with<B: Backend>(
    mut step: impl FnMut(&[usize], usize) -> Tensor<B, 3>,
    training_stage: TrainingStage,
    max_seq_len: usize,
    tokenizer: &TokenizerKind,
    seed_text: &str,
    max_tokens: usize,
) -> GenerationResult {
    let mut dec_ids: Vec<usize> = vec![BOS_TOKEN];
    if !seed_text.is_empty() {
        dec_ids.extend(tokenizer.encode(seed_text).iter().map(|&t| t as usize));
    }

    let sep_text = if training_stage == TrainingStage::Structured {
        "\n---\n"
    } else {
        crate::brain::samples::language_separator_for(tokenizer)
    };
    if !RAW_CONTINUATION.load(std::sync::atomic::Ordering::Relaxed) {
        let sep_tokens = tokenizer.encode(sep_text);
        dec_ids.extend(sep_tokens.iter().map(|&t| t as usize));
    }

    let prompt_len = dec_ids.len();
    let mut rng = rand::thread_rng();
    let mut done = 0;

    for _ in 0..max_tokens {
        let current_len = dec_ids.len();
        if current_len >= max_seq_len {
            break;
        }

        let token_logits = step(&dec_ids, done);
        done = current_len;

        let rows = token_logits.dims()[1];
        let vocab_size = tokenizer.vocab_size();
        let last_logits = token_logits
            .slice([0..1, rows - 1..rows, 0..vocab_size])
            .reshape([vocab_size]);

        let logits_vec: Vec<f32> = last_logits.to_data().convert::<f32>().to_vec().unwrap();
        let next_token = sample_top_k(&logits_vec, TOP_K, TEMPERATURE, &mut rng);

        if next_token == EOS_TOKEN || next_token == PAD_TOKEN {
            break;
        }
        dec_ids.push(next_token);
    }

    let raw_output = tokenizer.decode(&dec_ids[prompt_len..]);
    let fixed = fix_json_syntax(&raw_output).fixed;

    let extract = |key: &str| -> String {
        fancy_regex::Regex::new(&format!(r#"(?<=\s*"{key}"\s*:\s*)"([^"]*)""#))
            .ok()
            .and_then(|re| re.captures(&fixed).ok().flatten())
            .and_then(|caps| caps.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_default()
    };

    let mut parsed_action = extract("action");
    let mut parsed_reply = extract("reply");
    let mut parsed_emotion = extract("emotion");

    if parsed_action.is_empty() || parsed_action.len() < 3 {
        parsed_action = extract(" action");
        parsed_reply = extract(" reply");
        parsed_emotion = extract(" emotion");
    }

    if parsed_reply.is_empty() || parsed_reply.len() < 4 {
        let parsed: serde_json::Value = serde_json::from_str(&fixed).unwrap_or_else(|_| {
            let extract = |key: &str| -> String {
                regex::Regex::new(&format!(r#""{key}"\s*:\s*"([^"]*)"#))
                    .ok()
                    .and_then(|re| re.captures(&fixed))
                    .and_then(|caps| caps.get(1))
                    .map(|m| m.as_str().to_string())
                    .unwrap_or_default()
            };

            serde_json::json!({
                "action":  extract("action"),
                "emotion": extract("emotion"),
                "reply":   extract("reply"),
            })
        });

        parsed_action = parsed["action"].to_string().trim().to_string();
        parsed_reply = parsed["reply"].to_string().trim().to_string();
        parsed_emotion = parsed["emotion"].to_string().trim().to_string();
    }

    parsed_action = parsed_action.replace("\"", "").trim().to_string();
    parsed_reply = parsed_reply.replace("\"", "").trim().to_string();
    parsed_emotion = parsed_emotion.replace("\"", "").trim().to_string();

    let action = match parsed_action.as_str().trim() {
        "go to destination" => Action::GoToDestination,
        "go home" => Action::GoHome,
        "follow" => Action::Follow,
        "get help" => Action::GetHelp,
        "survey area" => Action::Survey,
        "collect items" => Action::Collect,
        "stack items" => Action::Stack,
        _ => Action::Sit,
    };

    GenerationResult {
        reply: parsed_reply,
        action,
        motion_dir: CardinalDir::None,
        parsed_emotion,
        raw_output,
        fsm_state: 0,
        allowed_count: None,
    }
}

fn sample_top_k(logits: &[f32], k: usize, temperature: f32, rng: &mut impl rand::Rng) -> usize {
    use rand::distributions::WeightedIndex;
    use rand::prelude::*;

    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, l / temperature))
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    indexed.truncate(k);

    let max = indexed[0].1;
    let weights: Vec<f32> = indexed.iter().map(|(_, l)| (l - max).exp()).collect();
    let sum: f32 = weights.iter().sum();
    let probs: Vec<f32> = weights.iter().map(|w| w / sum).collect();

    let dist = WeightedIndex::new(&probs).unwrap();
    indexed[dist.sample(rng)].0
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{
        backend::autodiff::{
            Autodiff,
            checkpoint::strategy::{BalancedCheckpointing, CheckpointStrategy, NoCheckpointing},
        },
        module::AutodiffModule,
        optim::{AdamWConfig, GradientsParams, Optimizer},
        record::BinBytesRecorder,
        tensor::{Distribution, activation::softmax, backend::AutodiffBackend},
    };
    use burn_cubecl::CubeBackend;
    use cubecl::wgpu::WgpuRuntime;

    type Inner = CubeBackend<WgpuRuntime, f32, i32, u32>;
    type Balanced = Autodiff<Inner, BalancedCheckpointing>;
    type Plain = Autodiff<Inner, NoCheckpointing>;

    fn assert_close(actual: Vec<f32>, expected: Vec<f32>, tolerance: f32, what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: length");
        let mut worst = 0.0f32;
        for (a, b) in actual.iter().zip(&expected) {
            assert!(a.is_finite() && b.is_finite(), "{what}: non-finite {a} vs {b}");
            worst = worst.max((a - b).abs() / (1.0 + b.abs()));
        }
        assert!(worst <= tolerance, "{what}: max relative error {worst} > {tolerance}");
    }

    fn naive_causal<B: Backend>(q: Tensor<B, 4>, k: Tensor<B, 4>, v: Tensor<B, 4>) -> Tensor<B, 4> {
        let [_, _, seq, dim] = q.dims();
        // tril_mask marks what to fill: everything above the diagonal, i.e. future keys.
        let future = Tensor::<B, 2, Bool>::tril_mask([seq, seq], 0, &q.device()).unsqueeze::<4>();
        let scores = q.matmul(k.transpose()) / (dim as f64).sqrt();
        // Finite fill: -inf through Burn's softmax gives NaN on this backend.
        softmax(scores.mask_fill(future, -1e9), 3).matmul(v)
    }

    fn values<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
        t.into_data().convert::<f32>().to_vec().unwrap()
    }

    #[test]
    #[ignore = "requires a CUDA GPU with native BF16 support; no profiling"]
    fn cuda_bf16_flash_forward_backward_matches_fp32() {
        use burn::tensor::{DType, FloatDType};
        type AD = crate::brain::train::CudaBf16TrainBackend;
        let device = Default::default();
        for seq in [1, 37, 70] {
            let random = || Tensor::<AD, 4>::random(
                [1, 2, seq, 16], Distribution::Normal(0.0, 0.5), &device,
            );
            let (q, k, v, w) = (random(), random(), random(), random());
            assert_eq!(q.dtype(), DType::BF16);
            let run = |flash: bool| {
                // The FP32 reference uses the same BF16-rounded inputs.
                let dtype = if flash { FloatDType::BF16 } else { FloatDType::F32 };
                let (q, k, v) = (
                    q.clone().cast(dtype).require_grad(),
                    k.clone().cast(dtype).require_grad(),
                    v.clone().cast(dtype).require_grad(),
                );
                let out = if flash {
                    causal_flash_attention(q.clone(), k.clone(), v.clone())
                } else {
                    naive_causal(q.clone(), k.clone(), v.clone())
                };
                let grads = (out.clone() * w.clone().cast(dtype))
                    .cast(FloatDType::F32).sum().backward();
                let dq = q.grad(&grads).unwrap();
                let dk = k.grad(&grads).unwrap();
                let dv = v.grad(&grads).unwrap();
                if flash {
                    for tensor in [&out.clone().inner(), &dq, &dk, &dv] {
                        assert_eq!(tensor.dtype(), DType::BF16);
                    }
                }
                (values(out), values(dq), values(dk), values(dv))
            };
            let (out, dq, dk, dv) = run(true);
            let (reference, rq, rk, rv) = run(false);
            assert_close(out, reference, 0.02, "BF16 output");
            assert_close(dq, rq, 0.03, "BF16 dQ");
            assert_close(dk, rk, 0.03, "BF16 dK");
            assert_close(dv, rv, 0.03, "BF16 dV");
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU with native BF16 support; no profiling"]
    fn cuda_bf16_decoder_optimizer_and_checkpoint() {
        use burn::tensor::{DType, FloatDType};
        type AD = crate::brain::train::CudaBf16TrainBackend;
        let device = Default::default();
        let config = tiny_config();
        let model: YumonDecBrain<AD> = config.init(&device);
        let before = values(model.token_head.weight.val());
        let logits = model.forward(Tensor::from_ints([[1, 4, 5, 6]], &device));
        assert_eq!(logits.dtype(), DType::BF16);
        let loss = logits.cast(FloatDType::F32).square().mean();
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = AdamWConfig::new().init().step(0.01, model, grads);
        assert_eq!(updated.token_head.weight.val().dtype(), DType::BF16);
        assert_ne!(before, values(updated.token_head.weight.val()));
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let bytes = recorder.record(updated.clone().into_record(), ()).unwrap();
        let record = recorder.load(bytes, &device).unwrap();
        let loaded: YumonDecBrain<AD> = config.init(&device).load_record(record);
        assert_eq!(loaded.token_head.weight.val().dtype(), DType::BF16);
        let tokens = || Tensor::from_ints([[1, 4, 5]], &device);
        assert_close(values(updated.valid().forward(tokens())),
            values(loaded.valid().forward(tokens())), 0.0, "BF16 checkpoint");
    }

    /// Kernel vs matmul+softmax reference: output and dQ/dK/dV, including
    /// partial last tiles, multi-tile sequences, single-token sequences and
    /// several head widths (tile rows shrink as dim grows, see block_for_dim).
    fn flash_matches_reference<AD: AutodiffBackend + FlashAttention>() {
        let device = Default::default();
        for [batch, heads, seq, dim] in [
            [2, 2, 1, 32],
            [1, 3, 37, 32],
            [1, 1, 200, 32],
            [2, 2, 130, 64],
            [1, 2, 70, 16],
            [1, 1, 50, 128],
        ] {
            let what = format!("b{batch} h{heads} s{seq} d{dim}");
            let rand = || Tensor::<AD, 4>::random([batch, heads, seq, dim], Distribution::Normal(0.0, 1.0), &device);
            let (q, k, v, w) = (rand(), rand(), rand(), rand());
            let run = |flash: bool| {
                let (q, k, v) = (q.clone().require_grad(), k.clone().require_grad(), v.clone().require_grad());
                let out = if flash {
                    causal_flash_attention(q.clone(), k.clone(), v.clone())
                } else {
                    naive_causal(q.clone(), k.clone(), v.clone())
                };
                // Weighted sum so every output element gets a distinct gradient.
                let grads = (out.clone() * w.clone()).sum().backward();
                (
                    values(out.inner()),
                    values(q.grad(&grads).unwrap()),
                    values(k.grad(&grads).unwrap()),
                    values(v.grad(&grads).unwrap()),
                )
            };
            let (o, dq, dk, dv) = run(true);
            let (o_ref, dq_ref, dk_ref, dv_ref) = run(false);
            assert_close(o, o_ref, 1e-4, &format!("{what} output"));
            assert_close(dq, dq_ref, 1e-3, &format!("{what} dQ"));
            assert_close(dk, dk_ref, 1e-3, &format!("{what} dK"));
            assert_close(dv, dv_ref, 1e-3, &format!("{what} dV"));
        }
    }

    #[test]
    fn flash_matches_reference_balanced_checkpointing() {
        flash_matches_reference::<Balanced>();
    }

    #[test]
    fn flash_matches_reference_no_checkpointing() {
        flash_matches_reference::<Plain>();
    }

    #[test]
    fn flash_inference_backend_matches_reference() {
        let device = Default::default();
        let rand = || Tensor::<Inner, 4>::random([2, 4, 45, 32], Distribution::Normal(0.0, 1.0), &device);
        let (q, k, v) = (rand(), rand(), rand());
        assert_close(
            values(causal_flash_attention(q.clone(), k.clone(), v.clone())),
            values(naive_causal(q, k, v)),
            1e-4,
            "inner backend output",
        );
    }

    #[test]
    fn rope_matches_burn_rotary_encoding() {
        let device = Default::default();
        let (seq, dim) = (40, 32);
        let x = Tensor::<Inner, 4>::random([2, 3, seq, dim], Distribution::Normal(0.0, 1.0), &device);
        let burn_rope = burn::nn::RotaryEncodingConfig::new(seq, dim).init::<Inner>(&device);
        assert_close(
            values(apply_rope(x.clone(), &RopeTables::new(seq, dim, &device))),
            values(burn_rope.forward(x)),
            1e-4,
            "rope",
        );
    }

    fn tiny_config() -> YumonDecBrainConfig {
        YumonDecBrainConfig::new(32, TrainingStage::Language)
            .with_embed_dim(16)
            .with_n_layers(2)
            .with_attn_heads(2)
            .with_ff_dim(32)
            .with_max_seq_len(8)
            .with_dropout_rate(0.0)
    }

    #[test]
    fn decoder_causal_padding_and_optimizer_step() {
        let device = Default::default();
        let model: YumonDecBrain<Balanced> = tiny_config().init(&device);
        let tokens = Tensor::from_ints([[1, 4, 5, 6, 0, 0]], &device);
        let logits = model.forward(tokens);
        assert_eq!(logits.dims(), [1, 6, 32]);
        // Changing later tokens leaves earlier positions alone.
        let changed = model.forward(Tensor::from_ints([[1, 4, 9, 8, 0, 0]], &device));
        assert_close(
            values(logits.clone().slice([0..1, 0..2, 0..32])),
            values(changed.slice([0..1, 0..2, 0..32])),
            1e-5,
            "causal prefix",
        );
        // Right padding doesn't change the real positions.
        let short = model.forward(Tensor::from_ints([[1, 4, 5, 6]], &device));
        assert_close(
            values(logits.clone().slice([0..1, 0..4, 0..32])),
            values(short),
            1e-5,
            "right padding",
        );
        let grads = GradientsParams::from_grads(logits.powf_scalar(2.0).mean().backward(), &model);
        let updated = AdamWConfig::new().init().step(1e-3, model, grads);
        let out = updated.valid().forward(Tensor::from_ints([[1, 2, 3]], &device));
        assert!(values(out).iter().all(|x| x.is_finite()));
    }

    fn grads_of<C: CheckpointStrategy>(
        config: &YumonDecBrainConfig,
        bytes: &[u8],
        tokens: &[i32],
    ) -> (f32, Vec<Vec<f32>>) {
        let device = Default::default();
        let record = BinBytesRecorder::<FullPrecisionSettings>::default()
            .load(bytes.to_vec(), &device)
            .unwrap();
        let model: YumonDecBrain<Autodiff<Inner, C>> = config.init(&device).load_record(record);
        let batch = tokens.len() / config.max_seq_len;
        let tokens = Tensor::<Autodiff<Inner, C>, 2, Int>::from_ints(
            TensorData::new(tokens.to_vec(), [batch, config.max_seq_len]),
            &device,
        );
        let loss = model.forward(tokens).powf_scalar(2.0).mean();
        let grads = loss.backward();
        struct Collect<'a, C: CheckpointStrategy> {
            grads: &'a <Autodiff<Inner, C> as AutodiffBackend>::Gradients,
            out: Vec<Vec<f32>>,
            missing: usize,
        }
        impl<C: CheckpointStrategy> burn::module::ModuleVisitor<Autodiff<Inner, C>> for Collect<'_, C> {
            fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<Autodiff<Inner, C>, D>>) {
                match param.val().grad(self.grads) {
                    Some(g) => self.out.push(values(g)),
                    None => self.missing += 1,
                }
            }
        }
        let mut collect = Collect { grads: &grads, out: vec![], missing: 0 };
        model.visit(&mut collect);
        // Every weight trains except relu2's placeholder SwiGLU (w1, w2, w3 per block).
        let placeholders = if config.mlp_kind.is_swiglu() { 0 } else { 3 * config.n_layers };
        assert_eq!(collect.missing, placeholders, "weights without a gradient");
        (values(loss.inner())[0], collect.out)
    }

    /// Same weights and batch: BalancedCheckpointing recomputes instead of
    /// storing, so loss and every parameter gradient must match NoCheckpointing.
    #[test]
    fn decoder_balanced_checkpointing_matches_plain_gradients() {
        let device = Default::default();
        let config = tiny_config().with_max_seq_len(40).with_embed_dim(64);
        let bytes = BinBytesRecorder::<FullPrecisionSettings>::default()
            .record(config.init::<Inner>(&device).into_record(), ())
            .unwrap();
        let tokens: Vec<i32> = (0..2 * 40).map(|i| 1 + (i * 7 % 31)).collect();

        let (loss_b, grads_b) = grads_of::<BalancedCheckpointing>(&config, &bytes, &tokens);
        let (loss_p, grads_p) = grads_of::<NoCheckpointing>(&config, &bytes, &tokens);
        assert!((loss_b - loss_p).abs() <= 1e-5 * loss_p.abs().max(1.0), "{loss_b} vs {loss_p}");
        assert_eq!(grads_b.len(), grads_p.len());
        for (i, (b, p)) in grads_b.into_iter().zip(grads_p).enumerate() {
            assert_close(b, p, 1e-4, &format!("param {i}"));
        }
    }

    #[test]
    fn decoder_checkpoint_roundtrip() {
        let device = Default::default();
        let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load("yumon_bpe").unwrap());
        let mut config = tiny_config();
        config.vocab_size = tokenizer.vocab_size();
        let model: YumonDecBrain<Inner> = config.init(&device);
        let path = std::env::temp_dir().join(format!("yumon-dec-{}", uuid::Uuid::new_v4()));
        let meta = DecMetadata {
            dropout_rate: config.dropout_rate,
            vocab_size: config.vocab_size,
            epochs_trained: 1,
            final_loss: 1.0,
            val_loss: None,
            batch_size: 1,
            training_stage: config.training_stage,
            embed_dim: config.embed_dim,
            hidden_units: config.hidden_units,
            n_layers: config.n_layers,
            attn_heads: config.attn_heads,
            ff_dim: config.ff_dim,
            max_seq_len: config.max_seq_len,
            jl: None,
            tie_embeddings: false,
            token_embed_dim: None,
            ngram: None,
            gated_attention: AttnGate::None,
            mlp_kind: MlpKind::Swiglu,
            attention: AttnKind::Flash,
            engram: None,
            looped: None,
            dca: None,
        };
        model.save(path.to_str().unwrap(), &tokenizer, &meta).unwrap();
        let (restored, tok, restored_config) =
            YumonDecBrain::<Inner>::load(path.to_str().unwrap(), &device).unwrap();
        assert_eq!(tok.encode("hello"), tokenizer.encode("hello"));
        assert_eq!(restored_config.n_layers, config.n_layers);
        let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5]], &device);
        assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "roundtrip");
        // Only remove the uniquely created test directory after verifying its parent.
        assert_eq!(path.parent(), Some(std::env::temp_dir().as_path()));
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn param_count_matches_module() {
        let device = Default::default();
        let config = tiny_config();
        let model: YumonDecBrain<Inner> = config.init(&device);
        assert_eq!(model.num_params(), config.param_count());
    }

    #[test]
    fn decoder_kv_cache_matches_full_forward() {
        let device = Default::default();
        let model: YumonDecBrain<Inner> = tiny_config().with_max_seq_len(16).init(&device);
        let ids: Vec<i32> = (0..12).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        let full = values(model.forward(tensor(&ids)));
        let config = &model.config;
        let mut cache = KvCache::new(config.n_layers, config.max_seq_len, config.embed_dim / config.attn_heads, &device);
        let mut cached = Vec::new();
        let mut start = 0;
        for n in [4, 1, 1, 3, 1, 2] {
            cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
            start += n;
        }
        assert_close(cached, full, 1e-4, "cached logits");
    }
    fn jl_configs() -> Vec<YumonDecBrainConfig> {
        // tiny_config: width 16, 2 heads (head_dim 8), 2 layers.
        // Stacked: after residual:8 the heads are 4 wide and the MLP input 8.
        ["residual:8@0", "residual:8@1", "residual:8@2", "attention:4", "attention:4@1", "ffn:8", "ffn:8@1+learned", "none",
            "residual:8@0,ffn:4", "residual:8@1,attention:2,ffn:4@1", "attention:4+learned,ffn:8+learned"]
            .iter()
            .map(|spec| tiny_config().with_max_seq_len(16).with_jl(Some(JlSet::parse(spec).unwrap())))
            .collect()
    }

    #[test]
    fn jl_param_count_and_cache() {
        let device = Default::default();
        let ids: Vec<i32> = (0..12).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        for config in jl_configs() {
            let what = config.jl.as_ref().unwrap().tag();
            let model: YumonDecBrain<Inner> = config.init(&device);
            assert_eq!(model.num_params(), config.param_count(), "{what}");
            let full = values(model.forward(tensor(&ids)));
            assert_eq!(full.len(), 12 * 32, "{what}");
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full, 1e-4, &format!("cached logits {what}"));
        }
    }

    /// Frozen maps get no gradient; `+learned` ones and every other weight do.
    #[test]
    fn jl_frozen_unless_trainable() {
        let device = Default::default();
        for config in jl_configs() {
            let jl = config.jl.clone().unwrap();
            let trainable = jl.0.iter().any(|j| j.trainable);
            let model: YumonDecBrain<Balanced> = config.init(&device);
            let grads = model.forward(Tensor::from_ints([[1, 4, 5, 6]], &device)).powf_scalar(2.0).mean().backward();
            for map in &model.jl {
                assert_eq!(map.weight.val().grad(&grads).is_some(), trainable, "{}", jl.tag());
            }
            assert!(model.token_head.weight.val().grad(&grads).is_some());
            // An optimizer step leaves frozen maps alone.
            let before: Vec<Vec<f32>> = model.jl.iter().map(|m| values(m.weight.val().inner())).collect();
            let params = GradientsParams::from_grads(grads, &model);
            let updated = AdamWConfig::new().init().step(1e-2, model, params);
            for (map, old) in updated.jl.iter().zip(before) {
                let changed = values(map.weight.val().inner()) != old;
                assert_eq!(changed, trainable, "{}", jl.tag());
            }
        }
    }

    fn ngram_configs() -> Vec<YumonDecBrainConfig> {
        ["16x2@0", "8x2@0,1", "8x4@1", "16@0"].iter()
            .map(|spec| tiny_config().with_max_seq_len(16).with_ngram(NgramConfig::parse(spec).unwrap()))
            .chain([tiny_config().with_max_seq_len(16).with_jl(JlSet::parse("residual:8@1").ok())
                .with_ngram(NgramConfig::parse("8x2@1").unwrap())])
            .collect()
    }

    /// Param count, cached decoding with the bigram carried across chunks, and the
    /// layer's effect: zero-initialised it is a no-op, with a projection it is not.
    #[test]
    fn ngram_param_count_cache_and_effect() {
        let device = Default::default();
        let ids: Vec<i32> = (0..12).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        for config in ngram_configs() {
            let what = config.ngram.as_ref().unwrap().tag();
            let mut model: YumonDecBrain<Inner> = config.init(&device);
            assert_eq!(model.num_params(), config.param_count(), "{what}");
            let (_, aux) = model.forward_aux(tensor(&ids));
            assert!(values(aux).iter().all(|v| *v > 0.0), "{what}: centroid loss");
            for (i, layer) in model.ngram.iter_mut().enumerate() { layer.randomize_out(10 + i as u64); }
            let full = values(model.forward(tensor(&ids)));
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full, 1e-4, &format!("cached logits {what}"));
        }
    }

    /// With the projection at zero the N-Grammer layer changes nothing.
    #[test]
    fn ngram_starts_as_noop() {
        let device = Default::default();
        let config = tiny_config().with_max_seq_len(16).with_ngram(NgramConfig::parse("8x2@0,1").unwrap());
        let model: YumonDecBrain<Inner> = config.init(&device);
        let mut bare = model.clone();
        bare.config.0.ngram = None;
        bare.ngram.clear();
        let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5, 6, 7]], &device);
        assert_close(values(model.forward(input())), values(bare.forward(input())), 1e-6, "noop");
    }

    /// Centroids train from the aux loss, the bigram table and projection from the LM loss,
    /// and a checkpoint round-trips them.
    #[test]
    fn ngram_gradients_and_roundtrip() {
        let device = Default::default();
        let config = tiny_config().with_max_seq_len(16).with_ngram(NgramConfig::parse("8x2@0,1").unwrap());
        let mut model: YumonDecBrain<Balanced> = config.init(&device);
        for (i, layer) in model.ngram.iter_mut().enumerate() { layer.randomize_out(3 + i as u64); }
        let (logits, aux) = model.forward_aux(Tensor::from_ints([[1, 4, 5, 6, 7, 8]], &device));
        let grads = (logits.powf_scalar(2.0).mean() + aux).backward();
        for layer in &model.ngram {
            assert!(layer.centroids().grad(&grads).is_some(), "centroids get the k-means loss");
            assert!(layer.bigrams_weight().grad(&grads).is_some(), "bigram table gets the LM loss");
        }
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5]], &device);
        let mut inner: YumonDecBrain<Inner> = config.init(&device);
        for (i, layer) in inner.ngram.iter_mut().enumerate() { layer.randomize_out(5 + i as u64); }
        let bytes = recorder.record(inner.clone().into_record(), ()).unwrap();
        let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
        let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
        assert_close(values(inner.forward(input())), values(restored.forward(input())), 1e-6, "ngram roundtrip");
        // A checkpoint with factorized embeddings from before N-Grammer layers still loads.
        let config = tiny_config().with_max_seq_len(16).with_tie_embeddings(true).with_token_embed_dim(Some(24));
        let model: YumonDecBrain<Inner> = config.init(&device);
        let old = ProjDecBrain {
            config: model.config.clone(), embedding: model.embedding.clone(), blocks: model.blocks.clone(),
            norm: model.norm.clone(), dropout: model.dropout.clone(), token_head: model.token_head.clone(),
            jl: Vec::new(), embed_in: model.embed_in.clone(), head_down: model.head_down.clone(),
        };
        let bytes = recorder.record(old.into_record(), ()).unwrap();
        let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
        let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
        assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "pre-ngram load");
    }

    /// Padding tokens are excluded from the N-Grammer centroid loss and its denominator,
    /// so heavily padded batches neither pull centroids toward PAD nor dilute gradients.
    #[test]
    fn ngram_centroid_loss_ignores_padding() {
        let device = Default::default();
        let config = tiny_config().with_max_seq_len(32).with_dropout_rate(0.0)
            .with_ngram(NgramConfig::parse("8x2@0").unwrap());
        let model: YumonDecBrain<Balanced> = config.init(&device);
        let real = Tensor::<Balanced, 2, Int>::from_ints([[1, 4, 5, 6]], &device);
        let pad = PAD_TOKEN as i32;
        let mut padded_ids = vec![1, 4, 5, 6];
        padded_ids.resize(20, pad);
        let padded = Tensor::<Balanced, 2, Int>::from_ints(TensorData::new(padded_ids, [1, 20]), &device);

        let (_, aux_real) = model.forward_aux(real);
        let (_, aux_padded) = model.forward_aux(padded);
        assert_close(values(aux_padded.clone()), values(aux_real.clone()), 1e-6, "padded centroid loss");

        let g_real = model.ngram[0].centroids().grad(&aux_real.backward()).unwrap();
        let g_padded = model.ngram[0].centroids().grad(&aux_padded.backward()).unwrap();
        assert_close(values(g_padded), values(g_real), 1e-6, "padded centroid grad");

        let all_pad = Tensor::<Balanced, 2, Int>::full([1, 8], pad, &device);
        let (_, aux_empty) = model.forward_aux(all_pad);
        assert_close(values(aux_empty), vec![0.0], 1e-6, "all-pad centroid loss");
    }

    fn engram_configs() -> Vec<YumonDecBrainConfig> {
        let small = |spec: &str| {
            let mut e = EngramConfig::parse(spec).unwrap().unwrap();
            e.table_rows = 37;
            e.kernel = 3;
            e
        };
        let base = || tiny_config().with_max_seq_len(16);
        vec![
            base().with_engram(Some(small("3x2x4@1"))),
            base().with_engram(Some(small("2x3x4@0,1"))),
            // Both memories: N-Grammer before block 0, Engram before blocks 0 and 1,
            // after a residual JL map, with gates and a tied, factorized table.
            base().with_ngram(NgramConfig::parse("8x2@0").unwrap()).with_engram(Some(small("4x2x4@0,1")))
                .with_jl(JlSet::parse("residual:8@1").ok()).with_gated_attention(AttnGate::Elementwise)
                .with_tie_embeddings(true).with_token_embed_dim(Some(24)),
            // SOM heads over a 4 x 2 torus: one hashed (order 3, 9^3 > 37 rows), one dense
            // (order 2 over 2 blocks, 9 rows); codes from the N-Grammer at the same block,
            // then from an earlier one.
            base().with_ngram(Some(som_ngram("8x2@1"))).with_engram(Some(som_engram(small("3x2x4@1")))),
            base().with_ngram(Some(som_ngram("8x2@0"))).with_engram(Some(som_engram(small("2x2x4@0,1")))),
        ]
    }
    fn som_ngram(spec: &str) -> NgramConfig {
        let mut n = NgramConfig::parse(spec).unwrap().unwrap();
        n.torus = Some([4, 2]);
        n
    }
    fn som_engram(mut e: EngramConfig) -> EngramConfig {
        e.som = vec![crate::brain::engram::SomKey { order: 3, coarsen: 1 }, crate::brain::engram::SomKey { order: 2, coarsen: 2 }];
        e
    }

    /// Engram SOM keys: n-grams whose ids fall in the same coarse blocks share a row,
    /// the first positions read the "before the sequence" cell, and a cached chunk
    /// continues the history of the previous one.
    #[test]
    fn engram_som_keys() {
        use crate::brain::engram::SomKey;
        let device = Default::default();
        let mut e = EngramConfig::parse("2x1x2@0").unwrap().unwrap();
        e.table_rows = 100;
        e.som = vec![SomKey { order: 2, coarsen: 2 }];
        let grid = crate::brain::ngrammer::SomGrid { heads: 1, rows: 4, cols: 4 };
        let layer = EngramLayer::<Inner>::new(&e, 8, 8192, 0, Some(grid), &device);
        let base = e.primes()[0].iter().sum::<usize>() as i32;
        // 2 x 2 blocks of a 4 x 4 torus: ids 0, 1, 4, 5 are block 0; 2, 3, 6, 7 block 1.
        let codes = |ids: &[i32]| Tensor::<Inner, 3, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len(), 1]), &device);
        let bos = Tensor::<Inner, 3, Int>::full([1, 1, 1], 16, &device);
        let rows = |ids: &[i32], prev: Tensor<Inner, 3, Int>| -> Vec<i32> {
            layer.som_ids(codes(ids), prev).into_data().convert::<i32>().to_vec().unwrap()
        };
        let a = rows(&[0, 2, 6], bos.clone());
        let b = rows(&[5, 3, 7], bos.clone());
        assert_eq!(a, b, "same blocks, same rows");
        // key = cell[t] + 5 cell[t-1]; before the sequence is cell 4.
        assert_eq!(a, vec![base + 20, base + 1, base + 6]);
        let c = rows(&[0, 8, 6], bos);
        assert_ne!(a[1], c[1], "a different block gets another row");
        assert_eq!(rows(&[6], codes(&[2])), vec![a[2]], "history from the previous chunk");
        assert_eq!(e.som_sizes(&grid), vec![25]);
    }

    /// Param count, the zero-init no-op, cached decoding with n-grams and conv taps
    /// carried across chunks, and a checkpoint roundtrip.
    #[test]
    fn engram_param_count_noop_cache_and_roundtrip() {
        let device = Default::default();
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let ids: Vec<i32> = (0..14).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        for config in engram_configs() {
            let what = config.engram.as_ref().unwrap().tag();
            let mut model: YumonDecBrain<Inner> = config.init(&device);
            assert_eq!(model.num_params(), config.param_count(), "{what}");
            let mut bare = model.clone();
            bare.config.0.engram = None;
            bare.engram.clear();
            assert_close(values(model.forward(tensor(&ids))), values(bare.forward(tensor(&ids))), 1e-6, &format!("noop {what}"));
            for (i, layer) in model.engram.iter_mut().enumerate() { layer.randomize_value(20 + i as u64); }
            let full = values(model.forward(tensor(&ids)));
            assert!(full.iter().zip(values(bare.forward(tensor(&ids)))).any(|(a, b)| (a - b).abs() > 1e-4), "{what}: no effect");
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full.clone(), 1e-4, &format!("cached logits {what}"));
            let bytes = recorder.record(model.clone().into_record(), ()).unwrap();
            let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
            let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
            assert_close(values(restored.forward(tensor(&ids))), full, 1e-6, &format!("engram roundtrip {what}"));
        }
    }

    /// DCA with zero scores is the plain residual model (looped, prelude entry at b = 0,
    /// N-Grammer and Engram before blocks, gates, tied factorized head); with perturbed
    /// mixes it differs, cached decoding matches the full forward, the record round-trips,
    /// the parameter count matches, and b and w get gradients. Metadata keeps `dca`.
    #[test]
    fn dca_parity_cache_record_and_grads() {
        let device = Default::default();
        let ids: Vec<i32> = (0..14).map(|i| 4 + (i * 7) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        let small_engram = || { let mut e = EngramConfig::parse("3x2x4@1").unwrap().unwrap(); e.table_rows = 37; e.kernel = 3; e };
        let base = || tiny_config().with_max_seq_len(16).with_n_layers(5);
        let configs = vec![
            (base(), "2"),
            (base().with_looped(LoopConfig::parse("3x1-3:none").unwrap()), "2+prelude"),
            (base().with_ngram(NgramConfig::parse("8x2@0").unwrap()).with_engram(Some(small_engram()))
                .with_gated_attention(AttnGate::Elementwise).with_mlp_kind(MlpKind::Relu2)
                .with_tie_embeddings(true).with_token_embed_dim(Some(24))
                .with_looped(LoopConfig::parse("2x1-3:none").unwrap()), "1+prelude+raw"),
        ];
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        for (config, spec) in configs {
            let dca = DcaConfig::parse(spec).unwrap().unwrap();
            let mut plain: YumonDecBrain<Inner> = config.init(&device);
            for (i, layer) in plain.engram.iter_mut().enumerate() { layer.randomize_value(30 + i as u64); }
            let full_plain = values(plain.forward(tensor(&ids)));

            let mut model = plain.clone().with_dca(dca.clone(), &device);
            let with = model.config.0.clone();
            assert_eq!(model.dca.len(), 3 * with.loop_steps().len() + 1, "{spec}");
            assert_eq!(model.num_params(), with.param_count(), "{spec}: param count");
            let mut zeroed = model.clone();
            zeroed.dca.iter_mut().for_each(|g| g.zero_score());
            assert_close(values(zeroed.forward(tensor(&ids))), full_plain.clone(), 1e-5, &format!("{spec}: zero-score DCA = plain"));
            assert_close(values(model.forward(tensor(&ids))), full_plain.clone(), 1e-2, &format!("{spec}: fresh DCA ~ plain"));

            model.dca.iter_mut().for_each(|g| g.perturb(0.3));
            let full = values(model.forward(tensor(&ids)));
            assert!(full.iter().zip(&full_plain).any(|(a, b)| (a - b).abs() > 1e-3), "{spec}: perturbed mixes have no effect");
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full.clone(), 1e-4, &format!("{spec}: cached logits"));

            let bytes = recorder.record(model.clone().into_record(), ()).unwrap();
            let record = load_dec_record(&recorder, bytes, &with, &device).unwrap();
            let restored: YumonDecBrain<Inner> = with.init(&device).load_record(record);
            assert_close(values(restored.forward(tensor(&ids))), full, 1e-6, &format!("{spec}: record roundtrip"));
        }

        let config = base().with_dca(DcaConfig::parse("2").ok().flatten());
        let model: YumonDecBrain<Balanced> = config.init(&device);
        let logits = model.forward(Tensor::from_ints([[1, 4, 5, 6, 7, 8]], &device));
        let grads = logits.powf_scalar(2.0).mean().backward();
        for g in &model.dca {
            assert!(g.b.grad(&grads).is_some() && g.w.grad(&grads).is_some(), "every mix gets a gradient");
        }
        assert!(std::panic::catch_unwind(|| base().with_looped(LoopConfig::parse("2x1-2").unwrap())
            .with_dca(DcaConfig::parse("2").ok().flatten()).init::<Inner>(&Default::default())).is_err(), "dca with loop injection");

        let mut meta: serde_json::Value = serde_json::from_str(r#"{"dropout_rate":0.0,"vocab_size":32,"epochs_trained":0,
            "final_loss":0.0,"batch_size":1,"training_stage":"Language","embed_dim":16,"hidden_units":256,"n_layers":5,
            "attn_heads":2,"ff_dim":32,"max_seq_len":16}"#).unwrap();
        meta["dca"] = serde_json::json!({ "k": 2 });
        let meta: DecMetadata = serde_json::from_value(meta).unwrap();
        assert_eq!(meta.config().dca, DcaConfig::parse("2").unwrap());
        assert!(serde_json::to_string(&meta).unwrap().contains(r#""dca":{"k":2,"prelude":false,"score_norm":true}"#));
    }

    /// One pass is the plain model; a whole-stack loop with no injection is the plain
    /// model with its blocks repeated; looped cached decoding matches the full forward
    /// (each inject mode, with N-Grammer, Engram and a residual JL map before the core);
    /// no new weights; gradients flow through BalancedCheckpointing; metadata keeps `loop`.
    #[test]
    fn looped_core_schedule_cache_and_metadata() {
        let device = Default::default();
        let ids: Vec<i32> = (0..14).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        let base = || tiny_config().with_max_seq_len(16).with_n_layers(4);
        let spec = |s: &str| LoopConfig::parse(s).unwrap();

        let plain: YumonDecBrain<Inner> = base().init(&device);
        let mut one = plain.clone();
        one.config.0.looped = spec("1x1-2");
        assert_eq!(values(one.forward(tensor(&ids))), values(plain.forward(tensor(&ids))), "one pass");
        let mut twice = plain.clone();
        twice.config.0.looped = spec("2x1-2");
        assert!(values(twice.forward(tensor(&ids))).iter().zip(values(plain.forward(tensor(&ids))))
            .any(|(a, b)| (a - b).abs() > 1e-4), "second pass has no effect");

        let mut looped = plain.clone();
        looped.config.0.looped = spec("2x0-3:none");
        let mut unrolled = plain.clone();
        unrolled.config.0.n_layers = 8;
        unrolled.blocks = plain.blocks.iter().chain(&plain.blocks).cloned().collect();
        assert_close(values(looped.forward(tensor(&ids))), values(unrolled.forward(tensor(&ids))), 1e-6, "whole-stack loop = repeated blocks");

        let small_engram = || { let mut e = EngramConfig::parse("3x2x4@2").unwrap().unwrap(); e.table_rows = 37; e.kernel = 3; e };
        let configs = vec![
            base().with_looped(spec("2x1-2")),
            base().with_looped(spec("3x1-3:add")),
            base().with_looped(spec("2x0-1:none")),
            base().with_ngram(NgramConfig::parse("8x2@0,3").unwrap()).with_engram(Some(small_engram()))
                .with_jl(JlSet::parse("residual:8@2").ok()).with_gated_attention(AttnGate::Elementwise)
                .with_tie_embeddings(true).with_token_embed_dim(Some(24)).with_looped(spec("2x2-2")),
        ];
        for config in configs {
            let what = config.looped.as_ref().unwrap().tag();
            let mut model: YumonDecBrain<Inner> = config.init(&device);
            for (i, layer) in model.engram.iter_mut().enumerate() { layer.randomize_value(20 + i as u64); }
            let mut flat = config.clone();
            flat.looped = None;
            assert_eq!(config.param_count(), flat.param_count(), "{what}: loop adds weights");
            assert_eq!(model.num_params(), config.param_count(), "{what}");
            let full = values(model.forward(tensor(&ids)));
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full, 1e-4, &format!("cached logits {what}"));
        }
        assert!(std::panic::catch_unwind(|| base().with_ngram(NgramConfig::parse("8x2@2").unwrap())
            .with_looped(spec("2x1-3")).init::<Inner>(&Default::default())).is_err(), "ngram inside the core");

        let config = base().with_looped(spec("2x1-2"));
        let model: YumonDecBrain<Balanced> = config.init(&device);
        let logits = model.forward(Tensor::from_ints([[1, 4, 5, 6, 7, 8]], &device));
        let grads = logits.powf_scalar(2.0).mean().backward();
        for block in &model.blocks {
            assert!(block.q.weight.grad(&grads).is_some(), "every block gets a gradient");
        }

        let mut meta: serde_json::Value = serde_json::from_str(r#"{"dropout_rate":0.0,"vocab_size":32,"epochs_trained":0,
            "final_loss":0.0,"batch_size":1,"training_stage":"Language","embed_dim":16,"hidden_units":256,"n_layers":4,
            "attn_heads":2,"ff_dim":32,"max_seq_len":16}"#).unwrap();
        meta["loop"] = serde_json::json!({ "core": [1, 2], "passes": 2 });
        let meta: DecMetadata = serde_json::from_value(meta).unwrap();
        assert_eq!(meta.config().looped, spec("2x1-2"));
        assert!(serde_json::to_string(&meta).unwrap().contains(r#""loop":{"core":[1,2],"passes":2,"inject":"add_norm"}"#));
    }

    /// Row ids stay inside each head's table, the hash depends only on the last
    /// max_ngram tokens, and a changed token moves only the n-grams that contain it.
    #[test]
    fn engram_hash_ids() {
        let device = Default::default();
        let mut e = EngramConfig::parse("3x4x2@0").unwrap().unwrap();
        e.table_rows = 101;
        let layer = EngramLayer::<Inner>::new(&e, 8, 8192, 0, None, &device);
        let primes = &e.primes()[0];
        let toks = |v: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(v.to_vec(), [1, v.len()]), &device);
        let ids_of = |v: &[i32]| -> Vec<i64> {
            layer.hash_ids(toks(v), toks(&[0, 0])).into_data().convert::<i64>().to_vec::<i64>().unwrap()
        };
        let seq = [8191, 17, 4000, 5, 9, 8000];
        let a = ids_of(&seq);
        // Exact i64 reference of the demo's hash.
        let m = layer.multipliers();
        let padded: Vec<i64> = [0, 0].iter().chain(&seq).map(|&t| t as i64).collect();
        let mut expected = Vec::new();
        for t in 0..6 {
            let mut offset = 0;
            for (j, &p) in primes.iter().enumerate() {
                let order = 2 + j / 4;
                let mix = (0..order).fold(0i64, |acc, k| acc ^ padded[t + 2 - k] * m[k] as i64);
                expected.push(offset + mix % p as i64);
                offset += p as i64;
            }
        }
        assert_eq!(a, expected, "hash ids vs i64 reference");
        let mut offset = 0i64;
        for (j, &p) in primes.iter().enumerate() {
            for t in 0..6 { assert!((offset..offset + p as i64).contains(&a[t * 8 + j]), "head {j}"); }
            offset += p as i64;
        }
        // Change token 2: order-2 heads move at t = 2, 3; order-3 heads at t = 2, 3, 4.
        let b = ids_of(&[8191, 17, 4001, 5, 9, 8000]);
        for t in 0..6 {
            for j in 0..8 {
                let order = 2 + j / 4;
                let touched = t >= 2 && t < 2 + order;
                assert_eq!(a[t * 8 + j] != b[t * 8 + j], touched, "t {t} head {j}");
            }
        }
    }

    /// The table, key projection and conv get the LM gradient once the value
    /// projection is non-zero, and a relu2 record from before Engram loads.
    #[test]
    fn engram_gradients_and_pre_engram_load() {
        let device = Default::default();
        let mut e = EngramConfig::parse("3x2x4@0,1").unwrap().unwrap();
        e.table_rows = 37;
        let config = tiny_config().with_max_seq_len(16).with_engram(Some(e));
        let mut model: YumonDecBrain<Balanced> = config.init(&device);
        for (i, layer) in model.engram.iter_mut().enumerate() { layer.randomize_value(3 + i as u64); }
        let logits = model.forward(Tensor::from_ints([[1, 4, 5, 6, 7, 8]], &device));
        let grads = logits.powf_scalar(2.0).mean().backward();
        for layer in &model.engram {
            assert!(layer.table_weight().grad(&grads).is_some(), "table");
            assert!(layer.key_weight().grad(&grads).is_some(), "key projection (gate)");
            assert!(layer.conv_weight().grad(&grads).is_some(), "conv");
        }

        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let config = tiny_config().with_max_seq_len(16).with_mlp_kind(MlpKind::Relu2);
        let model: YumonDecBrain<Inner> = config.init(&device);
        let old = Relu2DecBrain {
            config: model.config.clone(), embedding: model.embedding.clone(), blocks: model.blocks.clone(),
            norm: model.norm.clone(), dropout: model.dropout.clone(), token_head: model.token_head.clone(),
            jl: Vec::new(), embed_in: None, head_down: None, ngram: Vec::new(), attn_gates: Vec::new(),
            relu2_mlps: model.relu2_mlps.clone(),
        };
        let bytes = recorder.record(old.into_record(), ()).unwrap();
        let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
        let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
        let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5]], &device);
        assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "pre-engram relu2 load");
    }

    fn gate_configs() -> Vec<YumonDecBrainConfig> {
        let base = || tiny_config().with_max_seq_len(16);
        vec![
            base().with_gated_attention(AttnGate::Headwise),
            base().with_gated_attention(AttnGate::Elementwise),
            // Elementwise gates match the attention JL width (heads x 4).
            base().with_gated_attention(AttnGate::Elementwise).with_jl(JlSet::parse("attention:4").ok()),
            // Narrow blocks after a residual map, with an N-Grammer layer and a tied, factorized table.
            base().with_gated_attention(AttnGate::Elementwise).with_jl(JlSet::parse("residual:8@1,ffn:4").ok())
                .with_ngram(NgramConfig::parse("8x2@0").unwrap()).with_tie_embeddings(true).with_token_embed_dim(Some(24)),
        ]
    }

    #[test]
    fn gated_attention_param_count_and_cache() {
        let device = Default::default();
        let ids: Vec<i32> = (0..12).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        for config in gate_configs() {
            let what = format!("{:?} {:?}", config.gated_attention, config.jl.as_ref().map(|j| j.tag()));
            let model: YumonDecBrain<Inner> = config.init(&device);
            assert_eq!(model.attn_gates.len(), config.n_layers, "{what}");
            assert_eq!(model.num_params(), config.param_count(), "{what}");
            let full = values(model.forward(tensor(&ids)));
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full, 1e-4, &format!("cached logits {what}"));
        }
    }

    /// Zero gate weights give sigmoid(0) = 1/2 everywhere: the same logits as an
    /// ungated model whose output projections are halved.
    #[test]
    fn gated_attention_zero_gate_halves_attention() {
        let device = Default::default();
        for gate in [AttnGate::Headwise, AttnGate::Elementwise] {
            let mut model: YumonDecBrain<Inner> = tiny_config().with_gated_attention(gate).init(&device);
            for g in &mut model.attn_gates {
                g.weight = burn::module::Param::from_tensor(g.weight.val().zeros_like());
            }
            let mut bare = model.clone();
            bare.config.0.gated_attention = AttnGate::None;
            bare.attn_gates.clear();
            for block in &mut bare.blocks {
                block.o.weight = burn::module::Param::from_tensor(block.o.weight.val() * 0.5);
            }
            let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5, 6, 7]], &device);
            assert_close(values(model.forward(input())), values(bare.forward(input())), 1e-5, &format!("{gate:?}"));
        }
    }

    /// Gates train, BalancedCheckpointing matches plain gradients with gates on, a
    /// gated checkpoint round-trips, and an N-Grammer record from before gates loads.
    #[test]
    fn gated_attention_gradients_and_roundtrip() {
        let device = Default::default();
        let config = tiny_config().with_max_seq_len(40).with_embed_dim(64).with_gated_attention(AttnGate::Elementwise);
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let bytes = recorder.record(config.init::<Inner>(&device).into_record(), ()).unwrap();
        let tokens: Vec<i32> = (0..2 * 40).map(|i| 1 + (i * 7 % 31)).collect();
        // grads_of asserts every weight, gates included, gets a gradient.
        let (loss_b, grads_b) = grads_of::<BalancedCheckpointing>(&config, &bytes, &tokens);
        let (loss_p, grads_p) = grads_of::<NoCheckpointing>(&config, &bytes, &tokens);
        assert!((loss_b - loss_p).abs() <= 1e-5 * loss_p.abs().max(1.0), "{loss_b} vs {loss_p}");
        for (i, (b, p)) in grads_b.into_iter().zip(grads_p).enumerate() {
            assert_close(b, p, 1e-4, &format!("param {i}"));
        }

        let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5]], &device);
        for config in gate_configs() {
            let model: YumonDecBrain<Inner> = config.init(&device);
            let bytes = recorder.record(model.clone().into_record(), ()).unwrap();
            let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
            let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
            assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "gated roundtrip");
        }

        let config = tiny_config().with_max_seq_len(16).with_ngram(NgramConfig::parse("8x2@0").unwrap());
        let mut model: YumonDecBrain<Inner> = config.init(&device);
        for layer in &mut model.ngram { layer.randomize_out(7); }
        let old = NgramDecBrain {
            config: model.config.clone(), embedding: model.embedding.clone(), blocks: model.blocks.clone(),
            norm: model.norm.clone(), dropout: model.dropout.clone(), token_head: model.token_head.clone(),
            jl: Vec::new(), embed_in: None, head_down: None, ngram: model.ngram.clone(),
        };
        let bytes = recorder.record(old.into_record(), ()).unwrap();
        let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
        let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
        assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "pre-gate ngram load");
    }

    fn relu2_configs() -> Vec<YumonDecBrainConfig> {
        let base = || tiny_config().with_max_seq_len(16).with_mlp_kind(MlpKind::Relu2);
        vec![
            base(),
            // FFN JL input after a residual map, gates, an N-Grammer layer and a tied, factorized table.
            base().with_gated_attention(AttnGate::Elementwise).with_jl(JlSet::parse("residual:8@1,ffn:4").ok())
                .with_ngram(NgramConfig::parse("8x2@0").unwrap()).with_tie_embeddings(true).with_token_embed_dim(Some(24)),
        ]
    }

    #[test]
    fn relu2_mlp_param_count_cache_and_roundtrip() {
        let device = Default::default();
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let ids: Vec<i32> = (0..12).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        for config in relu2_configs() {
            let what = format!("{:?}", config.jl.as_ref().map(|j| j.tag()));
            let model: YumonDecBrain<Inner> = config.init(&device);
            assert_eq!(model.relu2_mlps.len(), config.n_layers, "{what}");
            assert_eq!(model.num_params(), config.param_count(), "{what}");
            let full = values(model.forward(tensor(&ids)));
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full.clone(), 1e-4, &format!("cached logits {what}"));
            let bytes = recorder.record(model.clone().into_record(), ()).unwrap();
            let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
            let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
            assert_close(values(restored.forward(tensor(&ids))), full, 1e-6, &format!("relu2 roundtrip {what}"));
        }
        // Same widths: relu2 drops one mlp_in x ff projection per block (plus the placeholder).
        let swiglu = tiny_config();
        let relu2 = tiny_config().with_mlp_kind(MlpKind::Relu2);
        let w = swiglu.block_widths(0);
        assert_eq!(swiglu.param_count() - relu2.param_count(),
            swiglu.n_layers * (w.mlp_in * w.ff - 2 * w.mlp_in - w.width));
    }

    /// The relu2 MLP is w2(relu(w1 x)^2), BalancedCheckpointing matches plain
    /// gradients, and a gated record from before relu2 loads.
    #[test]
    fn relu2_mlp_forward_gradients_and_pre_relu2_load() {
        let device = Default::default();
        let mlp = Relu2Mlp::<Inner>::new(3, 5, 4, 0.5, &device);
        let x = Tensor::<Inner, 3>::from_floats([[[0.3, -1.2, 0.8], [1.0, 0.5, -0.4]]], &device);
        let z = x.clone().reshape([2, 3]).matmul(mlp.w1.weight.val());
        let h = z.clone().clamp_min(0.0) * z.clamp_min(0.0);
        let expected = values(h.matmul(mlp.w2.weight.val()));
        assert_close(values(mlp.forward(x)), expected, 1e-6, "relu2 forward");

        let config = tiny_config().with_max_seq_len(40).with_embed_dim(64).with_mlp_kind(MlpKind::Relu2);
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let bytes = recorder.record(config.init::<Inner>(&device).into_record(), ()).unwrap();
        let tokens: Vec<i32> = (0..2 * 40).map(|i| 1 + (i * 7 % 31)).collect();
        let (loss_b, grads_b) = grads_of::<BalancedCheckpointing>(&config, &bytes, &tokens);
        let (loss_p, grads_p) = grads_of::<NoCheckpointing>(&config, &bytes, &tokens);
        assert!((loss_b - loss_p).abs() <= 1e-5 * loss_p.abs().max(1.0), "{loss_b} vs {loss_p}");
        for (i, (b, p)) in grads_b.into_iter().zip(grads_p).enumerate() {
            assert_close(b, p, 1e-4, &format!("param {i}"));
        }

        let config = tiny_config().with_max_seq_len(16).with_gated_attention(AttnGate::Elementwise);
        let model: YumonDecBrain<Inner> = config.init(&device);
        let old = GatedDecBrain {
            config: model.config.clone(), embedding: model.embedding.clone(), blocks: model.blocks.clone(),
            norm: model.norm.clone(), dropout: model.dropout.clone(), token_head: model.token_head.clone(),
            jl: Vec::new(), embed_in: None, head_down: None, ngram: Vec::new(), attn_gates: model.attn_gates.clone(),
        };
        let bytes = recorder.record(old.into_record(), ()).unwrap();
        let record = load_dec_record(&recorder, bytes, &config, &device).unwrap();
        let restored: YumonDecBrain<Inner> = config.init(&device).load_record(record);
        let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5]], &device);
        assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "pre-relu2 gated load");
    }

    /// The Portal's embedded white-dwarf checkpoint (N-Grammer, before gates) still
    /// loads and decodes. Skipped when assets/portal_model is not present.
    #[test]
    fn portal_model_loads() {
        let dir = "assets/portal_model";
        if !std::path::Path::new(dir).join("model.bin").exists() { return; }
        let device = Default::default();
        let (model, tokenizer, config) = YumonDecBrain::<Inner>::load(dir, &device).unwrap();
        assert!(config.ngram.is_some() && config.gated_attention.is_none());
        let ids: Vec<i32> = tokenizer.encode("fn main() {\n    let x = 1;").into_iter().map(|t| t as i32).collect();
        let logits = values(model.forward(Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.clone(), [1, ids.len()]), &device)));
        assert!(logits.iter().all(|x| x.is_finite()));
        let out = model.generate_unmasked_parsed(&tokenizer, "Human: hello\nYumon:", 24, &device);
        println!("portal model: {:?}", out);
    }

    /// Records saved before the JL field existed still load (no maps).
    #[test]
    fn decoder_loads_pre_jl_records() {
        let device = Default::default();
        let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load("yumon_bpe").unwrap());
        let mut config = tiny_config();
        config.vocab_size = tokenizer.vocab_size();
        let model: YumonDecBrain<Inner> = config.init(&device);
        let legacy = LegacyDecBrain {
            config: model.config.clone(), embedding: model.embedding.clone(), blocks: model.blocks.clone(),
            norm: model.norm.clone(), dropout: model.dropout.clone(), token_head: model.token_head.clone(),
        };
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let tokenizer_bytes = match &tokenizer {
            TokenizerKind::Bpe(t) => t.inner.to_string(false).unwrap().into_bytes(),
            _ => unreachable!(),
        };
        let meta = |jl: Option<JlSet>| serde_json::json!({
            "dropout_rate": 0.0, "vocab_size": config.vocab_size, "epochs_trained": 1, "final_loss": 1.0,
            "batch_size": 1, "training_stage": config.training_stage, "embed_dim": config.embed_dim,
            "hidden_units": config.hidden_units, "n_layers": config.n_layers, "attn_heads": config.attn_heads,
            "ff_dim": config.ff_dim, "max_seq_len": config.max_seq_len, "jl": jl,
        }).to_string();
        let input = || Tensor::<Inner, 2, Int>::from_ints([[1, 4, 5]], &device);
        let bytes = recorder.record(legacy.into_record(), ()).unwrap();
        let (restored, _, _) = YumonDecBrain::<Inner>::load_from_bytes(&bytes, &tokenizer_bytes, &meta(None), &device).unwrap();
        assert!(restored.jl.is_empty());
        assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "legacy load");
        // A JL model round-trips with its frozen map.
        let jl = JlSet::parse("residual:8@1,ffn:4@1").unwrap();
        let model: YumonDecBrain<Inner> = config.clone().with_jl(Some(jl.clone())).init(&device);
        let bytes = recorder.record(model.clone().into_record(), ()).unwrap();
        let (restored, _, restored_config) = YumonDecBrain::<Inner>::load_from_bytes(&bytes, &tokenizer_bytes, &meta(Some(jl.clone())), &device).unwrap();
        assert_eq!(restored_config.jl, Some(jl));
        assert_close(values(model.forward(input())), values(restored.forward(input())), 1e-6, "jl roundtrip");
    }

    /// `tied_logits` is exact at widths that are not a multiple of 16 (where a
    /// matmul against the strided transpose is wrong on WGPU).
    #[test]
    fn tied_logits_match_reference() {
        let device = Default::default();
        let (m, v) = (12usize, 4096usize);
        for k in [8usize, 16, 24] {
            let xv: Vec<f32> = (0..m * k).map(|i| ((i * 7919 % 101) as f32 / 101.0) - 0.5).collect();
            let wv: Vec<f32> = (0..v * k).map(|i| ((i * 104729 % 211) as f32 / 211.0) - 0.5).collect();
            let x = Tensor::<Inner, 3>::from_data(TensorData::new(xv.clone(), [1, m, k]), &device);
            let w = Tensor::<Inner, 2>::from_data(TensorData::new(wv.clone(), [v, k]), &device);
            let reference: Vec<f32> = (0..m)
                .flat_map(|i| { let (xv, wv) = (&xv, &wv); (0..v).map(move |j| (0..k).map(|c| xv[i * k + c] * wv[j * k + c]).sum::<f32>()) })
                .collect();
            assert_close(values(tied_logits(x, w)), reference, 1e-5, &format!("tied logits width {k}"));
        }
    }

    /// Tied and factorized embeddings (with and without a residual JL map): param
    /// count, cached decoding, gradients into the table and a checkpoint round trip.
    #[test]
    fn decoder_tied_and_factorized_embeddings() {
        let device = Default::default();
        let tokenizer = TokenizerKind::Bpe(BpeTokenizer::load("yumon_bpe").unwrap());
        let tokenizer_bytes = match &tokenizer {
            TokenizerKind::Bpe(t) => t.inner.to_string(false).unwrap().into_bytes(),
            _ => unreachable!(),
        };
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let ids: Vec<i32> = (0..12).map(|i| 4 + (i * 5) % 28).collect();
        let tensor = |ids: &[i32]| Tensor::<Inner, 2, Int>::from_ints(TensorData::new(ids.to_vec(), [1, ids.len()]), &device);
        // tiny_config: width 16.
        let cases = [(true, None, None), (true, Some(24), None), (false, Some(24), None), (true, Some(8), None),
            (true, None, Some("residual:8@1")), (true, Some(24), Some("residual:8@0"))];
        for (tie, table, jl) in cases {
            let what = format!("tie {tie}, table {table:?}, jl {jl:?}");
            let mut config = tiny_config().with_max_seq_len(16).with_tie_embeddings(tie).with_token_embed_dim(table)
                .with_jl(jl.map(|s| JlSet::parse(s).unwrap()));
            config.vocab_size = tokenizer.vocab_size();
            let model: YumonDecBrain<Inner> = config.init(&device);
            assert_eq!(model.num_params(), config.param_count(), "{what}");
            assert_eq!(model.embedding.weight.dims(), [config.vocab_size, table.unwrap_or(16)], "{what}");
            let full = values(model.forward(tensor(&ids)));
            assert_eq!(full.len(), 12 * config.vocab_size, "{what}");
            let mut cache = model.new_kv_cache(&device);
            let mut cached = Vec::new();
            let mut start = 0;
            for n in [4, 1, 1, 3, 1, 2] {
                cached.extend(values(model.forward_cached(tensor(&ids[start..start + n]), &mut cache)));
                start += n;
            }
            assert_close(cached, full.clone(), 1e-4, &format!("cached logits {what}"));
            // The tied table gets gradient from the head; the placeholder gets none.
            let trained: YumonDecBrain<Balanced> = config.init(&device);
            let grads = trained.forward(Tensor::from_ints([[1, 4, 5, 6]], &device)).powf_scalar(2.0).mean().backward();
            assert!(trained.embedding.weight.val().grad(&grads).is_some(), "{what}");
            assert_eq!(trained.token_head.weight.val().grad(&grads).is_some(), !tie, "{what}");
            for proj in trained.embed_in.iter().chain(&trained.head_down) {
                assert!(proj.weight.val().grad(&grads).is_some(), "{what}");
            }
            let meta = serde_json::json!({
                "dropout_rate": 0.0, "vocab_size": config.vocab_size, "epochs_trained": 1, "final_loss": 1.0,
                "batch_size": 1, "training_stage": config.training_stage, "embed_dim": config.embed_dim,
                "hidden_units": config.hidden_units, "n_layers": config.n_layers, "attn_heads": config.attn_heads,
                "ff_dim": config.ff_dim, "max_seq_len": config.max_seq_len, "jl": config.jl,
                "tie_embeddings": tie, "token_embed_dim": table,
            }).to_string();
            let bytes = recorder.record(model.clone().into_record(), ()).unwrap();
            let (restored, _, restored_config) = YumonDecBrain::<Inner>::load_from_bytes(&bytes, &tokenizer_bytes, &meta, &device).unwrap();
            assert_eq!((restored_config.tie_embeddings, restored_config.token_embed_dim), (tie, table), "{what}");
            assert_close(values(restored.forward(tensor(&ids))), full, 1e-6, &format!("roundtrip {what}"));
        }
    }

    #[test]
    fn test_mrope_spatial_properties() {
        let device = Default::default();
        let dim = 16;
        let coords = vec![vec![
            (0.0, 0.0, 0.0), // Patch (0, 0)
            (0.0, 0.0, 1.0), // Patch (0, 1) -> dx = 1, dy = 0
            (0.0, 1.0, 0.0), // Patch (1, 0) -> dx = 0, dy = 1
            (1.0, 0.0, 0.0), // Query token at (0, 0)
        ]];
        let rope = RopeTables::<Inner>::new_mrope(&coords, dim, &device);
        assert_eq!(rope.cos.dims(), [1, 1, 4, 8, 1]);
        assert_eq!(rope.sin.dims(), [1, 1, 4, 8, 1]);

        let x = Tensor::<Inner, 4>::ones([1, 1, 4, dim], &device);
        let rotated = apply_rope(x, &rope);
        assert_eq!(rotated.dims(), [1, 1, 4, dim]);

        // Dot product between Patch (0, 0) and Patch (0, 1) [dx=1, dy=0]
        let p00 = rotated.clone().slice([0..1, 0..1, 0..1, 0..dim]);
        let p01 = rotated.clone().slice([0..1, 0..1, 1..2, 0..dim]);
        let p10 = rotated.clone().slice([0..1, 0..1, 2..3, 0..dim]);

        let dot_h: f32 = (p00.clone() * p01).sum().into_data().convert::<f32>().to_vec().unwrap()[0];
        let dot_v: f32 = (p00 * p10).sum().into_data().convert::<f32>().to_vec().unwrap()[0];

        // Horizontal and vertical 1-step displacements have exact rotational symmetry
        assert!((dot_h - dot_v).abs() < 1e-5, "M-RoPE horizontal ({dot_h}) and vertical ({dot_v}) dot products should match");
    }

    #[test]
    fn selective_attention_causal_and_bos_invariance() {
        let device = Default::default();
        let (batch, heads, seq, dim) = (1, 3, 6, 8);
        let q = Tensor::<Inner, 4>::random([batch, heads, seq, dim], Distribution::Normal(0.0, 1.0), &device);
        let k = Tensor::<Inner, 4>::random([batch, heads, seq, dim], Distribution::Normal(0.0, 1.0), &device);
        let v = Tensor::<Inner, 4>::random([batch, heads, seq, dim], Distribution::Normal(0.0, 1.0), &device);
        let out = causal_selective_attention(q.clone(), k.clone(), v.clone());
        assert_eq!(out.dims(), [batch, heads, seq, dim]);

        // Changing tokens at positions >= 3 must not affect outputs at positions 0..3.
        let k2 = Tensor::cat(vec![
            k.clone().slice([0..batch, 0..heads, 0..3, 0..dim]),
            Tensor::<Inner, 4>::random([batch, heads, 3, dim], Distribution::Normal(0.0, 2.0), &device),
        ], 2);
        let v2 = Tensor::cat(vec![
            v.clone().slice([0..batch, 0..heads, 0..3, 0..dim]),
            Tensor::<Inner, 4>::random([batch, heads, 3, dim], Distribution::Normal(0.0, 2.0), &device),
        ], 2);
        let out2 = causal_selective_attention(q, k2, v2);
        assert_close(
            values(out.slice([0..batch, 0..heads, 0..3, 0..dim])),
            values(out2.slice([0..batch, 0..heads, 0..3, 0..dim])),
            1e-5,
            "selective causality",
        );

        // BOS (column 0) is never penalized: if head 0 scores column 0 huge and all other keys 0,
        // the output for positions > 0 should still match standard causal attention on a 2-token prefix.
        let mut q_bos = vec![0.0f32; heads * seq * dim];
        let mut k_bos = vec![0.0f32; heads * seq * dim];
        let mut v_bos = vec![0.0f32; heads * seq * dim];
        for i in 0..seq {
            q_bos[i * dim] = 5.0; // head 0 query
            v_bos[i * dim + (i % dim)] = (i + 1) as f32;
        }
        k_bos[0] = 5.0; // head 0 key at BOS (j = 0)
        let t = |data| Tensor::<Inner, 4>::from_data(TensorData::new(data, [1, heads, seq, dim]), &device);
        let sel_bos = causal_selective_attention(t(q_bos.clone()), t(k_bos.clone()), t(v_bos.clone()));
        let std_bos = naive_causal(t(q_bos), t(k_bos), t(v_bos));
        assert_close(values(sel_bos), values(std_bos), 1e-5, "BOS never suppressed");
    }

    #[test]
    fn selective_attention_gradients_and_checkpointing() {
        let device = Default::default();
        let rand = || Tensor::<Balanced, 4>::random([2, 3, 12, 16], Distribution::Normal(0.0, 1.0), &device);
        let (q, k, v, w) = (rand().require_grad(), rand().require_grad(), rand().require_grad(), rand());
        let out = causal_selective_attention(q.clone(), k.clone(), v.clone());
        let grads = (out * w).sum().backward();
        for (name, g) in [
            ("dQ", q.grad(&grads).unwrap()),
            ("dK", k.grad(&grads).unwrap()),
            ("dV", v.grad(&grads).unwrap()),
        ] {
            let vals = values(g);
            assert!(vals.iter().all(|x| x.is_finite()), "{name} has non-finite values");
            assert!(vals.iter().any(|x| x.abs() > 1e-6), "{name} is all zeros");
        }
    }

    #[test]
    fn selective_attention_cached_matches_full() {
        let device = Default::default();
        let config = tiny_config()
            .with_max_seq_len(16)
            .with_n_layers(4)
            .with_attention(AttnKind::Selective)
            .with_gated_attention(AttnGate::Elementwise)
            .with_looped(LoopConfig::parse("2x1-2").unwrap().map(|mut c| { c.inject = looped::LoopInject::None; c }))
            .with_dca(DcaConfig::parse("2+prelude").unwrap());
        let model: YumonDecBrain<Inner> = config.init(&device);
        let ids = [1i32, 4, 5, 6, 7, 8, 9];
        let full = values(model.forward(Tensor::from_ints([ids], &device)));

        let mut cache = model.new_kv_cache(&device);
        let mut cached = Vec::new();
        let mut push = |logits: Tensor<Inner, 3>| {
            let [_, t, v] = logits.dims();
            cached.extend(values(logits));
            assert!(t > 0 && v == 32);
        };
        push(model.forward_cached(Tensor::from_ints([[ids[0], ids[1], ids[2]]], &device), &mut cache));
        push(model.forward_cached(Tensor::from_ints([[ids[3], ids[4]]], &device), &mut cache));
        for &tok in &ids[5..] {
            push(model.forward_cached(Tensor::from_ints([[tok]], &device), &mut cache));
        }
        assert_close(cached, full, 1e-4, "selective cached vs full");
    }

    #[test]
    fn selective_attention_config_and_metadata_roundtrip() {
        assert_eq!(AttnKind::parse("flash").unwrap(), AttnKind::Flash);
        assert_eq!(AttnKind::parse("SELECTIVE").unwrap(), AttnKind::Selective);
        assert!(AttnKind::parse("unknown").is_err());

        let json = serde_json::json!({
            "vocab_size": 32,
            "epochs_trained": 1,
            "final_loss": 1.0,
            "batch_size": 2,
            "training_stage": "Language",
            "dropout_rate": 0.0,
            "embed_dim": 16,
            "hidden_units": 16,
            "n_layers": 2,
            "attn_heads": 2,
            "ff_dim": 32,
            "max_seq_len": 16,
            "attention": "selective"
        });
        let meta: DecMetadata = serde_json::from_value(json).unwrap();
        assert_eq!(meta.attention, AttnKind::Selective);
        assert_eq!(meta.config().attention, AttnKind::Selective);

        // Old metadata without `attention` defaults to Flash.
        let legacy_json = serde_json::json!({
            "vocab_size": 32,
            "epochs_trained": 1,
            "final_loss": 1.0,
            "batch_size": 2,
            "training_stage": "Language",
            "dropout_rate": 0.0,
            "embed_dim": 16,
            "hidden_units": 16,
            "n_layers": 2,
            "attn_heads": 2,
            "ff_dim": 32,
            "max_seq_len": 16
        });
        let legacy: DecMetadata = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.attention, AttnKind::Flash);
    }
}
