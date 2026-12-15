//! Selective Attention (Leviathan et al. 2024, "Selective Attention Improves Transformer",
//! arXiv:2410.02703).
//!
//! A parameter-free modification to causal self-attention: head 0's raw attention
//! logits produce a non-negative soft-mask `S` (masked to strictly lower-triangular
//! with column 0 zeroed so BOS is never suppressed), accumulated along the query axis
//! into `F = cumsum(S, dim=1)`, and subtracted from every head's logits before softmax.

use burn::prelude::*;
use burn::tensor::{Bool, FloatDType, activation::{relu, softmax}};

/// Computes causal selective attention over `q, k, v: [batch, heads, seq, dim]`,
/// returning `(output, f_last)` where `f_last: [batch, 1, seq]` is the cumulative
/// penalty vector at the final query position (used to seed `KvCache` decoding).
pub fn causal_selective_attention_with_state<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
) -> (Tensor<B, 4>, Tensor<B, 3>) {
    let [batch, heads, seq, dim] = q.dims();
    assert_eq!(q.dims(), k.dims(), "selective attention: q/k shape mismatch");
    assert_eq!(q.dims(), v.dims(), "selective attention: q/v shape mismatch");
    assert!(heads > 0 && seq > 0 && dim > 0, "selective attention: empty input");

    let dtype = q.dtype();
    let device = q.device();
    let scale = (dim as f64).sqrt().recip();

    let q_f32 = q.cast(FloatDType::F32);
    let k_f32 = k.cast(FloatDType::F32);
    let v_f32 = v.cast(FloatDType::F32);

    let mut scores = q_f32.matmul(k_f32.swap_dims(2, 3)) * scale; // [batch, heads, seq, seq]

    let f_last = if seq > 2 {
        // Head 0's logits -> non-negative selection matrix S, strictly lower-triangular
        // with column 0 (BOS) zeroed.
        let s_raw = scores
            .clone()
            .slice([0..batch, 0..1, 0..seq, 0..seq])
            .reshape([batch, seq, seq]);
        let s_keep: Vec<f32> = (0..seq)
            .flat_map(|i| (0..seq).map(move |j| if j > 0 && j < i { 1.0 } else { 0.0 }))
            .collect();
        let s_mask = Tensor::<B, 3>::from_data(TensorData::new(s_keep, [1, seq, seq]), &device);
        let s = relu(s_raw) * s_mask;
        let f = s.cumsum(1); // [batch, seq, seq]
        scores = scores - f.clone().unsqueeze_dim::<4>(1);
        f.slice([0..batch, (seq - 1)..seq, 0..seq])
    } else {
        Tensor::zeros([batch, 1, seq], &device)
    };

    if seq > 1 {
        let future: Vec<bool> = (0..seq)
            .flat_map(|i| (0..seq).map(move |j| j > i))
            .collect();
        let mask = Tensor::<B, 2, Bool>::from_data(TensorData::new(future, [seq, seq]), &device);
        scores = scores.mask_fill(mask.unsqueeze::<4>(), -1e9);
    }

    let out = softmax(scores, 3).matmul(v_f32).cast(dtype);
    (out, f_last)
}

/// Causal selective self-attention over `[batch, heads, seq, dim]`.
pub fn causal_selective_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
) -> Tensor<B, 4> {
    causal_selective_attention_with_state(q, k, v).0
}
