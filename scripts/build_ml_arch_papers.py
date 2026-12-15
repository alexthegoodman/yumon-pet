"""Build data/ml-arch-papers.jsonl from canonical ML architecture seeds and HF Papers search."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_EXE = REPO_ROOT / "python-train" / ".venv" / "Scripts" / "hf.exe"
OUT_PATH = REPO_ROOT / "data" / "ml-arch-papers.jsonl"

# Canonical architecture seeds grouped by family.
# Each seed defines a focused HF Papers search query plus architectural metadata
# used to guide Gherkin modeling and cross-paper hybridization.
CANONICAL_SEEDS: list[dict[str, Any]] = [
    # 1. LLM & Sequence Backbones
    {
        "family": "llm_sequence",
        "canonical_name": "Llama / RoFormer (GQA + RoPE + SwiGLU)",
        "query": "grouped query attention RoPE SwiGLU",
        "mechanisms": ["grouped_query_attention", "rope", "rmsnorm", "swiglu"],
        "inductive_bias": "autoregressive causal attention with relative rotary position and reduced KV cache",
        "compatible_hybrids": ["mamba_ssm", "deepseek_moe", "dora_lora"],
        "target_constraints": ["low_kv_cache", "long_context", "general_text_generation"],
    },
    {
        "family": "llm_sequence",
        "canonical_name": "DeepSeek-V2 / V3 (MLA + DeepSeekMoE)",
        "query": "Multi-head Latent Attention DeepSeekMoE",
        "mechanisms": ["multi_head_latent_attention", "fine_grained_moe", "shared_experts", "auxiliary_loss_free_routing"],
        "inductive_bias": "low-rank KV compression paired with fine-grained routed and shared experts",
        "compatible_hybrids": ["rope", "mamba_ssm", "speculative_decoding"],
        "target_constraints": ["high_throughput_inference", "low_kv_cache", "frontier_capacity"],
    },
    {
        "family": "llm_sequence",
        "canonical_name": "Mixtral / Sparse Mixture of Experts",
        "query": "sparse mixture of experts transformer routing",
        "mechanisms": ["top_k_router", "sparse_moe_ffn", "load_balancing_loss"],
        "inductive_bias": "conditional computation activating a small subset of expert FFNs per token",
        "compatible_hybrids": ["dit", "gqa_rope", "mamba_ssm"],
        "target_constraints": ["high_capacity_low_flops", "multi_domain_specialization"],
    },
    # 2. Sub-Quadratic & Hybrid Sequence
    {
        "family": "subquadratic_hybrid",
        "canonical_name": "Mamba / Mamba-2 (Selective SSM / SSD)",
        "query": "mamba selective state space",
        "mechanisms": ["selective_ssm", "input_dependent_discretization", "structured_state_space_duality", "hardware_aware_scan"],
        "inductive_bias": "linear-time recurrent state compression with input-selective gating",
        "compatible_hybrids": ["gqa_rope", "sparse_moe_ffn", "dit"],
        "target_constraints": ["linear_time_long_context", "constant_memory_decoding", "edge_sequence"],
    },
    {
        "family": "subquadratic_hybrid",
        "canonical_name": "RWKV (Linear RNN / Attention-Free)",
        "query": "RWKV linear attention RNN",
        "mechanisms": ["wkv_time_mixing", "channel_mixing", "linear_complexity_recurrence"],
        "inductive_bias": "parallelizable training with O(1) per-token recurrent inference state",
        "compatible_hybrids": ["sparse_moe_ffn", "dora_lora"],
        "target_constraints": ["o1_inference_memory", "embedded_sequence", "streaming"],
    },
    {
        "family": "subquadratic_hybrid",
        "canonical_name": "Jamba / Zamba (SSM-Attention Hybrid)",
        "query": "mamba attention hybrid transformer",
        "mechanisms": ["interleaved_ssm_attention", "shared_attention_layer", "moe_ffn"],
        "inductive_bias": "combines O(N) SSM state tracking with periodic exact attention recall",
        "compatible_hybrids": ["rope", "mla", "sparse_moe_ffn"],
        "target_constraints": ["long_context_recall", "balanced_throughput_quality"],
    },
    {
        "family": "subquadratic_hybrid",
        "canonical_name": "Titans / Test-Time Training (TTT)",
        "query": "test-time training neural memory titans",
        "mechanisms": ["neural_long_term_memory", "test_time_gradient_update", "surprise_gated_memory"],
        "inductive_bias": "hidden state is a learned neural module updated at test time",
        "compatible_hybrids": ["gqa_rope", "selective_ssm"],
        "target_constraints": ["ultra_long_context", "online_adaptation"],
    },
    # 3. Diffusion & Flow Generation
    {
        "family": "diffusion_flow",
        "canonical_name": "LDM / VQGAN (Latent Diffusion + Perceptual Tokenizer)",
        "query": "latent diffusion VQGAN perceptual",
        "mechanisms": ["kl_or_vq_autoencoder", "perceptual_patchgan_loss", "latent_denoising"],
        "inductive_bias": "separates perceptual compression from iterative semantic synthesis in latent space",
        "compatible_hybrids": ["dit", "rectified_flow", "real_esrgan"],
        "target_constraints": ["high_resolution_synthesis", "compute_efficient_generation"],
    },
    {
        "family": "diffusion_flow",
        "canonical_name": "DiT (Diffusion Transformer)",
        "query": "diffusion transformer DiT AdaLN",
        "mechanisms": ["patchified_latent_tokens", "adaln_zero_conditioning", "isotropic_transformer_backbone"],
        "inductive_bias": "replaces UNet inductive bias with scalable isotropic transformer + adaptive layer norm",
        "compatible_hybrids": ["rectified_flow", "sparse_moe_ffn", "mamba_ssm"],
        "target_constraints": ["scalable_image_video_gen", "class_or_text_conditioned"],
    },
    {
        "family": "diffusion_flow",
        "canonical_name": "Rectified Flow / MMDiT (SD3 / Flux)",
        "query": "rectified flow MMDiT multimodal diffusion",
        "mechanisms": ["straight_line_ode_flow", "velocity_prediction", "joint_text_image_attention"],
        "inductive_bias": "learns straight transport paths for fewer-step sampling with bidirectional text-image fusion",
        "compatible_hybrids": ["kl_vae", "consistency_distillation", "dora_lora"],
        "target_constraints": ["fast_sampling_steps", "strong_text_alignment"],
    },
    {
        "family": "diffusion_flow",
        "canonical_name": "Consistency / Shortcut Models",
        "query": "consistency model few-step diffusion shortcut",
        "mechanisms": ["self_consistency_mapping", "few_step_denoising", "trajectory_distillation"],
        "inductive_bias": "maps any point on the probability flow ODE directly to the data manifold in 1-4 steps",
        "compatible_hybrids": ["dit", "rectified_flow"],
        "target_constraints": ["realtime_generation", "1_to_4_step_inference"],
    },
    # 4. Super-Resolution & Restoration
    {
        "family": "super_resolution",
        "canonical_name": "SRGAN / ESRGAN / Real-ESRGAN",
        "query": "sr-gan",
        "mechanisms": ["rrdb_backbone", "vgg_perceptual_loss", "patchgan_or_unet_discriminator", "pixel_shuffle_upsample"],
        "inductive_bias": "balances pixel distortion against perceptual realism via adversarial + feature-space critics",
        "compatible_hybrids": ["swinir", "ldm_vae", "distillation_nas"],
        "target_constraints": ["sharp_texture_upscaling", "degradation_robustness", "perceptual_fidelity"],
    },
    {
        "family": "super_resolution",
        "canonical_name": "SwinIR / HAT (Windowed Attention Restoration)",
        "query": "SwinIR image restoration transformer",
        "mechanisms": ["shifted_window_attention", "residual_swin_transformer_block", "channel_attention_overlap"],
        "inductive_bias": "local windowed self-attention with shifted cross-window connections for dense pixel restoration",
        "compatible_hybrids": ["patchgan_discriminator", "rrdb_backbone"],
        "target_constraints": ["high_psnr_restoration", "denoise_deblur_sr"],
    },
    # 5. Vision & Multimodal
    {
        "family": "vision_multimodal",
        "canonical_name": "ViT / SigLIP (Patch Transformer + Sigmoid Contrastive)",
        "query": "SigLIP vision transformer contrastive",
        "mechanisms": ["patch_embedding", "pairwise_sigmoid_contrastive_loss", "map_pooling"],
        "inductive_bias": "pairwise sigmoid alignment removes global batch softmax bottleneck for vision-language encoders",
        "compatible_hybrids": ["gqa_rope", "dinov2", "mmdit"],
        "target_constraints": ["vision_language_alignment", "small_batch_contrastive"],
    },
    {
        "family": "vision_multimodal",
        "canonical_name": "ConvNeXt (Modernized Pure ConvNet)",
        "query": "ConvNeXt depthwise separable",
        "mechanisms": ["7x7_depthwise_conv", "inverted_bottleneck", "layernorm_gelu", "patchify_stem"],
        "inductive_bias": "pure convolutional hierarchy with transformer-era macro design and large receptive fields",
        "compatible_hybrids": ["swinir", "ldm_vae", "distillation"],
        "target_constraints": ["dense_vision_backbone", "hardware_friendly_conv"],
    },
    {
        "family": "vision_multimodal",
        "canonical_name": "DINOv2 (Self-Supervised Dense Vision)",
        "query": "DINOv2 self-supervised vision features",
        "mechanisms": ["student_teacher_ema", "masked_image_modeling", "sinkhorn_centering"],
        "inductive_bias": "discriminative self-distillation yields dense geometric and semantic features without labels",
        "compatible_hybrids": ["vit_siglip", "egnn", "dit"],
        "target_constraints": ["unlabeled_pretraining", "dense_correspondence_depth_seg"],
    },
    # 6. Audio & Time Series
    {
        "family": "audio_timeseries",
        "canonical_name": "EnCodec / DAC (RVQ Neural Audio Codec)",
        "query": "neural audio codec residual vector quantization",
        "mechanisms": ["strided_conv_encoder", "residual_vector_quantization", "multi_scale_stft_discriminator"],
        "inductive_bias": "hierarchical discrete codebook quantization for high-fidelity low-bitrate audio tokens",
        "compatible_hybrids": ["gqa_rope", "mamba_ssm", "flow_matching"],
        "target_constraints": ["audio_tokenization", "low_bitrate_streaming"],
    },
    {
        "family": "audio_timeseries",
        "canonical_name": "PatchTST / TimesNet (Patched Time-Series)",
        "query": "PatchTST time series transformer",
        "mechanisms": ["subseries_patching", "channel_independence", "revin_normalization"],
        "inductive_bias": "aggregates local temporal steps into patches while isolating channel dynamics against distribution shift",
        "compatible_hybrids": ["mamba_ssm", "gated_attention"],
        "target_constraints": ["long_horizon_forecasting", "multivariate_sensors"],
    },
    # 7. Graph & Geometric
    {
        "family": "graph_geometric",
        "canonical_name": "GATv2 (Dynamic Graph Attention)",
        "query": "GATv2 graph attention",
        "mechanisms": ["dynamic_edge_attention", "multi_head_neighborhood_aggregation", "residual_skip"],
        "inductive_bias": "order-independent dynamic attention over arbitrary sparse graph neighborhoods",
        "compatible_hybrids": ["egnn", "gqa_rope"],
        "target_constraints": ["heterogeneous_graphs", "relational_reasoning"],
    },
    {
        "family": "graph_geometric",
        "canonical_name": "EGNN (E(n)-Equivariant Graph Neural Network)",
        "query": "equivariant graph neural network 3D",
        "mechanisms": ["coordinate_equivariant_update", "invariant_radial_message_passing", "pairwise_distance_encoding"],
        "inductive_bias": "strictly preserves 3D rotation, translation, and reflection equivariance",
        "compatible_hybrids": ["diffusion_flow", "gatv2", "dinov2"],
        "target_constraints": ["3d_molecules_proteins", "point_clouds_physics"],
    },
    # 8. Efficiency & Adaptation
    {
        "family": "efficiency_adaptation",
        "canonical_name": "LoRA / DoRA (Low-Rank Weight Decomposition)",
        "query": "DoRA weight-decomposed low-rank adaptation",
        "mechanisms": ["magnitude_direction_decomposition", "low_rank_residual_adapters", "zero_inference_overhead_merge"],
        "inductive_bias": "restricts fine-tuning updates to low-rank subspaces while decoupling weight magnitude and direction",
        "compatible_hybrids": ["gqa_rope", "dit", "mamba_ssm", "mmdit"],
        "target_constraints": ["parameter_efficient_finetuning", "consumer_gpu_adaptation"],
    },
    {
        "family": "efficiency_adaptation",
        "canonical_name": "Knowledge Distillation & Speculative Decoding",
        "query": "speculative decoding knowledge distillation",
        "mechanisms": ["draft_target_verification", "logit_feature_kl_distillation", "on_policy_distillation"],
        "inductive_bias": "transfers frontier teacher distributions or accelerates autoregressive decoding via draft verification",
        "compatible_hybrids": ["gqa_rope", "deepseek_mla", "srgan_patchgan"],
        "target_constraints": ["edge_deployment", "low_latency_serving"],
    },
]


def resolve_hf_exe() -> str:
    if DEFAULT_HF_EXE.exists():
        return str(DEFAULT_HF_EXE)
    return "hf"


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def search_hf_papers(hf_exe: str, query: str, limit: int = 8) -> list[dict[str, Any]]:
    cmd = [hf_exe, "papers", "search", query, "--limit", str(limit), "--json"]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        print(f"[warn] query={query!r} failed ({proc.returncode}): {proc.stderr.strip()}", file=sys.stderr)
        return []
    try:
        data = json.loads(proc.stdout)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError as exc:
        print(f"[warn] invalid JSON for query={query!r}: {exc}", file=sys.stderr)
        return []


def main() -> int:
    hf_exe = resolve_hf_exe()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}

    for seed in CANONICAL_SEEDS:
        family = seed["family"]
        query = seed["query"]
        hits = search_hf_papers(hf_exe, query, limit=8)

        # Keep up to 4 unique, non-empty papers per canonical seed
        kept_for_seed = 0
        for rank, paper in enumerate(hits):
            paper_id = str(paper.get("id", "")).strip()
            title = clean_text(paper.get("title"))
            summary = clean_text(paper.get("summary"))
            if not paper_id or not title or not summary:
                continue
            if paper_id in seen_ids:
                continue
            seen_ids.add(paper_id)

            record = {
                "hf_id": paper_id,
                "hf_url": f"https://huggingface.co/papers/{paper_id}",
                "title": title,
                "published_at": paper.get("published_at"),
                "upvotes": paper.get("upvotes") or 0,
                "family": family,
                "canonical_group": seed["canonical_name"],
                "search_query": query,
                "search_rank": rank + 1,
                "mechanisms": seed["mechanisms"],
                "inductive_bias": seed["inductive_bias"],
                "compatible_hybrids": seed["compatible_hybrids"],
                "target_constraints": seed["target_constraints"],
                "summary": summary,
            }
            records.append(record)
            family_counts[family] = family_counts.get(family, 0) + 1
            kept_for_seed += 1
            if kept_for_seed >= 4:
                break

        print(f"[{family}] {seed['canonical_name']}: kept {kept_for_seed} papers (from {len(hits)} hits)")

    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(records)} papers to {OUT_PATH}")
    print("By family:", json.dumps(family_counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
