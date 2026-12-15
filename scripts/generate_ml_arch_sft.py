"""Generate Unsloth-ready ChatML SFT datasets (train/val) in the Gherkin superset
from data/ml-arch-papers.jsonl.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_PATH = REPO_ROOT / "data" / "ml-arch-papers.jsonl"
TRAIN_OUT = REPO_ROOT / "data" / "ml-arch-sft-train.jsonl"
VAL_OUT = REPO_ROOT / "data" / "ml-arch-sft-val.jsonl"
PREVIEW_OUT = REPO_ROOT / "data" / "ml-arch-sft-preview.md"

SYSTEM_PROMPT = (
    "You are an ML architecture advisor. Given a task and constraints, output a "
    "concise Gherkin superset specification describing the recommended architecture."
)

# Family-level architectural building blocks for coherent, domain-accurate Gherkin
FAMILY_BLUEPRINTS: dict[str, dict[str, Any]] = {
    "llm_sequence": {
        "modalities": ["text generation", "code completion", "structured reasoning", "multilingual chat"],
        "stems": [
            "a learned token embedding table maps discrete subwords into the residual stream",
            "a tied input-output embedding projects token IDs into hidden states with RMSNorm",
        ],
        "objectives": [
            "next-token cross-entropy with z-loss regularization",
            "causal language modeling loss with label-smoothed logits",
        ],
        "edge_adapt": "apply 4-bit weight quantization and prune active expert or head count",
        "frontier_adapt": "scale context window with YaRN RoPE scaling and tensor-parallel FFN sharding",
    },
    "subquadratic_hybrid": {
        "modalities": ["long-context document QA", "streaming telemetry", "repository-scale code understanding", "genomic sequence modeling"],
        "stems": [
            "a linear projection and short 1D causal depthwise convolution prepare token embeddings",
            "a token embedding layer feeds directly into recurrent state-space blocks",
        ],
        "objectives": [
            "autoregressive cross-entropy across full-sequence chunks",
            "next-token prediction loss with chunked parallel scan training",
        ],
        "edge_adapt": "keep recurrent state in fp16 and drop periodic global attention layers to pure SSM/RNN",
        "frontier_adapt": "interleave periodic GQA recall layers every 4 to 8 SSM blocks for exact needle retrieval",
    },
    "diffusion_flow": {
        "modalities": ["text-to-image synthesis", "video frame generation", "3D asset texture synthesis", "conditional layout generation"],
        "stems": [
            "a pretrained KL-VAE encodes images into a compact spatial latent grid before patchification",
            "a 3D or 2D patchify stem projects noisy latents into isotropic transformer tokens",
        ],
        "objectives": [
            "rectified flow velocity matching along straight ODE trajectories",
            "few-step consistency distillation with v-prediction loss",
        ],
        "edge_adapt": "distill into 2-to-4-step consistency sampling and use a lightweight TAESD-style latent decoder",
        "frontier_adapt": "scale MMDiT depth with AdaLN-Zero timestep conditioning and CFG-distilled guidance",
    },
    "super_resolution": {
        "modalities": ["4x image super-resolution", "compressed video restoration", "high-sample-rate audio restoration", "scientific simulation upscaling"],
        "stems": [
            "a shallow 3x3 conv stem extracts low-level spatial features without downsampling",
            "an explicit frequency-band or multi-scale feature stem separates coarse structure from fine detail",
        ],
        "objectives": [
            "L1/Charbonnier reconstruction combined with VGG perceptual and PatchGAN adversarial loss",
            "multi-scale spectral L1 loss paired with a multi-period/PatchGAN critic",
        ],
        "edge_adapt": "replace dense RRDB blocks with NAS-pruned multi-scale feature aggregation and student-teacher distillation",
        "frontier_adapt": "pair a U-Net discriminator with spectral normalization and synthetic degradation pipelines",
    },
    "vision_multimodal": {
        "modalities": ["zero-shot image-text retrieval", "dense semantic segmentation", "open-vocabulary detection", "high-throughput visual classification"],
        "stems": [
            "a non-overlapping patchify conv stem embeds image patches with 2D RoPE or learned positional bias",
            "a modernized 7x7 depthwise-separable ConvNeXt stem downsamples input frames 4x",
        ],
        "objectives": [
            "pairwise sigmoid contrastive loss removing global batch softmax bottlenecks",
            "EMA teacher-student self-distillation with masked patch reconstruction",
        ],
        "edge_adapt": "distill ViT representations into a ConvNeXt-Tiny or mobile hybrid backbone",
        "frontier_adapt": "scale patch resolution dynamically and pool features via multi-head attention pooling (MAP)",
    },
    "audio_timeseries": {
        "modalities": ["low-bitrate neural audio coding", "multivariate sensor forecasting", "real-time speech enhancement", "financial/energy load forecasting"],
        "stems": [
            "a strided causal 1D conv encoder downsamples waveforms into frame-rate latent vectors",
            "RevIN instance normalization and subseries patching tokenize multivariate time series",
        ],
        "objectives": [
            "multi-scale STFT reconstruction plus commitment loss and adversarial feature matching",
            "horizon-weighted Huber loss with channel-independent temporal forecasting",
        ],
        "edge_adapt": "reduce RVQ codebook depth or use channel-independent linear/SSM mixers for MCU/mobile",
        "frontier_adapt": "adopt multi-scale hierarchical RVQ (SNAC-style) or long-horizon patched attention",
    },
    "graph_geometric": {
        "modalities": ["3D molecular property prediction", "protein-ligand docking", "heterogeneous knowledge-graph reasoning", "point-cloud physics simulation"],
        "stems": [
            "invariant radial distance embeddings and node feature projections initialize graph states",
            "dynamic edge-feature projections map node pairs into multi-head attention keys",
        ],
        "objectives": [
            "equivariant coordinate/force MSE combined with invariant scalar property loss",
            "edge-conditioned node classification or link-prediction cross-entropy",
        ],
        "edge_adapt": "restrict neighborhood radius and cap message-passing hops to 2-3 layers",
        "frontier_adapt": "couple E(n)-equivariant message passing with global geometric attention or diffusion",
    },
    "efficiency_adaptation": {
        "modalities": ["domain adaptation of frozen foundation models", "low-latency speculative serving", "on-device student distillation", "multi-tenant LoRA serving"],
        "stems": [
            "frozen pretrained base weights remain intact while low-rank residual adapters attach to linear projections",
            "a compact draft model shares tokenizer vocabulary with a larger target verifier",
        ],
        "objectives": [
            "task-specific SFT cross-entropy updating only magnitude-direction decomposed low-rank adapters",
            "on-policy KL divergence distillation plus speculative token acceptance alignment",
        ],
        "edge_adapt": "merge DoRA/LoRA weights into quantized base layers for zero inference overhead",
        "frontier_adapt": "route per-request adapters dynamically or pair tree-based speculative drafts with MLA/GQA",
    },
}

DEPLOYMENT_TIERS = [
    {
        "tier": "edge",
        "constraint_line": "deployment targets edge or mobile hardware under strict latency and memory limits",
        "prompt_hint": "for edge/mobile deployment with tight memory and latency",
    },
    {
        "tier": "single_gpu",
        "constraint_line": "training and inference must fit on a single consumer or workstation GPU (16-24GB VRAM)",
        "prompt_hint": "that fits comfortably on a single 24GB GPU",
    },
    {
        "tier": "frontier",
        "constraint_line": "the design prioritizes maximum quality and throughput across multi-GPU clusters",
        "prompt_hint": "for high-capacity multi-GPU training and peak quality",
    },
]

HYBRID_RECIPES: list[dict[str, Any]] = [
    {
        "name": "MambaGQAHybrid",
        "families": ("subquadratic_hybrid", "llm_sequence"),
        "task": "ultra-long-context code and document reasoning",
        "prompt_templates": [
            "Design a hybrid sequence architecture combining state-space efficiency with exact attention recall for {task}.",
            "My pure Transformer hits KV-cache OOM at 128k tokens, while pure SSMs lose needle-in-a-haystack recall. What hybrid architecture should I use for {task}?",
        ],
        "mechanisms": [
            "interleave 6 selective SSM (Mamba-2) layers per 1 grouped-query attention layer with RoPE",
            "apply RMSNorm pre-norm and SwiGLU MLPs uniformly across both SSM and attention blocks",
            "use a shared-KV or low-rank MLA projection in the periodic attention layers",
        ],
        "tradeoff": "adjust the SSM-to-attention ratio (e.g., 7:1 vs 3:1) to trade KV-cache memory for exact retrieval",
    },
    {
        "name": "ShortcutMoEMMDiT",
        "families": ("diffusion_flow", "llm_sequence"),
        "task": "few-step high-resolution text-to-image synthesis",
        "prompt_templates": [
            "Recommend a fast generative image architecture that achieves high compositional capacity at fixed FLOPs and samples in 2-4 steps for {task}.",
            "How can I combine flow matching, sparse MoE, and few-step distillation for {task}?",
        ],
        "mechanisms": [
            "encode images with a frozen KL-VAE and patchify latents into visual tokens",
            "use MMDiT joint text-image attention conditioned via AdaLN-Zero on timestep and step size",
            "route FFN tokens through top-2 sparse MoE experts with auxiliary-loss-free load balancing",
            "train with rectified flow velocity matching plus self-consistency shortcutting for 1-4 step inference",
        ],
        "tradeoff": "reduce active MoE experts or merge DoRA adapters if expert weights exceed single-GPU VRAM",
    },
    {
        "name": "LatentFlowPerceptualSR",
        "families": ("super_resolution", "diffusion_flow"),
        "task": "photorealistic 4x image and texture restoration",
        "prompt_templates": [
            "Design a hybrid restoration architecture that avoids GAN mode collapse while keeping crisp high-frequency textures for {task}.",
            "Combine latent flow matching with SR-GAN perceptual critics for {task}.",
        ],
        "mechanisms": [
            "extract degradation-robust features with an RRDB or SwinIR conditioning encoder",
            "predict straight-line rectified flow velocity in KL-VAE latent space in 2-4 steps",
            "supervise decoded pixels with VGG perceptual loss and a PatchGAN high-frequency critic",
        ],
        "tradeoff": "drop to 1-step consistency distillation with a lightweight pixel-shuffle student for real-time upscaling",
    },
    {
        "name": "EquivariantDiffusion3D",
        "families": ("graph_geometric", "diffusion_flow"),
        "task": "3D molecular conformation and protein-ligand generation",
        "prompt_templates": [
            "What architecture should I use for {task} that strictly respects 3D rotation and translation symmetry?",
            "Design a generative 3D geometric model combining equivariant message passing and flow matching for {task}.",
        ],
        "mechanisms": [
            "represent atoms and residues as 3D point-cloud graphs with invariant radial distance embeddings",
            "denoise 3D coordinates via E(n)-equivariant message passing (EGNN) conditioned on flow timestep",
            "integrate global geometric attention layers for long-range steric and binding interactions",
        ],
        "tradeoff": "cap k-NN radius cutoff and neighborhood size to keep O(N) scaling on large macromolecules",
    },
    {
        "name": "CodecMambaAudio",
        "families": ("audio_timeseries", "subquadratic_hybrid"),
        "task": "streaming neural audio generation and restoration",
        "prompt_templates": [
            "Design a low-latency streaming audio architecture using discrete neural codecs and linear-time sequence modeling for {task}.",
            "How do I pair RVQ audio tokenization with a selective SSM backbone for {task}?",
        ],
        "mechanisms": [
            "tokenize waveforms into hierarchical residual vector quantization (RVQ) codes via a causal conv encoder",
            "model multi-codebook temporal dependencies with a Mamba-2 selective state-space backbone",
            "reconstruct waveforms through a transposed-conv decoder supervised by multi-scale STFT and PatchGAN critics",
        ],
        "tradeoff": "reduce RVQ codebook levels for lower bitrate or add a small local attention window for music coherence",
    },
    {
        "name": "SigLIPDoRAAdapter",
        "families": ("vision_multimodal", "efficiency_adaptation"),
        "task": "parameter-efficient domain adaptation of vision-language encoders",
        "prompt_templates": [
            "Recommend a memory-efficient way to adapt a pretrained contrastive vision-language backbone to a specialized domain for {task}.",
            "Design an architecture for {task} that avoids full fine-tuning while preserving zero-shot alignment.",
        ],
        "mechanisms": [
            "freeze the SigLIP ViT image-text encoders and patchify inputs with pairwise sigmoid contrastive loss",
            "attach DoRA (weight-decomposed low-rank) adapters to attention QKV and MLP projections",
            "merge low-rank magnitude-direction updates back into base weights for zero inference overhead",
        ],
        "tradeoff": "raise DoRA rank on the vision projection head if fine-grained domain cues are underrepresented",
    },
]


def short_paper_name(title: str) -> str:
    # Extract acronym/prefix before colon if present, else compact title
    if ":" in title:
        prefix = title.split(":", 1)[0].strip()
        if 2 <= len(prefix) <= 36:
            return prefix
    words = re.findall(r"[A-Za-z0-9\-]+", title)
    return " ".join(words[:5])


def sanitize_feature_name(name: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", name)
    pascal = "".join(t[:1].upper() + t[1:] for t in tokens[:4])
    return pascal or "ModernArch"


def first_sentence(summary: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", summary.strip())
    sent = parts[0] if parts else summary.strip()
    if len(sent) > 220:
        sent = sent[:217].rstrip() + "..."
    return sent


def format_mech(m: str) -> str:
    return m.replace("_", " ")


def build_paper_prompts(paper: dict[str, Any], modality: str, tier: dict[str, Any]) -> list[str]:
    short = short_paper_name(paper["title"])
    mechs = ", ".join(format_mech(m) for m in paper["mechanisms"][:3])
    hint = tier["prompt_hint"]
    return [
        f"Design an architecture for {modality} {hint}, drawing on {short} ({mechs}).",
        f"I need a modern ML architecture for {modality} {hint}. Recommend a design inspired by {short} and describe it in Gherkin.",
        f"Adapt the core ideas from {paper['title']} to {modality} {hint}.",
    ]


def build_paper_gherkin(
    paper: dict[str, Any],
    modality: str,
    tier: dict[str, Any],
    rng: random.Random,
) -> str:
    family = paper["family"]
    bp = FAMILY_BLUEPRINTS[family]
    short = short_paper_name(paper["title"])
    feat_name = sanitize_feature_name(f"{short} {tier['tier']}")
    stem = rng.choice(bp["stems"])
    objective = rng.choice(bp["objectives"])
    mechs = [format_mech(m) for m in paper["mechanisms"]]
    hybrids = ", ".join(format_mech(h) for h in paper["compatible_hybrids"][:2])
    tier_note = (
        bp["edge_adapt"]
        if tier["tier"] == "edge"
        else bp["frontier_adapt"]
        if tier["tier"] == "frontier"
        else f"use mixed-precision bf16 training with gradient checkpointing and optional {hybrids} extensions"
    )

    lines = [
        f"@family:{family} @refs:{paper['hf_id']} @mode:adaptation @target:{tier['tier']}",
        f"Feature: {feat_name}",
        f"  {short}-inspired {family.replace('_', ' ')} architecture for {modality}",
        "",
        "  Background:",
        f"    Given the task is {modality}",
        f"    And {tier['constraint_line']}",
        f"    And the core inductive bias is {paper['inductive_bias']}",
        "",
        "  Scenario: Input stem and representation",
        f"    When raw inputs enter the model",
        f"    Then {stem}",
        "",
        f"  Scenario: Core {short} backbone",
        "    When representations flow through the main blocks",
        f"    Then the block integrates {mechs[0]}",
    ]
    for m in mechs[1:]:
        lines.append(f"    And {m} refines feature routing and stability")

    lines.extend([
        "",
        "  Scenario: Training objective",
        "    When optimizing end-to-end parameters",
        f"    Then training minimizes {objective}",
        "",
        "  Scenario: Tradeoffs and scaling",
        f"    Given deployment or scaling constraints shift for {modality}",
        "    When adapting capacity or latency",
        f"    Then {tier_note}",
    ])
    return "\n".join(lines)


def build_hybrid_gherkin(
    recipe: dict[str, Any],
    paper_a: dict[str, Any],
    paper_b: dict[str, Any],
    tier: dict[str, Any],
) -> str:
    refs = f"{paper_a['hf_id']},{paper_b['hf_id']}"
    fam = recipe["families"][0]
    feat_name = f"{recipe['name']}{tier['tier'].title().replace('_', '')}"
    lines = [
        f"@family:{fam} @refs:{refs} @mode:hybrid @target:{tier['tier']}",
        f"Feature: {feat_name}",
        f"  Cross-paper hybrid for {recipe['task']} combining {short_paper_name(paper_a['title'])} and {short_paper_name(paper_b['title'])}",
        "",
        "  Background:",
        f"    Given the task is {recipe['task']}",
        f"    And {tier['constraint_line']}",
        f"    And complementary biases combine {paper_a['inductive_bias']} with {paper_b['inductive_bias']}",
        "",
        "  Scenario: Hybrid backbone integration",
        "    When inputs enter the unified pipeline",
        f"    Then {recipe['mechanisms'][0]}",
    ]
    for mech in recipe["mechanisms"][1:]:
        lines.append(f"    And {mech}")
    lines.extend([
        "",
        "  Scenario: Tradeoffs and scaling",
        "    Given changing compute or memory budgets",
        "    When tuning the hybrid balance",
        f"    Then {recipe['tradeoff']}",
    ])
    return "\n".join(lines)


def make_chat_row(user_prompt: str, gherkin: str, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": gherkin},
        ],
        "meta": meta,
    }


def main() -> int:
    if not PAPERS_PATH.exists():
        raise FileNotFoundError(f"Missing {PAPERS_PATH}")

    papers = [json.loads(line) for line in PAPERS_PATH.open("r", encoding="utf-8") if line.strip()]
    rng = random.Random(42)

    # Group-aware holdout: hold out ~10% of papers by hf_id for validation
    all_ids = [p["hf_id"] for p in papers]
    rng.shuffle(all_ids)
    val_ids = set(all_ids[: max(8, len(all_ids) // 10)])

    by_family: dict[str, list[dict[str, Any]]] = {}
    for p in papers:
        by_family.setdefault(p["family"], []).append(p)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def add_row(row: dict[str, Any], is_val: bool) -> None:
        key_src = row["messages"][1]["content"] + "\n" + row["messages"][2]["content"]
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            return
        seen_hashes.add(digest)
        (val_rows if is_val else train_rows).append(row)

    # 1. Single-paper adaptations & domain variations across tiers
    for paper in papers:
        bp = FAMILY_BLUEPRINTS[paper["family"]]
        is_val = paper["hf_id"] in val_ids
        for tier in DEPLOYMENT_TIERS:
            modality = rng.choice(bp["modalities"])
            prompts = build_paper_prompts(paper, modality, tier)
            prompt = rng.choice(prompts)
            gherkin = build_paper_gherkin(paper, modality, tier, rng)
            add_row(
                make_chat_row(
                    prompt,
                    gherkin,
                    {
                        "mode": "adaptation",
                        "family": paper["family"],
                        "refs": [paper["hf_id"]],
                        "target": tier["tier"],
                    },
                ),
                is_val=is_val,
            )

    # 2. Cross-paper hybrids
    for recipe in HYBRID_RECIPES:
        fam_a, fam_b = recipe["families"]
        pool_a = by_family.get(fam_a, [])
        pool_b = by_family.get(fam_b, [])
        if not pool_a or not pool_b:
            continue
        for tier in DEPLOYMENT_TIERS:
            # Generate 8 diverse paper pairings per (recipe, tier)
            for _ in range(8):
                pa = rng.choice(pool_a)
                pb = rng.choice(pool_b)
                is_val = (pa["hf_id"] in val_ids) or (pb["hf_id"] in val_ids)
                tmpl = rng.choice(recipe["prompt_templates"])
                prompt = f"{tmpl.format(task=recipe['task'])} Target deployment: {tier['prompt_hint']}."
                gherkin = build_hybrid_gherkin(recipe, pa, pb, tier)
                add_row(
                    make_chat_row(
                        prompt,
                        gherkin,
                        {
                            "mode": "hybrid",
                            "family": fam_a,
                            "refs": [pa["hf_id"], pb["hf_id"]],
                            "target": tier["tier"],
                        },
                    ),
                    is_val=is_val,
                )

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    for path, rows in [(TRAIN_OUT, train_rows), (VAL_OUT, val_rows)]:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write a readable preview
    preview_lines = ["# ML Architecture SFT Preview (Unsloth ChatML + Gherkin Superset)\n"]
    for idx, r in enumerate(train_rows[:4], 1):
        preview_lines.append(f"## Sample {idx} ({r['meta']['mode']} / {r['meta']['family']} / {r['meta']['target']})\n")
        preview_lines.append(f"**User:** {r['messages'][1]['content']}\n")
        preview_lines.append("```gherkin\n" + r["messages"][2]["content"] + "\n```\n")
    PREVIEW_OUT.write_text("\n".join(preview_lines), encoding="utf-8")

    print(f"Train rows: {len(train_rows)} -> {TRAIN_OUT}")
    print(f"Val rows:   {len(val_rows)} -> {VAL_OUT}")
    print(f"Preview:    {PREVIEW_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
