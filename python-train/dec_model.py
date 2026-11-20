"""PyTorch port of the Yumon decoder (`YumonDecBrain`, src/brain/decoder_model.rs).

Covers the features the RunPod decoder configs use: tied and factorized token
embedding (`token_embed_dim`: embed_in / head_down), a frozen JL map on the MLP
input (`jl.site = "ffn"`), N-Grammer layers (src/brain/ngrammer.rs), headwise or
elementwise attention gates, SwiGLU MLPs, interleaved-pair RoPE and RMSNorm
(eps 1e-6). Residual/attention JL maps and relu2 MLPs raise an error.

Weights follow the Rust initializers. JL maps and N-Grammer centroids are drawn
with torch generators from the same seeds, not Rust's StdRng, so they are new
random draws of the same distributions, stored in the checkpoint.
"""
import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROPE_THETA = 10_000.0


@dataclass
class NgramConfig:
    layers: List[int] = field(default_factory=lambda: [0])
    num_clusters: int = 64
    heads: int = 4
    loss_weight: float = 0.25
    seed: int = 1


@dataclass
class DecConfig:
    vocab_size: int
    embed_dim: int
    n_layers: int
    attn_heads: int
    ff_dim: int
    max_seq_len: int
    token_embed_dim: Optional[int] = None
    tie_embeddings: bool = False
    jl_ffn_dim: Optional[int] = None
    jl_from_layer: int = 0
    jl_seed: int = 1
    ngram: Optional[NgramConfig] = None
    gated_attention: str = "none"  # none | headwise | elementwise
    dropout: float = 0.05

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.attn_heads

    @property
    def table_dim(self) -> int:
        return self.token_embed_dim or self.embed_dim

    @classmethod
    def from_code_config(cls, c: dict) -> "DecConfig":
        """From the Rust `CodeConfig` JSON (configs/*.json)."""
        if c.get("architecture", "decoder-only") != "decoder-only":
            raise ValueError(f"only decoder-only configs are supported, got {c.get('architecture')}")
        if c.get("mlp_kind", "swiglu") != "swiglu":
            raise ValueError("relu2 MLPs are not ported")
        jl = c.get("jl")
        maps = [jl] if isinstance(jl, dict) else (jl or [])
        ffn = None
        for m in maps:
            if m.get("site", "none") == "none":
                continue
            if m["site"] != "ffn" or m.get("trainable"):
                raise ValueError(f"only a frozen ffn JL map is ported, got {m}")
            ffn = m
        ng = c.get("ngram")
        return cls(
            vocab_size=c["vocab_size"], embed_dim=c["embed_dim"], n_layers=c["n_layers"],
            attn_heads=c["attn_heads"], ff_dim=c["ff_dim"], max_seq_len=c["max_seq_len"],
            token_embed_dim=c.get("token_embed_dim"), tie_embeddings=c.get("tie_embeddings", False),
            jl_ffn_dim=ffn["dim"] if ffn else None,
            jl_from_layer=ffn.get("from_layer", 0) if ffn else 0,
            jl_seed=ffn.get("seed", 1) if ffn else 1,
            ngram=NgramConfig(**ng) if ng else None,
            gated_attention=c.get("gated_attention", "none"),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DecConfig":
        d = dict(d)
        if d.get("ngram"):
            d["ngram"] = NgramConfig(**d["ngram"])
        return cls(**d)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_tables(seq: int, dim: int, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos/sin [seq, dim/2] of position * theta^(-2i/dim) (RopeTables::new)."""
    i = torch.arange(dim // 2, dtype=torch.float64, device=device)
    pos = torch.arange(seq, dtype=torch.float64, device=device)
    angle = pos[:, None] * ROPE_THETA ** (-(2 * i) / dim)
    return angle.cos().float(), angle.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotates interleaved pairs (x[2i], x[2i+1]) of x [batch, heads, seq, dim] (apply_rope)."""
    b, h, s, d = x.shape
    pairs = x.float().view(b, h, s, d // 2, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    c, sn = cos[:s], sin[:s]
    out = torch.stack([x0 * c - x1 * sn, x0 * sn + x1 * c], dim=-1)
    return out.view(b, h, s, d).to(x.dtype)


def linear(i: int, o: int, std: Optional[float] = None) -> nn.Linear:
    """Bias-free linear. Default init is U(-1/sqrt(i), 1/sqrt(i)), as Burn's LinearConfig."""
    layer = nn.Linear(i, o, bias=False)
    if std is not None:
        nn.init.normal_(layer.weight, 0.0, std)
    return layer


class SwiGLU(nn.Module):
    """w2(silu(w1 x) * w3 x), N(0, 0.02) init (model.rs MLP)."""

    def __init__(self, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.w1 = linear(d_in, hidden, 0.02)
        self.w3 = linear(d_in, hidden, 0.02)
        self.w2 = linear(hidden, d_out, 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: DecConfig, layer: int):
        super().__init__()
        w, heads, hd = cfg.embed_dim, cfg.attn_heads, cfg.head_dim
        self.heads = heads
        self.attn_norm = RMSNorm(w)
        self.q, self.k, self.v = linear(w, w), linear(w, w), linear(w, w)
        self.o = linear(heads * hd, w)
        self.ffn_norm = RMSNorm(w)
        gate_w = {"none": 0, "headwise": heads, "elementwise": heads * hd}[cfg.gated_attention]
        self.gate = linear(w, gate_w) if gate_w else None
        mlp_in = w
        if cfg.jl_ffn_dim is not None and layer >= cfg.jl_from_layer:
            mlp_in = cfg.jl_ffn_dim
            g = torch.Generator().manual_seed(cfg.jl_seed + layer)
            r = torch.randn(w, mlp_in, generator=g) / math.sqrt(mlp_in)  # N(0, 1/K), frozen
            self.register_buffer("jl", r)
        else:
            self.jl = None
        self.mlp = SwiGLU(mlp_in, cfg.ff_dim, w)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, w = x.shape
        n = self.attn_norm(x)
        split = lambda t: t.view(b, s, self.heads, -1).transpose(1, 2)
        q = apply_rope(split(self.q(n)), cos, sin)
        k = apply_rope(split(self.k(n)), cos, sin)
        v = split(self.v(n))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # scale 1/sqrt(head_dim)
        if self.gate is not None:
            attn = attn * torch.sigmoid(split(self.gate(n)))
        x = x + self.o(attn.transpose(1, 2).reshape(b, s, -1))
        m = self.ffn_norm(x)
        if self.jl is not None:
            m = m @ self.jl.to(m.dtype)
        return x + self.mlp(m)


class Ngram(nn.Module):
    """N-Grammer layer (ngrammer.rs): product-quantized cluster ids of the residual,
    bigram (previous id, id) embeddings per head, added back through a zero-init linear."""

    def __init__(self, cfg: NgramConfig, width: int, layer: int):
        super().__init__()
        self.k, self.h = cfg.num_clusters, cfg.heads
        self.dh = width // self.h
        g = torch.Generator().manual_seed(cfg.seed + layer)
        self.centroids = nn.Parameter(torch.randn(self.h, self.k, self.dh, generator=g))
        self.bigrams = nn.Embedding(self.h * (self.k + 1) * self.k, self.dh)
        nn.init.normal_(self.bigrams.weight, 0.0, 0.02)
        self.norm = RMSNorm(self.dh)
        self.out = linear(width, width)
        nn.init.zeros_(self.out.weight)
        self.loss_weight = cfg.loss_weight

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, s, w = x.shape
        with torch.autocast(x.device.type, enabled=False):
            h = x.detach().float().view(b, s, self.h, self.dh)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            h = h.permute(2, 0, 1, 3).reshape(self.h, b * s, self.dh)
            c = self.centroids.float()
            dist = c.detach().pow(2).sum(-1).unsqueeze(1) - 2 * h @ c.detach().transpose(1, 2)
            ids = dist.argmin(-1)  # [heads, rows]
            q = torch.gather(c, 1, ids.unsqueeze(-1).expand(-1, -1, self.dh))
            loss = (q - h).pow(2).mean() * self.loss_weight
            ids = ids.transpose(0, 1).reshape(b, s, self.h)
            prev = torch.cat([torch.full_like(ids[:, :1], self.k), ids[:, :-1]], dim=1)
            off = torch.arange(self.h, device=x.device) * ((self.k + 1) * self.k)
            emb = self.norm(self.bigrams(prev * self.k + ids + off)).reshape(b, s, w)
        return x + self.out(emb.to(x.dtype)), loss


class YumonDec(nn.Module):
    def __init__(self, cfg: DecConfig):
        super().__init__()
        if cfg.embed_dim % cfg.attn_heads or cfg.head_dim % 2:
            raise ValueError("embed_dim must split into attn_heads even-width heads")
        self.cfg = cfg
        t, w = cfg.table_dim, cfg.embed_dim
        self.embedding = nn.Embedding(cfg.vocab_size, t)
        # Tied: the table is also the head, N(0, 0.02). Untied: Burn's default N(0, 1).
        nn.init.normal_(self.embedding.weight, 0.0, 0.02 if cfg.tie_embeddings else 1.0)
        self.embed_in = linear(t, w, 1 / math.sqrt(t)) if t != w else None
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, l) for l in range(cfg.n_layers))
        self.ngram = nn.ModuleDict(
            {str(l): Ngram(cfg.ngram, w, l) for l in cfg.ngram.layers} if cfg.ngram else {})
        self.norm = RMSNorm(w)
        self.head_down = linear(w, t, 1 / math.sqrt(w)) if cfg.tie_embeddings and t != w else None
        self.token_head = None if cfg.tie_embeddings else nn.Linear(w, cfg.vocab_size)
        cos, sin = rope_tables(cfg.max_seq_len, cfg.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Logits [batch, seq, vocab] (fp32) and the N-Grammer centroid loss.
        Right-padded rows only: attention is causal, so PAD keys follow every real query."""
        x = self.embedding(tokens)
        if self.embed_in is not None:
            x = self.embed_in(x)
        x = self.dropout(x)
        aux = x.new_zeros((), dtype=torch.float32)
        for l, block in enumerate(self.blocks):
            if str(l) in self.ngram:
                x, loss = self.ngram[str(l)](x)
                aux = aux + loss
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)
        if self.token_head is not None:
            return self.token_head(x).float(), aux
        if self.head_down is not None:
            x = self.head_down(x)
        return (x @ self.embedding.weight.to(x.dtype).t()).float(), aux

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def generate(model: YumonDec, prompt_ids: List[int], max_tokens: int, temperature: float = 0.9,
             top_k: int = 10, generator: Optional[torch.Generator] = None) -> List[int]:
    """Top-k sampling like `generate_with` (temperature 0.9, k 10), stopping at EOS/PAD
    or the context. Returns only the new ids."""
    device = next(model.parameters()).device
    ids = list(prompt_ids)
    out: List[int] = []
    for _ in range(max_tokens):
        if len(ids) >= model.cfg.max_seq_len:
            break
        logits, _ = model(torch.tensor([ids], device=device))
        top, idx = (logits[0, -1] / temperature).topk(top_k)
        nxt = int(idx[torch.multinomial(torch.softmax(top, -1).cpu(), 1, generator=generator)])
        if nxt in (0, 2):  # PAD, EOS
            break
        ids.append(nxt)
        out.append(nxt)
    return out
