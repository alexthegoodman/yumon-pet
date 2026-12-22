"""PyTorch port of the Yumon decoder (`YumonDecBrain`, src/brain/decoder_model.rs).

Covers the features the Rust decoder configs use: tied and factorized token
embedding (`token_embed_dim`: embed_in / head_down), a frozen JL map on the MLP
input (`jl.site = "ffn"`), N-Grammer layers with optional SOM torus
(src/brain/ngrammer.rs), Engram layers with optional SOM heads (src/brain/engram.rs),
headwise or elementwise attention gates, Flash or Selective attention
(src/brain/selective_attn.rs), Looped depth sharing (src/brain/looped.rs),
DeepCrossAttention (src/brain/dca.rs), SwiGLU MLPs, interleaved-pair RoPE and
RMSNorm (eps 1e-6). Residual/attention JL maps and relu2 MLPs raise an error.

Weights follow the Rust initializers. Engram hash multipliers use an exact port
of Rust's `StdRng` (ChaCha12) so `export_burn.py` -> `import_torch_dec` matches
the Rust model bit-for-bit on token hashes.
"""
import math
import struct
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

ROPE_THETA = 10_000.0
PAD_TOKEN = 0


@dataclass
class NgramConfig:
    layers: List[int] = field(default_factory=lambda: [0])
    num_clusters: int = 64
    heads: int = 4
    loss_weight: float = 0.25
    seed: int = 1
    torus: Optional[List[int]] = None
    sigma: Optional[List[float]] = None
    sigma_until: Optional[float] = None


@dataclass
class SomKey:
    order: int
    coarsen: int = 1


@dataclass
class EngramConfig:
    layers: List[int] = field(default_factory=lambda: [1])
    max_ngram: int = 3
    heads: int = 8
    head_dim: int = 16
    table_rows: int = 40960
    kernel: int = 4
    seed: int = 0
    som: List[SomKey] = field(default_factory=list)


@dataclass
class LoopConfig:
    core: List[int]
    passes: int = 2
    inject: str = "add_norm"  # none | add | add_norm


@dataclass
class DcaConfig:
    k: int
    prelude: bool = False
    score_norm: bool = True


@dataclass
class MtpConfig:
    depth: int = 2
    loss_weight: float = 0.3

    def __post_init__(self):
        if self.depth < 1:
            raise ValueError(f"mtp.depth must be >= 1, got {self.depth}")
        if self.loss_weight < 0.0:
            raise ValueError(f"mtp.loss_weight must be >= 0, got {self.loss_weight}")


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
    attention: str = "flash"       # flash | selective
    engram: Optional[EngramConfig] = None
    loop: Optional[LoopConfig] = None
    dca: Optional[DcaConfig] = None
    mtp: Optional[MtpConfig] = None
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
        eg = c.get("engram")
        lp = c.get("loop")
        dc = c.get("dca")
        mt = c.get("mtp")
        return cls(
            vocab_size=c["vocab_size"], embed_dim=c["embed_dim"], n_layers=c["n_layers"],
            attn_heads=c["attn_heads"], ff_dim=c["ff_dim"], max_seq_len=c["max_seq_len"],
            token_embed_dim=c.get("token_embed_dim"), tie_embeddings=c.get("tie_embeddings", False),
            jl_ffn_dim=ffn["dim"] if ffn else None,
            jl_from_layer=ffn.get("from_layer", 0) if ffn else 0,
            jl_seed=ffn.get("seed", 1) if ffn else 1,
            ngram=NgramConfig(**ng) if ng else None,
            gated_attention=c.get("gated_attention", "none"),
            attention=c.get("attention", "flash"),
            engram=_parse_engram(eg) if eg else None,
            loop=LoopConfig(**lp) if lp else None,
            dca=DcaConfig(**dc) if dc else None,
            mtp=MtpConfig(**mt) if mt else None,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DecConfig":
        d = dict(d)
        if d.get("ngram"):
            d["ngram"] = NgramConfig(**d["ngram"])
        if d.get("engram"):
            d["engram"] = _parse_engram(d["engram"])
        if d.get("loop"):
            d["loop"] = LoopConfig(**d["loop"])
        if d.get("dca"):
            d["dca"] = DcaConfig(**d["dca"])
        if d.get("mtp"):
            d["mtp"] = MtpConfig(**d["mtp"])
        return cls(**d)


def _parse_engram(d: dict) -> EngramConfig:
    d = dict(d)
    if d.get("som"):
        d["som"] = [s if isinstance(s, SomKey) else SomKey(**s) for s in d["som"]]
    return EngramConfig(**d)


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


def causal_selective_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Selective attention (arXiv:2410.02703, src/brain/selective_attn.rs)."""
    _, _, seq, dim = q.shape
    scale = dim ** -0.5
    q32, k32, v32 = q.float(), k.float(), v.float()
    scores = torch.matmul(q32, k32.transpose(-2, -1)) * scale
    if seq > 2:
        s_raw = scores[:, 0, :, :]  # [batch, seq, seq]
        # Strictly lower-triangular with column 0 (BOS) zeroed.
        s_mask = torch.tril(torch.ones((seq, seq), device=q.device, dtype=torch.float32), diagonal=-1)
        s_mask[:, 0] = 0.0
        f = (F.relu(s_raw) * s_mask).cumsum(dim=1)
        scores = scores - f.unsqueeze(1)
    if seq > 1:
        future = torch.triu(torch.ones((seq, seq), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(future, -1e9)
    return torch.matmul(F.softmax(scores, dim=-1), v32).to(q.dtype)


class Block(nn.Module):
    def __init__(self, cfg: DecConfig, layer: int):
        super().__init__()
        w, heads, hd = cfg.embed_dim, cfg.attn_heads, cfg.head_dim
        self.heads = heads
        self.attn_kind = cfg.attention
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

    def _attend_and_mlp(self, x_base: torch.Tensor, nq: torch.Tensor, nk: torch.Tensor, nv: torch.Tensor,
                        cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, s, _ = nq.shape
        split = lambda t: t.view(b, s, self.heads, -1).transpose(1, 2)
        q = apply_rope(split(self.q(nq)), cos, sin)
        k = apply_rope(split(self.k(nk)), cos, sin)
        v = split(self.v(nv))
        if self.attn_kind == "selective":
            attn = causal_selective_attention(q, k, v)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # scale 1/sqrt(head_dim)
        if self.gate is not None:
            attn = attn * torch.sigmoid(split(self.gate(nq)))
        attn_out = self.o(attn.transpose(1, 2).reshape(b, s, -1))
        m = self.ffn_norm(x_base + attn_out)
        if self.jl is not None:
            m = m @ self.jl.to(m.dtype)
        return attn_out, self.mlp(m)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = self.attn_norm(x)
        attn_out, mlp_out = self._attend_and_mlp(x, n, n, n, cos, sin)
        return x + attn_out + mlp_out

    def forward_dca(self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor,
                    cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """DCA block (dca.rs): returns attention + MLP (the new stack entry)."""
        attn_out, mlp_out = self._attend_and_mlp(
            xq, self.attn_norm(xq), self.attn_norm(xk), self.attn_norm(xv), cos, sin)
        return attn_out + mlp_out


class SomGrid:
    """2D torus lattice for N-Grammer SOM centroids and Engram SOM heads (ngrammer.rs)."""

    def __init__(self, heads: int, rows: int, cols: int):
        self.heads = heads
        self.rows = rows
        self.cols = cols

    @property
    def clusters(self) -> int:
        return self.rows * self.cols

    def dist2(self, a: int, b: int) -> float:
        dr = abs(a // self.cols - b // self.cols)
        dr = min(dr, self.rows - dr)
        dc = abs(a % self.cols - b % self.cols)
        dc = min(dc, self.cols - dc)
        return float(dr * dr + dc * dc)

    def coarse_map(self, f: int) -> Tuple[List[int], int]:
        cols = self.cols // f
        cells = (self.rows // f) * cols
        m = [((i // self.cols) // f) * cols + (i % self.cols) // f for i in range(self.clusters)]
        m.append(cells)  # som_bos
        return m, cells

    def kernel_table(self, sigma: float, device: torch.device) -> torch.Tensor:
        k = self.clusters
        d2 = torch.tensor([[self.dist2(i, j) for j in range(k)] for i in range(k)], dtype=torch.float64)
        w = torch.exp(-d2 / (2.0 * sigma * sigma))
        return (w / w.sum(dim=-1, keepdim=True)).float().to(device)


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
        self.grid = SomGrid(cfg.heads, cfg.torus[0], cfg.torus[1]) if cfg.torus else None
        self.sigma = cfg.sigma
        self.sigma_until = cfg.sigma_until

    def sigma_at(self, progress: float) -> Optional[float]:
        if self.grid is None:
            return None
        start, end = self.sigma if self.sigma is not None else (max(self.grid.rows, self.grid.cols) / 2.0, 0.5)
        until = self.sigma_until if self.sigma_until is not None else 0.5
        t = min(max(progress / until, 0.0), 1.0)
        return start * (end / start) ** t

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                progress: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, w = x.shape
        with torch.autocast(x.device.type, enabled=False):
            h = x.detach().float().view(b, s, self.h, self.dh)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
            h = h.permute(2, 0, 1, 3).reshape(self.h, b * s, self.dh)
            c = self.centroids.float()
            dist = c.detach().pow(2).sum(-1).unsqueeze(1) - 2 * h @ c.detach().transpose(1, 2)
            ids = dist.argmin(-1)  # [heads, rows]
            if self.grid is None:
                q = torch.gather(c, 1, ids.unsqueeze(-1).expand(-1, -1, self.dh))
                sq_err = (q - h).pow(2)
                if mask is not None:
                    m = mask.float().reshape(1, b * s, 1)
                    denom = (m.sum() * self.h).clamp(min=1.0)
                    loss = (sq_err.mean(-1, keepdim=True) * m).sum() / denom * self.loss_weight
                else:
                    loss = sq_err.mean() * self.loss_weight
            else:
                sigma = self.sigma_at(progress)
                d = (h.pow(2).sum(-1, keepdim=True) + c.pow(2).sum(-1).unsqueeze(1)
                     - 2 * h @ c.transpose(1, 2)) / self.dh
                kernel = self.grid.kernel_table(sigma, x.device)
                w_som = kernel[ids]  # [heads, rows, k]
                per_row = (w_som * d).sum(-1)  # [heads, rows]
                if mask is not None:
                    m = mask.float().reshape(1, b * s)
                    denom = (m.sum() * self.h).clamp(min=1.0)
                    loss = (per_row * m).sum() / denom * self.loss_weight
                else:
                    loss = per_row.mean() * self.loss_weight
            ids_bsh = ids.transpose(0, 1).reshape(b, s, self.h)
            prev = torch.cat([torch.full_like(ids_bsh[:, :1], self.k), ids_bsh[:, :-1]], dim=1)
            off = torch.arange(self.h, device=x.device) * ((self.k + 1) * self.k)
            emb = self.norm(self.bigrams(prev * self.k + ids_bsh + off)).reshape(b, s, w)
        return x + self.out(emb.to(x.dtype)), loss, ids_bsh


def _rotl32(v: int, n: int) -> int:
    return ((v << n) | (v >> (32 - n))) & 0xFFFFFFFF


def _quarter_round(x: List[int], a: int, b: int, c: int, d: int) -> None:
    x[a] = (x[a] + x[b]) & 0xFFFFFFFF; x[d] = _rotl32(x[d] ^ x[a], 16)
    x[c] = (x[c] + x[d]) & 0xFFFFFFFF; x[b] = _rotl32(x[b] ^ x[c], 12)
    x[a] = (x[a] + x[b]) & 0xFFFFFFFF; x[d] = _rotl32(x[d] ^ x[a], 8)
    x[c] = (x[c] + x[d]) & 0xFFFFFFFF; x[b] = _rotl32(x[b] ^ x[c], 7)


class _RustStdRng:
    """Exact port of `rand 0.8.5`'s `StdRng::seed_from_u64` (PCG32 + ChaCha12) and `gen_range(0..n)`."""

    def __init__(self, seed: int):
        state = seed & 0xFFFFFFFFFFFFFFFF
        key_bytes = bytearray()
        for _ in range(8):
            state = (state * 6364136223846793005 + 11634580027462260723) & 0xFFFFFFFFFFFFFFFF
            xorshifted = (((state >> 18) ^ state) >> 27) & 0xFFFFFFFF
            rot = (state >> 59) & 0x1F
            val = ((xorshifted >> rot) | (xorshifted << ((32 - rot) & 31))) & 0xFFFFFFFF
            key_bytes.extend(struct.pack("<I", val))
        self.key = list(struct.unpack("<8I", key_bytes))
        self.counter = 0
        self.buf: List[int] = []
        self.idx = 16

    def _refill(self) -> None:
        init = [
            0x61707865, 0x3320646E, 0x79622D32, 0x6B206574,
            *self.key,
            self.counter & 0xFFFFFFFF, (self.counter >> 32) & 0xFFFFFFFF, 0, 0,
        ]
        x = list(init)
        for _ in range(6):
            _quarter_round(x, 0, 4, 8, 12); _quarter_round(x, 1, 5, 9, 13)
            _quarter_round(x, 2, 6, 10, 14); _quarter_round(x, 3, 7, 11, 15)
            _quarter_round(x, 0, 5, 10, 15); _quarter_round(x, 1, 6, 11, 12)
            _quarter_round(x, 2, 7, 8, 13); _quarter_round(x, 3, 4, 9, 14)
        self.buf = [(x[i] + init[i]) & 0xFFFFFFFF for i in range(16)]
        self.counter += 1
        self.idx = 0

    def next_u32(self) -> int:
        if self.idx >= 16:
            self._refill()
        v = self.buf[self.idx]
        self.idx += 1
        return v

    def next_u64(self) -> int:
        lo = self.next_u32()
        hi = self.next_u32()
        return lo | (hi << 32)

    def gen_range_u64(self, high: int) -> int:
        if high <= 1:
            return 0
        lz = 64 - high.bit_length()
        zone = ((high << lz) - 1) & 0xFFFFFFFFFFFFFFFF
        while True:
            prod = self.next_u64() * high
            hi = prod >> 64
            lo = prod & 0xFFFFFFFFFFFFFFFF
            if lo <= zone:
                return hi


def _next_prime(after: int) -> int:
    n = after + 1
    while True:
        if n >= 2 and all(n % d != 0 for d in range(2, math.isqrt(n) + 1)):
            return n
        n += 1


def _next_power_of_two(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def engram_primes(cfg: EngramConfig) -> List[List[int]]:
    p = cfg.table_rows - 1
    total_heads = (cfg.max_ngram - 1) * cfg.heads
    out = []
    for _ in cfg.layers:
        layer_primes = []
        for _ in range(total_heads):
            p = _next_prime(p)
            layer_primes.append(p)
        out.append(layer_primes)
    return out


class Engram(nn.Module):
    """Engram layer (src/brain/engram.rs): hashed token n-grams + optional SOM cluster
    n-grams, gated memory read, and causal depthwise conv."""

    def __init__(self, cfg: EngramConfig, width: int, vocab: int, layer: int,
                 primes: List[int], grid: Optional[SomGrid]):
        super().__init__()
        self.max_ngram = cfg.max_ngram
        self.heads = cfg.heads
        self.kernel = cfg.kernel
        bound = 0x7FFFFFFF // _next_power_of_two(vocab)
        rng = _RustStdRng((cfg.seed + 10007 * layer) & 0xFFFFFFFFFFFFFFFF)
        high = max(bound // 2, 1)
        self.multipliers = [rng.gen_range_u64(high) * 2 + 1 for _ in range(cfg.max_ngram)]
        self.primes = list(primes)
        self.offsets = []
        rows = 0
        for p in primes:
            self.offsets.append(rows)
            rows += p

        self.som_heads = []
        self.som_history = max((k.order - 1 for k in cfg.som), default=0) if cfg.som else 0
        self.som_bos = grid.clusters if grid is not None else 0
        if cfg.som:
            if grid is None:
                raise ValueError("engram.som requires ngram.torus")
            for k in cfg.som:
                cmap, cells = grid.coarse_map(k.coarsen)
                space = (cells + 1) ** k.order
                size = space if space <= cfg.table_rows else _next_prime(cfg.table_rows - 1)
                dense = size == space
                for ng_head in range(grid.heads):
                    self.som_heads.append((k.order, ng_head, cmap, cells + 1, size, dense, rows))
                    rows += size
        for i, (_, _, cmap, _, _, _, _) in enumerate(self.som_heads):
            self.register_buffer(f"som_map_{i}", torch.tensor(cmap, dtype=torch.long), persistent=False)

        memory = (len(primes) + len(self.som_heads)) * cfg.head_dim
        self.table = nn.Embedding(rows, cfg.head_dim)
        nn.init.normal_(self.table.weight, 0.0, 1.0)
        self.key_proj = linear(memory, width)
        self.value_proj = linear(memory, width)
        nn.init.zeros_(self.value_proj.weight)
        self.key_norm = RMSNorm(width)
        self.query_norm = RMSNorm(width)
        self.conv_norm = RMSNorm(width)
        cbound = 1.0 / math.sqrt(cfg.kernel)
        self.conv = nn.Parameter(torch.empty(cfg.kernel, width).uniform_(-cbound, cbound))
        self.width = width

    def _hash_ids(self, tokens: torch.Tensor) -> torch.Tensor:
        b, s = tokens.shape
        n = self.max_ngram
        prev = torch.full((b, n - 1), PAD_TOKEN, dtype=torch.long, device=tokens.device)
        full = torch.cat([prev, tokens.long()], dim=1)
        shifted = [full[:, n - 1 - k : n - 1 - k + s] * self.multipliers[k] for k in range(n)]
        heads = []
        mix = shifted[0]
        for order in range(2, n + 1):
            mix = mix ^ shifted[order - 1]
            for j in range(self.heads):
                head = (order - 2) * self.heads + j
                p = self.primes[head]
                heads.append((mix % p) + self.offsets[head])
        return torch.stack(heads, dim=2)

    def _som_ids(self, codes: torch.Tensor) -> torch.Tensor:
        b, s, _ = codes.shape
        hist = self.som_history
        prev = torch.full((b, hist, codes.shape[2]), self.som_bos, dtype=torch.long, device=codes.device)
        full = torch.cat([prev, codes.long()], dim=1)
        out = []
        for i, (order, ng_head, _, base, size, dense, offset) in enumerate(self.som_heads):
            cmap = getattr(self, f"som_map_{i}")
            cells = cmap[full[:, :, ng_head]]
            key = cells[:, hist:]
            radix = 1
            for k in range(1, order):
                radix *= base
                key = key + cells[:, hist - k : hist - k + s] * radix
            if not dense:
                key = key % size
            out.append(key + offset)
        return torch.stack(out, dim=2)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor,
                codes: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, s, w = x.shape
        ids = self._hash_ids(tokens)
        if self.som_heads:
            if codes is None:
                raise ValueError("Engram SOM heads require N-Grammer cluster ids")
            ids = torch.cat([ids, self._som_ids(codes)], dim=2)
        memory = self.table(ids).reshape(b, s, -1)
        key = self.key_norm(self.key_proj(memory))
        query = self.query_norm(x)
        # Compute gate in FP32 to avoid FP16 overflow on dot products over wide dims.
        gate = (key.float() * query.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.width)
        gate = torch.sigmoid(gate.sign() * gate.abs().clamp(min=1e-6).sqrt()).to(x.dtype)
        value = self.value_proj(memory) * gate

        d = self.max_ngram
        hist = (self.kernel - 1) * d
        normed = F.pad(self.conv_norm(value), (0, 0, hist, 0))
        conv = normed[:, :s, :] * self.conv[0]
        for j in range(1, self.kernel):
            conv = conv + normed[:, j * d : j * d + s, :] * self.conv[j]
        return x + value + F.silu(conv)


def loop_steps(looped: Optional[LoopConfig], n_layers: int) -> List[Tuple[int, int]]:
    """List of (layer, pass_idx) in execution order (src/brain/looped.rs)."""
    if looped is None:
        return [(l, 0) for l in range(n_layers)]
    a, b = looped.core
    out = [(l, 0) for l in range(a)]
    for p in range(looped.passes):
        out.extend((l, p) for l in range(a, b + 1))
    out.extend((l, 0) for l in range(b + 1, n_layers))
    return out


def loop_inject(mode: str, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    if mode == "none":
        return x
    if mode == "add":
        return x + e
    if mode == "add_norm":
        rms = lambda t: torch.sqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        target = rms(x)
        y = x + e
        return y * (target / rms(y))
    raise ValueError(f"bad loop inject {mode!r}")


class DcaGrn(nn.Module):
    """One GRN-v3 mix over the DCA residual stack (src/brain/dca.rs)."""

    def __init__(self, cfg: DcaConfig, width: int):
        super().__init__()
        slots = 2 + int(cfg.prelude) + cfg.k
        b = torch.ones(slots, width)
        if cfg.prelude:
            b[1].zero_()
        self.b = nn.Parameter(b)
        self.w = nn.Parameter(torch.empty(width).normal_(0.0, 1e-3))

    def mix(self, g: torch.Tensor, g_hat: torch.Tensor) -> torch.Tensor:
        score = F.relu((g_hat * self.w).sum(dim=-1, keepdim=True))
        weights = self.b.to(g.dtype) + score
        return (g * weights).sum(dim=2)


class DcaStack:
    """Residual stream as separate entries (src/brain/dca.rs)."""

    def __init__(self, x: torch.Tensor, cfg: DcaConfig):
        self.cfg = cfg
        self.input = x
        self.prelude: Optional[torch.Tensor] = None
        self.middle: Optional[torch.Tensor] = None
        self.recent: deque = deque()
        self.total = x

    def sum(self) -> torch.Tensor:
        return self.total

    def update(self, nxt: torch.Tensor) -> None:
        delta = nxt - self.total
        if self.recent:
            self.recent[0] = self.recent[0] + delta
        else:
            self.input = self.input + delta
        self.total = nxt

    def pin_prelude(self) -> None:
        if self.cfg.prelude:
            self.prelude = self.total

    def push(self, out: torch.Tensor) -> None:
        self.total = self.total + out
        self.recent.appendleft(out)
        if len(self.recent) > self.cfg.k:
            old = self.recent.pop()
            self.middle = old if self.middle is None else (self.middle + old)

    def stacked(self) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros_like(self.input)
        entries = [self.input]
        if self.cfg.prelude:
            entries.append(self.prelude if self.prelude is not None else z)
        entries.append(self.middle if self.middle is not None else z)
        entries.extend(self.recent[i] if i < len(self.recent) else z for i in range(self.cfg.k))
        g = torch.stack(entries, dim=2)
        if self.cfg.score_norm:
            g_hat = g * torch.rsqrt(g.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(g.dtype)
        else:
            g_hat = g
        return g, g_hat


class MtpModule(nn.Module):
    """One sequential DeepSeek-V3 Multi-Token Prediction (MTP) step.

    Takes the previous un-normed hidden state h_{k-1} [B, L, D] and the embedded
    future token x_{t+k} [B, L, D], applies RMSNorm to each, concatenates and
    projects 2D -> D, then runs one transformer Block. The returned hidden state
    h_k feeds both the shared output head (predicting x_{t+k+1}) and step k+1.
    """

    def __init__(self, cfg: DecConfig, layer: int):
        super().__init__()
        w = cfg.embed_dim
        self.h_norm = RMSNorm(w)
        self.e_norm = RMSNorm(w)
        self.proj = linear(2 * w, w)
        self.block = Block(cfg, layer)

    def forward(self, h_prev: torch.Tensor, e_future: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.proj(torch.cat([self.h_norm(h_prev), self.e_norm(e_future)], dim=-1))
        return self.block(x, cos, sin)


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
        grid = SomGrid(cfg.ngram.heads, cfg.ngram.torus[0], cfg.ngram.torus[1]) if (cfg.ngram and cfg.ngram.torus) else None
        if cfg.engram:
            primes = engram_primes(cfg.engram)
            self.engram = nn.ModuleDict({
                str(l): Engram(cfg.engram, w, cfg.vocab_size, l, primes[i], grid)
                for i, l in enumerate(cfg.engram.layers)
            })
        else:
            self.engram = nn.ModuleDict()
        self._steps = loop_steps(cfg.loop, cfg.n_layers)
        self.dca = nn.ModuleList(
            [DcaGrn(cfg.dca, w) for _ in range(3 * len(self._steps) + 1)]
        ) if cfg.dca else nn.ModuleList()
        self.norm = RMSNorm(w)
        self.head_down = linear(w, t, 1 / math.sqrt(w)) if cfg.tie_embeddings and t != w else None
        self.token_head = None if cfg.tie_embeddings else nn.Linear(w, cfg.vocab_size)
        self.mtp = nn.ModuleList(
            [MtpModule(cfg, cfg.n_layers + k) for k in range(cfg.mtp.depth)]
        ) if cfg.mtp else nn.ModuleList()
        cos, sin = rope_tables(cfg.max_seq_len, cfg.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _should_checkpoint(self, layer: int, grad_checkpoint: str) -> bool:
        if not self.training or grad_checkpoint == "none":
            return False
        if grad_checkpoint == "all":
            return True
        if grad_checkpoint == "loop":
            if self.cfg.loop is None:
                return False
            a, b = self.cfg.loop.core
            return a <= layer <= b
        raise ValueError(f"bad grad_checkpoint mode {grad_checkpoint!r} (expected none, loop, or all)")

    def _lm_head(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        if self.token_head is not None:
            return self.token_head(x).float()
        if self.head_down is not None:
            x = self.head_down(x)
        return (x @ self.embedding.weight.to(x.dtype).t()).float()

    def forward(self, tokens: torch.Tensor, progress: float = 1.0,
                grad_checkpoint: str = "none",
                mtp_targets: Optional[torch.Tensor] = None):
        """Logits [batch, seq, vocab] (fp32) and the N-Grammer centroid loss.
        When `mtp_targets` [batch, seq] is supplied and `cfg.mtp` is set, also returns
        a fp32 tensor [depth] of summed cross-entropy per extra MTP depth (k = 1..depth,
        predicting tokens[t+1+k] = mtp_targets[t+k] when both mtp_targets[t] and
        mtp_targets[t+k] are non-PAD).
        Right-padded rows only: attention is causal, so PAD keys follow every real query.
        grad_checkpoint: 'none' | 'loop' | 'all' (uses non-reentrant checkpointing on blocks)."""
        emb_raw = self.embedding(tokens)
        if self.embed_in is not None:
            emb_raw = self.embed_in(emb_raw)
        x = self.dropout(emb_raw)
        aux = x.new_zeros((), dtype=torch.float32)
        mask = (tokens != PAD_TOKEN) if self.ngram else None
        codes: Optional[torch.Tensor] = None
        stack = DcaStack(x, self.cfg.dca) if self.cfg.dca else None
        prelude: Optional[torch.Tensor] = None

        for i, (layer, pass_idx) in enumerate(self._steps):
            if pass_idx == 0:
                if str(layer) in self.ngram:
                    cur = stack.sum() if stack is not None else x
                    nxt, loss, codes = self.ngram[str(layer)](cur, mask=mask, progress=progress)
                    aux = aux + loss
                    if stack is not None:
                        stack.update(nxt)
                    else:
                        x = nxt
                if str(layer) in self.engram:
                    cur = stack.sum() if stack is not None else x
                    nxt = self.engram[str(layer)](cur, tokens, codes)
                    if stack is not None:
                        stack.update(nxt)
                    else:
                        x = nxt
            block = self.blocks[layer]
            use_ckpt = self._should_checkpoint(layer, grad_checkpoint)
            if stack is not None:
                if self.cfg.loop and self.cfg.loop.core[0] == layer and pass_idx == 0:
                    stack.pin_prelude()
                g, g_hat = stack.stacked()
                xq = self.dca[3 * i].mix(g, g_hat)
                xk = self.dca[3 * i + 1].mix(g, g_hat)
                xv = self.dca[3 * i + 2].mix(g, g_hat)
                if use_ckpt:
                    out = grad_ckpt(block.forward_dca, xq, xk, xv, self.rope_cos, self.rope_sin,
                                    use_reentrant=False)
                else:
                    out = block.forward_dca(xq, xk, xv, self.rope_cos, self.rope_sin)
                stack.push(out)
            else:
                if self.cfg.loop and layer == self.cfg.loop.core[0]:
                    if pass_idx == 0:
                        if self.cfg.loop.passes > 1 and self.cfg.loop.inject != "none":
                            prelude = x
                    elif prelude is not None:
                        x = loop_inject(self.cfg.loop.inject, x, prelude)
                if use_ckpt:
                    x = grad_ckpt(block, x, self.rope_cos, self.rope_sin, use_reentrant=False)
                else:
                    x = block(x, self.rope_cos, self.rope_sin)

        if stack is not None:
            g, g_hat = stack.stacked()
            x = self.dca[-1].mix(g, g_hat)
        logits = self._lm_head(x)
        if mtp_targets is None:
            return logits, aux
        if not self.mtp:
            raise ValueError("mtp_targets passed to model configured without mtp")
        if mtp_targets.shape != tokens.shape:
            raise ValueError(f"mtp_targets shape {tuple(mtp_targets.shape)} != tokens shape {tuple(tokens.shape)}")

        mtp_sums = []
        h_prev = x
        seq_len = tokens.shape[1]
        for k, module in enumerate(self.mtp, start=1):
            if seq_len <= k:
                mtp_sums.append(aux.new_zeros(()))
                continue
            h_in = h_prev[:, :seq_len - k]
            e_future = self.dropout(emb_raw[:, k:seq_len])
            if self._should_checkpoint(self.cfg.n_layers + k - 1, grad_checkpoint):
                h_next = grad_ckpt(module, h_in, e_future, self.rope_cos, self.rope_sin,
                                   use_reentrant=False)
            else:
                h_next = module(h_in, e_future, self.rope_cos, self.rope_sin)
            tgt_k = mtp_targets[:, k:seq_len]
            valid_k = (mtp_targets[:, :seq_len - k] != PAD_TOKEN) & (tgt_k != PAD_TOKEN)
            masked_tgt_k = torch.where(valid_k, tgt_k, PAD_TOKEN)
            logits_k = self._lm_head(h_next)
            nll_k = F.cross_entropy(logits_k.reshape(-1, logits_k.shape[-1]),
                                    masked_tgt_k.reshape(-1),
                                    ignore_index=PAD_TOKEN,
                                    reduction="sum")
            mtp_sums.append(nll_k)
            h_prev = h_next
        return logits, aux, torch.stack(mtp_sums)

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
        if device.type == "xla":
            # Fixed-length input avoids recompiling XLA on every generated token.
            padded = ids + [0] * (model.cfg.max_seq_len - len(ids))
            logits, _ = model(torch.tensor([padded], device=device))
            step_logits = logits[0, len(ids) - 1]
        else:
            logits, _ = model(torch.tensor([ids], device=device))
            step_logits = logits[0, -1]
        top, idx = (step_logits / temperature).topk(top_k)
        nxt = int(idx[torch.multinomial(torch.softmax(top, -1).cpu(), 1, generator=generator)])
        if nxt in (0, 2):  # PAD, EOS
            break
        ids.append(nxt)
        out.append(nxt)
    return out
