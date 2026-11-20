"""Tests for the decoder port: batch building, causality and batch invariance.

    python -m pytest test_dec.py      (or: python test_dec.py)
"""
import numpy as np
import torch

from dec_data import Cache, PAD, build_batch
from dec_model import DecConfig, NgramConfig, YumonDec, apply_rope, rope_tables


def tiny_config(**kw) -> DecConfig:
    base = dict(vocab_size=97, embed_dim=32, n_layers=2, attn_heads=4, ff_dim=48, max_seq_len=40,
                token_embed_dim=16, tie_embeddings=True, jl_ffn_dim=8,
                ngram=NgramConfig(layers=[0], num_clusters=8, heads=4), gated_attention="elementwise",
                dropout=0.0)
    base.update(kw)
    return DecConfig(**base)


def cache_of(samples):
    ids, in_off, in_len, tg_off, tg_len = [], [], [], [], []
    for inp, out in samples:
        in_off.append(len(ids)); in_len.append(len(inp)); ids += inp
        tg_off.append(len(ids)); tg_len.append(len(out)); ids += out
    a = lambda v: np.array(v, np.int64)
    return Cache({}, np.array(ids, np.uint32), a(in_off), a(in_len), a(tg_off), a(tg_len),
                 np.arange(len(samples), dtype=np.uint64))


def test_batch_matches_rust_layout():
    # Prompt [1, 5, 6] + sep [9] + reply [7, 8, 2]; loss from the last prompt token on.
    cache = cache_of([([1, 5, 6], [7, 8, 2]), ([1], [4, 4, 2])])
    ids, tgt, sup = build_batch(cache, [0, 1], [9], 12)
    assert ids.tolist() == [[1, 5, 6, 9, 7, 8, 2], [1, 4, 4, 2, 0, 0, 0]]
    assert tgt.tolist() == [[0, 0, 9, 7, 8, 2, 0], [4, 4, 2, 0, 0, 0, 0]]  # plain text: no separator
    assert sup == 7


def test_batch_truncates_to_context():
    cache = cache_of([(list(range(1, 30)), list(range(40, 60)))])
    ids, tgt, _ = build_batch(cache, [0], [9], 16)
    assert ids.shape == (1, 16) and ids[0, 14] == 9  # prompt cut to 16 - 1 - 1, then sep
    assert tgt[0, 13] == 9 and tgt[0, 14] == 40 and tgt[0, 15] == PAD


def test_rope_rotates_interleaved_pairs():
    cos, sin = rope_tables(4, 4)
    x = torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat(1, 1, 4, 1)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(y[0, 0, 1, :2], torch.tensor([cos[1, 0], sin[1, 0]]))
    assert torch.allclose(y[0, 0, 0], x[0, 0, 0])


def test_causal_and_batch_invariant():
    torch.manual_seed(0)
    model = YumonDec(tiny_config()).eval()
    tokens = torch.randint(3, 97, (5, 40))
    with torch.no_grad():
        full, _ = model(tokens)
        for r in range(5):
            alone, _ = model(tokens[r:r + 1])
            assert torch.allclose(alone[0], full[r], atol=1e-5), f"row {r} differs alone"
        later = tokens.clone()
        later[:, 20:] = torch.randint(3, 97, (5, 20))
        changed, _ = model(later)
        assert torch.allclose(changed[:, :20], full[:, :20], atol=1e-5), "later tokens changed earlier logits"
        assert not torch.allclose(changed[:, 20:], full[:, 20:]), "test change had no effect"


def test_training_step_reduces_loss():
    torch.manual_seed(0)
    model = YumonDec(tiny_config())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, eps=1e-7, weight_decay=0.01)
    tokens = torch.randint(3, 97, (4, 24))
    losses = []
    for _ in range(30):
        logits, aux = model(tokens[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 97), tokens[:, 1:].reshape(-1))
        opt.zero_grad(); (loss + aux).backward(); opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] - 1.0
    blocks = [b for b in model.blocks]
    assert not any(b.jl.requires_grad for b in blocks), "JL maps must stay frozen"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
