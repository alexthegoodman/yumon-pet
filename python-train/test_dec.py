"""Tests for the decoder port: batch building, causality and batch invariance.

    python -m pytest test_dec.py      (or: python test_dec.py)
"""
import numpy as np
import torch

from dec_data import Cache, PAD, build_batch
from dec_model import (
    DcaConfig, DecConfig, EngramConfig, LoopConfig, NgramConfig, SomGrid, SomKey,
    YumonDec, apply_rope, rope_tables,
)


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


def seekbird_tiny_config() -> DecConfig:
    return DecConfig(
        vocab_size=97, embed_dim=32, n_layers=6, attn_heads=4, ff_dim=48, max_seq_len=40,
        token_embed_dim=16, tie_embeddings=True, attention="selective",
        gated_attention="elementwise",
        ngram=NgramConfig(layers=[1], num_clusters=16, heads=4, loss_weight=0.25, seed=1,
                          torus=[4, 4], sigma=[2.0, 0.5], sigma_until=0.25),
        engram=EngramConfig(layers=[2], max_ngram=4, heads=2, head_dim=8, table_rows=64,
                            kernel=4, seed=0, som=[SomKey(order=3, coarsen=2)]),
        loop=LoopConfig(core=[3, 5], passes=3, inject="none"),
        dca=DcaConfig(k=4, prelude=True),
        dropout=0.0,
    )


def test_seekbird_config_and_causal_batch_invariant():
    import json, os
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "decoder-base", "yumon-seekbird-selective.json")
    with open(cfg_path) as f:
        full_cfg = DecConfig.from_code_config(json.load(f))
    assert full_cfg.attention == "selective"
    assert full_cfg.ngram and full_cfg.ngram.torus == [8, 8]
    assert full_cfg.engram and len(full_cfg.engram.som) == 2
    assert full_cfg.loop and full_cfg.loop.core == [3, 5] and full_cfg.loop.passes == 3
    assert full_cfg.dca and full_cfg.dca.k == 4 and full_cfg.dca.prelude

    torch.manual_seed(0)
    model = YumonDec(seekbird_tiny_config()).eval()
    tokens = torch.randint(3, 97, (4, 32))
    with torch.no_grad():
        full, _ = model(tokens)
        for r in range(4):
            alone, _ = model(tokens[r:r + 1])
            assert torch.allclose(alone[0], full[r], atol=1e-5), f"row {r} differs alone"
        later = tokens.clone()
        later[:, 16:] = torch.randint(3, 97, (4, 16))
        changed, _ = model(later)
        assert torch.allclose(changed[:, :16], full[:, :16], atol=1e-5), "later tokens changed earlier logits"
        assert not torch.allclose(changed[:, 16:], full[:, 16:]), "test change had no effect"


def test_seekbird_training_and_som_schedule():
    torch.manual_seed(0)
    model = YumonDec(seekbird_tiny_config())
    ng = model.ngram["1"]
    assert abs(ng.sigma_at(0.0) - 2.0) < 1e-6
    assert abs(ng.sigma_at(0.25) - 0.5) < 1e-6
    assert abs(ng.sigma_at(1.0) - 0.5) < 1e-6
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, eps=1e-7, weight_decay=0.01)
    tokens = torch.randint(3, 97, (4, 24))
    losses = []
    for step in range(25):
        logits, aux = model(tokens[:, :-1], progress=step / 25.0)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 97), tokens[:, 1:].reshape(-1))
        opt.zero_grad(); (loss + aux).backward(); opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] - 0.5


def test_grad_checkpoint_matches_uncheckpointed():
    tokens = torch.randint(3, 97, (3, 24))
    grads_ref = None
    logits_ref = None
    aux_ref = None
    for mode in ("none", "loop", "all"):
        torch.manual_seed(0)
        model = YumonDec(seekbird_tiny_config()).train()
        logits, aux = model(tokens[:, :-1], progress=0.1, grad_checkpoint=mode)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 97), tokens[:, 1:].reshape(-1)) + aux
        loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        if mode == "none":
            logits_ref, aux_ref, grads_ref = logits.detach(), aux.detach(), grads
        else:
            assert torch.allclose(logits.detach(), logits_ref, atol=1e-5), f"{mode} logits mismatch"
            assert torch.allclose(aux.detach(), aux_ref, atol=1e-5), f"{mode} aux mismatch"
            assert grads.keys() == grads_ref.keys(), f"{mode} grad keys mismatch"
            for n in grads_ref:
                assert torch.allclose(grads[n], grads_ref[n], atol=1e-4, rtol=1e-4), f"{mode} grad mismatch on {n}"


def test_grad_accum_matches_full_batch():
    torch.manual_seed(0)
    tokens = torch.randint(3, 97, (4, 20))
    targets = tokens[:, 1:].clone()
    targets[0, 10:] = PAD  # unequal supervised counts per micro-batch

    torch.manual_seed(1)
    m_full = YumonDec(seekbird_tiny_config()).train()
    logits, aux = m_full(tokens[:, :-1], progress=0.2)
    loss_full = torch.nn.functional.cross_entropy(logits.reshape(-1, 97), targets.reshape(-1), ignore_index=PAD) + aux
    loss_full.backward()
    grads_full = {n: p.grad.clone() for n, p in m_full.named_parameters() if p.grad is not None}

    torch.manual_seed(1)
    m_acc = YumonDec(seekbird_tiny_config()).train()
    step_sup = int((targets != PAD).sum())
    step_tok = int((tokens[:, :-1] != PAD).sum())
    for s in (0, 2):
        sub_tok, sub_tgt = tokens[s:s + 2, :-1], targets[s:s + 2]
        sup = int((sub_tgt != PAD).sum())
        tok = int((sub_tok != PAD).sum())
        w_ce = sup / step_sup
        w_aux = tok / step_tok
        lo, au = m_acc(sub_tok, progress=0.2)
        ce = torch.nn.functional.cross_entropy(lo.reshape(-1, 97), sub_tgt.reshape(-1), ignore_index=PAD)
        (ce * w_ce + au * w_aux).backward()
    for n, g in grads_full.items():
        ga = dict(m_acc.named_parameters())[n].grad
        assert torch.allclose(ga, g, atol=1e-4, rtol=1e-4), f"grad accum mismatch on {n}"


def test_train_dec_resume_and_grad_accum():
    import json, os, subprocess, sys, tempfile
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cfg_path = os.path.join(root, "configs", "decoder-base", "yumon-newbird-t4.json")
    cache_path = os.path.join(root, "training-cache", "massive-512-4x", "pretrain", "samples.bin")
    if not (os.path.exists(cfg_path) and os.path.exists(cache_path)):
        return
    with open(cfg_path) as f:
        cfg = json.load(f)
    # Use a tiny copy of the config so the CPU resume test completes in seconds.
    cfg.update(vocab_size=8192, token_embed_dim=32, embed_dim=32, n_layers=6, attn_heads=4, ff_dim=64,
               engram={"layers": [3], "max_ngram": 4, "heads": 2, "head_dim": 8, "table_rows": 64,
                       "kernel": 4, "seed": 0, "som": [{"order": 3, "coarsen": 2}]},
               ngram={"layers": [1], "num_clusters": 16, "heads": 4, "loss_weight": 0.25, "seed": 1,
                      "torus": [4, 4], "sigma": [2.0, 0.5], "sigma_until": 0.25},
               loop={"core": [3, 5], "passes": 2, "inject": "none"},
               dca={"k": 4, "prelude": True},
               batch_size=4, epochs=1)
    train_py = os.path.join(os.path.dirname(__file__), "train_dec.py")
    with tempfile.TemporaryDirectory() as td:
        tmp_cfg = os.path.join(td, "cfg.json")
        out_dir = os.path.join(td, "out")
        with open(tmp_cfg, "w") as f:
            json.dump(cfg, f)
        base = [sys.executable, train_py, "--config", tmp_cfg, "--root", root, "--out", out_dir,
                "--device", "cpu", "--precision", "fp32", "--batch-size", "2", "--grad-accum", "2",
                "--grad-checkpoint", "loop", "--limit-samples", "64", "--log-every", "1",
                "--gen-every", "999", "--val-every", "999"]
        r1 = subprocess.run(base + ["--max-steps", "2"], capture_output=True, text=True, check=True)
        assert "micro-batch 2 x grad_accum 2 = 4" in r1.stdout, r1.stdout
        assert os.path.exists(os.path.join(out_dir, "checkpoint.pt"))
        r2 = subprocess.run(base + ["--max-steps", "4"], capture_output=True, text=True, check=True)
        assert "Resumed from step 2" in r2.stdout, r2.stdout
        assert "Done: step 4, 2 steps this run" in r2.stdout, r2.stdout
        ckpt = torch.load(os.path.join(out_dir, "checkpoint.pt"), map_location="cpu", weights_only=False)
        assert ckpt["step"] == 4 and ckpt["effective_batch_size"] == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
