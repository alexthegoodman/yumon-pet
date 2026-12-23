"""Tests for the decoder port: batch building, causality and batch invariance.

    python -m pytest test_dec.py      (or: python test_dec.py)
"""
import numpy as np
import torch

from dec_data import Cache, PAD, build_batch
from dec_model import (
    DcaConfig, DecConfig, EngramConfig, LoopConfig, MhcConfig, MtpConfig, NgramConfig, SomGrid, SomKey,
    YumonDec, apply_rope, rope_tables, sinkhorn_knopp,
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


def seekbird_tiny_mtp_config(depth: int = 2, loss_weight: float = 0.3) -> DecConfig:
    cfg = seekbird_tiny_config()
    cfg.mtp = MtpConfig(depth=depth, loss_weight=loss_weight)
    return cfg


def test_mtp_config_and_export_strip():
    import json, os
    from export_burn import burn_state

    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "decoder-base", "yumon-seekbird-tiny-mtp.json")
    with open(cfg_path) as f:
        parsed = DecConfig.from_code_config(json.load(f))
    assert parsed.mtp == MtpConfig(depth=2, loss_weight=0.3)
    assert DecConfig.from_dict(parsed.to_dict()).mtp == MtpConfig(depth=2, loss_weight=0.3)

    for bad in (dict(depth=0, loss_weight=0.3), dict(depth=2, loss_weight=-0.1)):
        try:
            MtpConfig(**bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass

    base = YumonDec(seekbird_tiny_config()).eval()
    with_mtp = YumonDec(seekbird_tiny_mtp_config()).eval()
    assert len(with_mtp.mtp) == 2
    assert set(burn_state(with_mtp.state_dict(), with_mtp.cfg).keys()) == set(
        burn_state(base.state_dict(), base.cfg).keys()
    )
    assert not any(k.startswith("mtp.") for k in burn_state(with_mtp.state_dict(), with_mtp.cfg))


def test_mtp_batch_invariant_and_masking():
    torch.manual_seed(0)
    cfg = seekbird_tiny_mtp_config(depth=2, loss_weight=0.3)
    model = YumonDec(cfg).eval()
    tokens = torch.randint(3, 97, (4, 24))
    targets = torch.zeros_like(tokens)
    # Variable prompt prefixes and right-padding to exercise masking.
    targets[0, 3:18] = tokens[0, 4:19]
    tokens[0, 19:] = PAD
    targets[1, 0:23] = tokens[1, 1:24]
    targets[2, 5:10] = tokens[2, 6:11]
    tokens[2, 11:] = PAD
    targets[3, 1:15] = tokens[3, 2:16]
    tokens[3, 16:] = PAD

    with torch.no_grad():
        logits, aux, mtp_sums = model(tokens, mtp_targets=targets)
        logits_plain, aux_plain = model(tokens)
        assert torch.allclose(logits, logits_plain, atol=1e-6)
        assert torch.allclose(aux, aux_plain, atol=1e-6)
        summed = torch.zeros_like(mtp_sums)
        for r in range(4):
            _, _, s_r = model(tokens[r:r + 1], mtp_targets=targets[r:r + 1])
            summed += s_r
        assert torch.allclose(mtp_sums, summed, atol=1e-4, rtol=1e-4), f"MTP batch mismatch: {mtp_sums} vs {summed}"

        # Causality: changing tokens[>=12] must not affect MTP predictions whose target index < 12.
        t_clean = torch.randint(3, 97, (2, 20))
        t_mod = t_clean.clone()
        t_mod[:, 12:] = torch.randint(3, 97, (2, 8))
        # Supervise only positions where target index t+1+k < 12 (i.e. t+k < 11).
        tg_early = torch.zeros_like(t_clean)
        tg_early[:, 0:11] = t_clean[:, 1:12]
        _, _, s_clean = model(t_clean, mtp_targets=tg_early)
        _, _, s_mod = model(t_mod, mtp_targets=tg_early)
        assert torch.allclose(s_clean, s_mod, atol=1e-4, rtol=1e-4), f"MTP leaked future tokens: {s_clean} vs {s_mod}"

        # Prompt-only masking: if targets[t] == PAD, position t must not contribute even if targets[t+k] != PAD.
        t_p = torch.randint(3, 97, (1, 10))
        tg_p = torch.zeros_like(t_p)
        tg_p[0, 5] = t_p[0, 6]  # only one supervised position at t=5; no valid (t, t+k) pairs for k>=1
        _, _, s_p = model(t_p, mtp_targets=tg_p)
        assert torch.all(s_p == 0.0), f"expected zero MTP loss with no valid pairs, got {s_p}"

        # Short sequences (seq_len <= depth) produce 0 without NaNs.
        t_short = torch.randint(3, 97, (2, 2))
        tg_short = torch.zeros_like(t_short)
        tg_short[:, 0] = t_short[:, 1]
        _, _, s_short = model(t_short, mtp_targets=tg_short)
        assert s_short.shape == (2,) and torch.all(s_short == 0.0)


def test_mtp_grad_checkpoint_and_grad_accum_and_training():
    from train_dec import mtp_valid_counts

    cfg = seekbird_tiny_mtp_config(depth=2, loss_weight=0.3)
    tokens = torch.randint(3, 97, (4, 20))
    targets = torch.zeros_like(tokens)
    targets[0, 2:10] = tokens[0, 3:11]
    targets[1, 0:19] = tokens[1, 1:20]
    targets[2, 4:14] = tokens[2, 5:15]
    targets[3, 0:12] = tokens[3, 1:13]

    # Checkpoint parity (none vs loop vs all) including MTP parameters.
    grads_ref = None
    sums_ref = None
    for mode in ("none", "loop", "all"):
        torch.manual_seed(0)
        m = YumonDec(cfg).train()
        lo, au, ms = m(tokens[:, :-1], progress=0.1, grad_checkpoint=mode, mtp_targets=targets[:, :-1])
        counts = mtp_valid_counts(targets[:, :-1].numpy(), cfg.mtp.depth)
        mtp_loss = sum(ms[k] / counts[k] for k in range(cfg.mtp.depth) if counts[k] > 0) * (cfg.mtp.loss_weight / cfg.mtp.depth)
        ce = torch.nn.functional.cross_entropy(lo.reshape(-1, 97), targets[:, :-1].reshape(-1), ignore_index=PAD)
        (ce + au + mtp_loss).backward()
        grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
        if mode == "none":
            sums_ref, grads_ref = ms.detach(), grads
            assert any(n.startswith("mtp.") for n in grads_ref), "MTP parameters must receive gradients"
        else:
            assert torch.allclose(ms.detach(), sums_ref, atol=1e-5), f"{mode} mtp_sums mismatch"
            assert grads.keys() == grads_ref.keys(), f"{mode} grad keys mismatch"
            for n in grads_ref:
                assert torch.allclose(grads[n], grads_ref[n], atol=1e-4, rtol=1e-4), f"{mode} grad mismatch on {n}"

    # Grad accumulation parity over unequal micro-batches.
    torch.manual_seed(0)
    m_acc = YumonDec(cfg).train()
    sub_tg = targets[:, :-1]
    step_sup = int((sub_tg != PAD).sum())
    step_tok = int((tokens[:, :-1] != PAD).sum())
    step_mtp_counts = mtp_valid_counts(sub_tg.numpy(), cfg.mtp.depth)
    for s in (0, 2):
        tok_s, tg_s = tokens[s:s + 2, :-1], sub_tg[s:s + 2]
        w_ce = int((tg_s != PAD).sum()) / step_sup
        w_aux = int((tok_s != PAD).sum()) / step_tok
        lo, au, ms = m_acc(tok_s, progress=0.1, mtp_targets=tg_s)
        ce = torch.nn.functional.cross_entropy(lo.reshape(-1, 97), tg_s.reshape(-1), ignore_index=PAD)
        mtp_loss = sum(ms[k] / step_mtp_counts[k] for k in range(cfg.mtp.depth) if step_mtp_counts[k] > 0) * (
            cfg.mtp.loss_weight / cfg.mtp.depth
        )
        (ce * w_ce + au * w_aux + mtp_loss).backward()
    for n, g in grads_ref.items():
        ga = dict(m_acc.named_parameters())[n].grad
        assert torch.allclose(ga, g, atol=1e-4, rtol=1e-4), f"MTP grad accum mismatch on {n}"

    # End-to-end optimization reduces both main CE and MTP loss.
    torch.manual_seed(0)
    m_opt = YumonDec(cfg).train()
    opt = torch.optim.AdamW(m_opt.parameters(), lr=3e-3, eps=1e-7, weight_decay=0.01)
    t_seq = torch.randint(3, 97, (4, 24))
    tg_seq = torch.zeros_like(t_seq)
    tg_seq[:, :-1] = t_seq[:, 1:]
    cnts = mtp_valid_counts(tg_seq.numpy(), cfg.mtp.depth)
    ce_hist, mtp_hist = [], []
    for _ in range(30):
        lo, au, ms = m_opt(t_seq, mtp_targets=tg_seq)
        ce = torch.nn.functional.cross_entropy(lo.reshape(-1, 97), tg_seq.reshape(-1), ignore_index=PAD)
        mtp_mean = sum(ms[k] / cnts[k] for k in range(cfg.mtp.depth)) / cfg.mtp.depth
        opt.zero_grad(); (ce + au + cfg.mtp.loss_weight * mtp_mean).backward(); opt.step()
        ce_hist.append(float(ce.detach()))
        mtp_hist.append(float(mtp_mean.detach()))
    assert ce_hist[-1] < ce_hist[0] - 0.5, f"main CE did not drop: {ce_hist[0]} -> {ce_hist[-1]}"
    assert mtp_hist[-1] < mtp_hist[0] - 0.5, f"MTP loss did not drop: {mtp_hist[0]} -> {mtp_hist[-1]}"


def test_train_dec_mtp_smoke_and_resume():
    import csv, json, os, subprocess, sys, tempfile
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cfg_path = os.path.join(root, "configs", "decoder-base", "yumon-seekbird-tiny-mtp.json")
    cache_path = os.path.join(root, "training-cache", "massive-512-4x", "pretrain", "samples.bin")
    if not (os.path.exists(cfg_path) and os.path.exists(cache_path)):
        return
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg.update(vocab_size=8192, token_embed_dim=32, embed_dim=32, n_layers=6, attn_heads=4, ff_dim=64,
               engram={"layers": [2], "max_ngram": 4, "heads": 2, "head_dim": 8, "table_rows": 64,
                       "kernel": 4, "seed": 0, "som": [{"order": 3, "coarsen": 2}]},
               ngram={"layers": [1], "num_clusters": 16, "heads": 4, "loss_weight": 0.25, "seed": 1,
                      "torus": [4, 4], "sigma": [2.0, 0.5], "sigma_until": 0.25},
               loop={"core": [3, 5], "passes": 2, "inject": "none"},
               dca={"k": 4, "prelude": True},
               mtp={"depth": 2, "loss_weight": 0.3},
               batch_size=4, epochs=1)
    train_py = os.path.join(os.path.dirname(__file__), "train_dec.py")
    with tempfile.TemporaryDirectory() as td:
        tmp_cfg = os.path.join(td, "cfg.json")
        out_dir = os.path.join(td, "out")
        with open(tmp_cfg, "w") as f:
            json.dump(cfg, f)
        base = [sys.executable, train_py, "--config", tmp_cfg, "--root", root, "--out", out_dir,
                "--device", "cpu", "--precision", "fp32", "--batch-size", "2", "--grad-accum", "2",
                "--grad-checkpoint", "all", "--limit-samples", "64", "--log-every", "1",
                "--gen-every", "999", "--val-every", "999"]
        r1 = subprocess.run(base + ["--max-steps", "2"], capture_output=True, text=True, check=True)
        assert "MTP: depth=2" in r1.stdout, r1.stdout
        assert " mtp " in r1.stdout, r1.stdout
        r2 = subprocess.run(base + ["--max-steps", "4"], capture_output=True, text=True, check=True)
        assert "Resumed from step 2" in r2.stdout, r2.stdout
        with open(os.path.join(out_dir, "train.csv")) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 4 and "mtp_loss" in rows[0] and float(rows[-1]["mtp_loss"]) > 0
        with open(os.path.join(out_dir, "val.csv")) as f:
            vrows = list(csv.DictReader(f))
        assert len(vrows) == 2 and "val_mtp" in vrows[0] and all(float(r["val_mtp"]) > 0 for r in vrows), vrows


def mhc_tiny_config(dca_mode: str = "per_stream", separate_pre_qkv: bool = True,
                    streams: int = 4, **mhc_kw) -> DecConfig:
    cfg = seekbird_tiny_mtp_config(depth=2, loss_weight=0.3)
    cfg.mhc = MhcConfig(
        streams=streams,
        sinkhorn_iters=20,
        alpha_init=0.01,
        separate_pre_qkv=separate_pre_qkv,
        dca_mode=dca_mode,
        **mhc_kw,
    )
    return cfg


def test_mhc_sinkhorn_and_config_validation():
    import json, os

    torch.manual_seed(0)
    logits = torch.randn(3, 8, 4, 4)
    m = sinkhorn_knopp(logits, iters=20)
    assert m.dtype == torch.float32
    assert torch.all(m >= 0.0)
    assert torch.allclose(m.sum(dim=-1), torch.ones(3, 8, 4), atol=1e-4)
    assert torch.allclose(m.sum(dim=-2), torch.ones(3, 8, 4), atol=1e-4)

    # Large logits must not underflow rows/cols to zero or overflow to NaN/Inf.
    big = torch.randn(2, 4, 4, 4) * 50.0
    mb20 = sinkhorn_knopp(big, iters=20)
    mb50 = sinkhorn_knopp(big, iters=50)
    assert torch.isfinite(mb20).all() and torch.isfinite(mb50).all()
    assert torch.all(mb20 >= 0.0) and torch.allclose(mb20.sum(dim=-2), torch.ones(2, 4, 4), atol=1e-4)
    assert (mb50.sum(dim=-1) - 1.0).abs().max() <= (mb20.sum(dim=-1) - 1.0).abs().max() + 1e-5

    cfg_path = os.path.join(os.path.dirname(__file__), "..", "configs", "decoder-base",
                            "yumon-talkbird-short-tiny-mhc-dca.json")
    with open(cfg_path) as f:
        parsed = DecConfig.from_code_config(json.load(f))
    assert parsed.mhc == MhcConfig(
        streams=4, sinkhorn_iters=20, alpha_init=0.01, separate_pre_qkv=True,
        dca_mode="per_stream", res_diag_init=3.0, init_jitter=0.02,
    )
    assert DecConfig.from_dict(parsed.to_dict()).mhc == parsed.mhc

    for bad in (dict(streams=1), dict(sinkhorn_iters=0), dict(alpha_init=-0.1),
                dict(dca_mode="invalid"), dict(init_jitter=-0.1)):
        try:
            MhcConfig(**bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass

    no_dca = tiny_config(dca=None, mhc=MhcConfig())
    try:
        YumonDec(no_dca)
        raise AssertionError("expected ValueError when mhc is set without dca")
    except ValueError:
        pass


def test_mhc_init_matches_plain_dca():
    """With zero jitter, alpha=0, large res_diag, and uniform b_pre/b_dca, mHC+per_stream DCA matches DCA."""
    base_cfg = seekbird_tiny_config()
    base_cfg.dca = DcaConfig(k=4, prelude=True)
    mhc_cfg = seekbird_tiny_config()
    mhc_cfg.dca = DcaConfig(k=4, prelude=True)
    mhc_cfg.mhc = MhcConfig(
        streams=4, sinkhorn_iters=30, alpha_init=0.0, separate_pre_qkv=True,
        dca_mode="per_stream", res_diag_init=20.0, init_jitter=0.0,
    )

    torch.manual_seed(7)
    m_base = YumonDec(base_cfg).eval()
    torch.manual_seed(7)
    m_mhc = YumonDec(mhc_cfg).eval()

    # Copy shared backbone weights and broadcast DCA weights identically across streams.
    sd_base = m_base.state_dict()
    sd_mhc = m_mhc.state_dict()
    for k, v in sd_base.items():
        if k.startswith("dca."):
            if k.endswith(".b"):
                sd_mhc[k] = v.unsqueeze(0).expand(4, -1, -1).clone()
            elif k.endswith(".w"):
                sd_mhc[k] = v.unsqueeze(0).expand(4, -1).clone()
        elif k in sd_mhc:
            sd_mhc[k] = v.clone()
    m_mhc.load_state_dict(sd_mhc)

    tokens = torch.randint(3, 97, (2, 24))
    with torch.no_grad():
        lo_base, aux_base = m_base(tokens)
        lo_mhc, aux_mhc = m_mhc(tokens)
    assert torch.allclose(lo_mhc, lo_base, atol=1e-4), f"max diff {(lo_mhc - lo_base).abs().max()}"
    assert torch.allclose(aux_mhc, aux_base, atol=1e-5)


def test_mhc_causal_and_batch_invariant():
    for dca_mode in ("per_stream", "shared"):
        for sep_qkv in (True, False):
            torch.manual_seed(0)
            cfg = mhc_tiny_config(dca_mode=dca_mode, separate_pre_qkv=sep_qkv)
            model = YumonDec(cfg).eval()
            tokens = torch.randint(3, 97, (4, 28))
            targets = torch.zeros_like(tokens)
            targets[:, :-1] = tokens[:, 1:]
            with torch.no_grad():
                full, _, mtp_full = model(tokens, mtp_targets=targets)
                for r in range(4):
                    alone, _, _ = model(tokens[r:r + 1], mtp_targets=targets[r:r + 1])
                    assert torch.allclose(alone[0], full[r], atol=1e-5), \
                        f"{dca_mode} sep={sep_qkv} row {r} differs alone"
                later = tokens.clone()
                later[:, 14:] = torch.randint(3, 97, (4, 14))
                changed, _ = model(later)
                assert torch.allclose(changed[:, :14], full[:, :14], atol=1e-5), \
                    f"{dca_mode} sep={sep_qkv} leaked future tokens"
                assert not torch.allclose(changed[:, 14:], full[:, 14:])
                assert torch.isfinite(mtp_full).all()

                diag = model.mhc_diagnostics(tokens)
                assert diag is not None
                assert 0.0 <= diag["res_diag"] <= 1.0
                assert 0.0 <= diag["res_ent"] <= 1.01


def test_mhc_grad_checkpoint_accum_and_training():
    from train_dec import mtp_valid_counts

    for dca_mode in ("per_stream", "shared"):
        cfg = mhc_tiny_config(dca_mode=dca_mode)
        tokens = torch.randint(3, 97, (4, 20))
        targets = torch.zeros_like(tokens)
        targets[0, 2:10] = tokens[0, 3:11]
        targets[1, 0:19] = tokens[1, 1:20]
        targets[2, 4:14] = tokens[2, 5:15]
        targets[3, 0:12] = tokens[3, 1:13]

        grads_ref, logits_ref = None, None
        for mode in ("none", "loop", "all"):
            torch.manual_seed(0)
            m = YumonDec(cfg).train()
            lo, au, ms = m(tokens[:, :-1], progress=0.1, grad_checkpoint=mode, mtp_targets=targets[:, :-1])
            counts = mtp_valid_counts(targets[:, :-1].numpy(), cfg.mtp.depth)
            mtp_loss = sum(ms[k] / counts[k] for k in range(cfg.mtp.depth) if counts[k] > 0) * (
                cfg.mtp.loss_weight / cfg.mtp.depth
            )
            ce = torch.nn.functional.cross_entropy(lo.reshape(-1, 97), targets[:, :-1].reshape(-1), ignore_index=PAD)
            (ce + au + mtp_loss).backward()
            grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
            if mode == "none":
                logits_ref, grads_ref = lo.detach(), grads
                assert any(n.startswith("mhc.") and g.abs().sum() > 0 for n, g in grads_ref.items()), \
                    f"{dca_mode}: mhc params must receive nonzero gradients"
                assert any(n.startswith("mhc_out.") and g.abs().sum() > 0 for n, g in grads_ref.items()), \
                    f"{dca_mode}: mhc_out params must receive nonzero gradients"
                assert any(n.startswith("dca.") and g.abs().sum() > 0 for n, g in grads_ref.items()), \
                    f"{dca_mode}: dca params must receive nonzero gradients"
            else:
                assert torch.allclose(lo.detach(), logits_ref, atol=1e-5)
                assert grads.keys() == grads_ref.keys()
                for n in grads_ref:
                    assert torch.allclose(grads[n], grads_ref[n], atol=1e-4, rtol=1e-4), \
                        f"{dca_mode} {mode} grad mismatch on {n}"

        # Grad accumulation parity.
        torch.manual_seed(0)
        m_acc = YumonDec(cfg).train()
        sub_tg = targets[:, :-1]
        step_sup = int((sub_tg != PAD).sum())
        step_tok = int((tokens[:, :-1] != PAD).sum())
        step_mtp_counts = mtp_valid_counts(sub_tg.numpy(), cfg.mtp.depth)
        for s in (0, 2):
            tok_s, tg_s = tokens[s:s + 2, :-1], sub_tg[s:s + 2]
            w_ce = int((tg_s != PAD).sum()) / step_sup
            w_aux = int((tok_s != PAD).sum()) / step_tok
            lo, au, ms = m_acc(tok_s, progress=0.1, mtp_targets=tg_s)
            ce = torch.nn.functional.cross_entropy(lo.reshape(-1, 97), tg_s.reshape(-1), ignore_index=PAD)
            mtp_loss = sum(ms[k] / step_mtp_counts[k] for k in range(cfg.mtp.depth) if step_mtp_counts[k] > 0) * (
                cfg.mtp.loss_weight / cfg.mtp.depth
            )
            (ce * w_ce + au * w_aux + mtp_loss).backward()
        for n, g in grads_ref.items():
            ga = dict(m_acc.named_parameters())[n].grad
            assert torch.allclose(ga, g, atol=1e-4, rtol=1e-4), f"{dca_mode} grad accum mismatch on {n}"

    # End-to-end training reduces loss and streams diverge from identical start.
    torch.manual_seed(0)
    m_opt = YumonDec(mhc_tiny_config(dca_mode="per_stream")).train()
    opt = torch.optim.AdamW(m_opt.parameters(), lr=3e-3, eps=1e-7, weight_decay=0.01)
    t_seq = torch.randint(3, 97, (4, 24))
    losses = []
    for _ in range(30):
        lo, au = m_opt(t_seq[:, :-1])
        ce = torch.nn.functional.cross_entropy(lo.reshape(-1, 97), t_seq[:, 1:].reshape(-1))
        opt.zero_grad(); (ce + au).backward(); opt.step()
        losses.append(float(ce.detach()))
    assert losses[-1] < losses[0] - 0.5, f"mHC loss did not drop: {losses[0]} -> {losses[-1]}"
    diag = m_opt.mhc_diagnostics(t_seq[:, :-1])
    assert diag["stream_spread"] > 0.0, f"expected streams to diverge, got {diag}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
