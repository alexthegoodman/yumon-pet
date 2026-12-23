"""Train the Yumon decoder in PyTorch from a Rust decoder config (configs/*.json).

Same cache, tokenizer, batches, schedule and optimizer settings as `train_code` on a
full Pet text cache (src/brain/train.rs): AdamW (weight decay 0.01, eps 1e-7, each
gradient tensor clipped to norm 1.0 like Burn's GradientClipping::Norm), learning
rate linear from first_lr to last_lr over all steps, embedding dropout 0.05, loss =
mean CE over supervised tokens + the N-Grammer centroid loss.

    python train_dec.py --config ../configs/yumon-dec-base-pretrain-jl-ffn64-ngram-gated-runpod.json --root ..

Writes to the config's out_dir (or --out): checkpoint.pt (resume), model.pt +
config.json + tokenizer.json (inference, see generate_dec.py), train.csv, val.csv,
inference_log.txt. `val_b1` in val.csv scores a few held-out rows one at a time; it
must match val_loss on the same rows, so a row-mixing kernel bug shows up at once.
"""
import argparse
import csv
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dec_data import BOS, EOS, LANGUAGE_SEPARATOR, PAD, build_batch, load_cache, split
from dec_model import DecConfig, YumonDec, generate

EVAL_PROMPTS = [
    "Should I start a business?", "What is the universe?", "How do plants grow?",
    "Tell me about friendship.", "What should I do today?", "Do you love God?",
    "Tell me about the future.",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="Rust decoder config JSON")
    p.add_argument("--root", default=".", help="directory the config's cache/tokenizer paths are relative to")
    p.add_argument("--out", help="output directory (default: config out_dir)")
    p.add_argument("--batch-size", type=int, help="override micro batch_size")
    p.add_argument("--grad-accum", type=int, default=1,
                   help="gradient accumulation micro-batches per optimizer step (default: 1)")
    p.add_argument("--grad-checkpoint", choices=["none", "loop", "all"], default="none",
                   help="activation checkpointing mode: none, loop (core layers only), or all blocks")
    p.add_argument("--epochs", type=int, help="override epochs")
    p.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto",
                   help="auto (fp16 on SM<8.0 CUDA like T4, bf16 on SM>=8.0/TPU, fp32 on CPU), fp16, bf16, or fp32")
    p.add_argument("--device", choices=["auto", "tpu", "cuda", "cpu"], default="auto",
                   help="accelerator to use (default: auto-detect TPU, then CUDA, else CPU)")
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--gen-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--max-steps", type=int, help="stop after this many steps (smoke runs)")
    p.add_argument("--limit-samples", type=int, help="read only the first N cache samples (smoke runs)")
    return p.parse_args()


def resolve_tokenizer(root: str, path: str) -> str:
    path = os.path.join(root, path)
    return os.path.join(path, "tokenizer.json") if os.path.isdir(path) else path


class Csv:
    def __init__(self, path: str, header):
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(header)

    def row(self, *values):
        self.w.writerow(values)
        self.f.flush()


def _try_tpu(explicit: bool = False):
    """Return (device, torch_xla, xm) if a TPU is available (or requested), else (None, None, None)."""
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
    except ImportError:
        if explicit:
            raise SystemExit("--device tpu requested, but torch_xla is not installed")
        return None, None, None

    if not explicit:
        pjrt = os.environ.get("PJRT_DEVICE", "").upper()
        tpu_devs = []
        if hasattr(xm, "get_xla_supported_devices"):
            try:
                tpu_devs = xm.get_xla_supported_devices("TPU") or []
            except Exception:
                tpu_devs = []
        if pjrt != "TPU" and not tpu_devs:
            return None, None, None

    dev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    if not explicit and hasattr(xm, "xla_device_hw"):
        try:
            if xm.xla_device_hw(dev) != "TPU":
                return None, None, None
        except Exception:
            pass
    return dev, torch_xla, xm


def select_device(requested: str = "auto"):
    """Select (device, torch_xla_or_None, xm_or_None) with TPU -> CUDA -> CPU priority."""
    if requested == "tpu":
        return _try_tpu(explicit=True)
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is not available")
        return torch.device("cuda"), None, None
    if requested == "cpu":
        return torch.device("cpu"), None, None

    tpu_dev, torch_xla, xm = _try_tpu(explicit=False)
    if tpu_dev is not None:
        return tpu_dev, torch_xla, xm
    return torch.device("cuda" if torch.cuda.is_available() else "cpu"), None, None


def top3_correct_tensor(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Supervised targets among the three highest logits (ties prefer lower ids, as in Rust)."""
    mask = targets != PAD
    safe_tg = torch.where(mask, targets, 0)
    score = logits.gather(1, safe_tg[:, None])
    ids = torch.arange(logits.shape[1], device=logits.device)[None]
    ahead = (logits > score) | ((logits == score) & (ids < safe_tg[:, None]))
    return ((ahead.sum(1) < 3) & mask).sum()


def top3_correct(logits: torch.Tensor, targets: torch.Tensor) -> int:
    return int(top3_correct_tensor(logits, targets))


def mtp_valid_counts(targets: np.ndarray, depth: int):
    """Per-depth count of supervised (t, t+k) pairs for k = 1..depth."""
    seq_len = targets.shape[1]
    return [
        int(((targets[:, :-k] != PAD) & (targets[:, k:] != PAD)).sum()) if seq_len > k else 0
        for k in range(1, depth + 1)
    ]


@torch.no_grad()
def evaluate(model, cache, idx, sep, cfg, batch_size, device, amp):
    """Held-out (loss, top3, tokens, b1, batched, val_mtp) in batches of `batch_size`, plus
    the loss of the first three held-out rows run one at a time and in one batch (they must agree)."""
    model.eval()
    trim = device.type != "xla"
    use_mtp = cfg.mtp is not None
    nll, correct, tokens = 0.0, 0, 0
    mtp_nll = [0.0] * cfg.mtp.depth if use_mtp else []
    mtp_cnt = [0] * cfg.mtp.depth if use_mtp else []
    for s in range(0, len(idx), batch_size):
        ids_np, tgt_np, sup = build_batch(cache, idx[s:s + batch_size], sep, cfg.max_seq_len, trim=trim)
        if sup == 0:
            continue
        ids, tgt = torch.from_numpy(ids_np).to(device), torch.from_numpy(tgt_np).to(device)
        with amp():
            if use_mtp:
                logits, _, mtp_sums = model(ids, mtp_targets=tgt)
            else:
                logits, _ = model(ids)
        flat = logits.reshape(-1, logits.shape[-1])
        nll += float(F.cross_entropy(flat, tgt.reshape(-1), ignore_index=PAD, reduction="sum"))
        correct += top3_correct(flat, tgt.reshape(-1))
        tokens += sup
        if use_mtp:
            counts = mtp_valid_counts(tgt_np, cfg.mtp.depth)
            sums = mtp_sums.detach().cpu().tolist()
            for k in range(cfg.mtp.depth):
                mtp_nll[k] += sums[k]
                mtp_cnt[k] += counts[k]

    val_mtp = None
    if use_mtp:
        active = [mtp_nll[k] / mtp_cnt[k] for k in range(cfg.mtp.depth) if mtp_cnt[k] > 0]
        val_mtp = sum(active) / len(active) if active else 0.0

    def rows_loss(groups):
        total, count = 0.0, 0
        for g in groups:
            ids, tgt, sup = build_batch(cache, g, sep, cfg.max_seq_len, trim=trim)
            ids, tgt = torch.from_numpy(ids).to(device), torch.from_numpy(tgt).to(device)
            with amp():
                logits, _ = model(ids)
            total += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                           ignore_index=PAD, reduction="sum"))
            count += sup
        return total / max(count, 1)

    first = list(idx[:3])
    b1, batched = rows_loss([[i] for i in first]), rows_loss([first])
    model.train()
    return nll / max(tokens, 1), correct / max(tokens, 1), tokens, b1, batched, val_mtp


@torch.no_grad()
def write_generations(model, tok, sep, path, title, device, amp, seed):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    lines = [f"\n=== {title} ==="]
    for n, prompt in enumerate(EVAL_PROMPTS, 1):
        ids = [BOS] + tok.encode("Human: " + prompt, add_special_tokens=False).ids + sep
        with amp():
            out = generate(model, ids, 200, generator=g)
        reply = tok.decode([t for t in out if t not in (PAD, BOS, EOS)], skip_special_tokens=False)
        lines += [f"[{n}] PROMPT: {prompt}", f"[{n}] REPLY:  {reply}"]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    model.train()
    return lines


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def resolve_precision(requested: str, device: torch.device) -> str:
    if requested != "auto":
        if requested == "bf16" and device.type == "cuda":
            major, minor = torch.cuda.get_device_capability()
            if major < 8:
                print(f"WARNING: --precision bf16 on {torch.cuda.get_device_name()} (SM {major}.{minor}) "
                      f"lacks native BF16 Tensor Cores; consider --precision fp16")
        return requested
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability()
        return "bf16" if major >= 8 else "fp16"
    if device.type == "xla":
        return "bf16"
    return "fp32"


def main():
    args = parse_args()
    if args.grad_accum < 1:
        raise SystemExit("--grad-accum must be >= 1")
    with open(args.config) as f:
        code_cfg = json.load(f)
    if code_cfg.get("curriculum") or code_cfg.get("docs") or code_cfg.get("blt"):
        raise SystemExit("curriculum/docs/blt configs are not ported; use a full Pet text cache config")
    for key in ("adaptive_loss", "adaptive_depth", "optimizer", "init_checkpoint"):
        if code_cfg.get(key):
            raise SystemExit(f"config key {key!r} is not ported")
    cfg = DecConfig.from_code_config(code_cfg)
    batch_size = args.batch_size or code_cfg["batch_size"]
    grad_accum = args.grad_accum
    effective_batch = batch_size * grad_accum
    epochs = args.epochs or code_cfg["epochs"]
    first_lr, last_lr = code_cfg["first_lr"], code_cfg["last_lr"]
    seed = code_cfg["seed"]
    out = args.out or code_cfg["out_dir"]
    os.makedirs(out, exist_ok=True)

    device, torch_xla, xm = select_device(args.device)
    is_xla = device.type == "xla"
    precision = resolve_precision(args.precision, device)
    use_scaler = (device.type == "cuda" and precision == "fp16")
    scaler = make_grad_scaler(enabled=use_scaler)
    if precision == "bf16":
        amp = lambda: torch.autocast(device.type, dtype=torch.bfloat16)
    elif precision == "fp16":
        amp = lambda: torch.autocast(device.type, dtype=torch.float16)
    else:
        amp = lambda: torch.autocast(device.type, enabled=False)
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability()
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name()} (SM {major}.{minor}), torch {torch.__version__}, "
              f"precision {precision}, grad_scaler {use_scaler}, grad_checkpoint {args.grad_checkpoint}")
    elif is_xla:
        xla_ver = getattr(torch_xla, "__version__", "unknown")
        print(f"TPU/XLA: {device}, torch {torch.__version__}, torch_xla {xla_ver}, precision {precision}")
    else:
        print(f"CPU: torch {torch.__version__}, precision {precision}, grad_checkpoint {args.grad_checkpoint}")

    tok_path = resolve_tokenizer(args.root, code_cfg["tokenizer"])
    tok = Tokenizer.from_file(tok_path)
    if tok.get_vocab_size() != cfg.vocab_size:
        raise SystemExit(f"tokenizer has {tok.get_vocab_size()} ids, config vocab_size is {cfg.vocab_size}")
    sep = tok.encode(LANGUAGE_SEPARATOR, add_special_tokens=False).ids
    shutil.copyfile(tok_path, os.path.join(out, "tokenizer.json"))

    cache = load_cache(os.path.join(args.root, code_cfg["cache"]), cfg.max_seq_len, args.limit_samples)
    if cache.meta.get("seed") != seed:
        raise SystemExit("cache seed differs from config seed")
    train_idx, val_idx = split(cache, code_cfg["validation_fraction"], seed)
    if args.limit_samples and len(val_idx) < 3:
        val_idx = train_idx[:16]  # smoke runs only: too few prompts for a real held-out set
    # A difficulty-sorted cache trains in cache order (no shuffle) unless the config says otherwise.
    shuffle = code_cfg.get("shuffle", cache.meta.get("order") is None)
    steps_per_epoch = math.ceil(len(train_idx) / effective_batch)
    total_steps = epochs * steps_per_epoch
    print(f"{len(train_idx):,} training / {len(val_idx):,} held-out samples, "
          f"micro-batch {batch_size} x grad_accum {grad_accum} = {effective_batch}, "
          f"{steps_per_epoch:,} steps per epoch, {epochs} epochs, shuffle {shuffle}")

    torch.manual_seed(seed % 2**63)
    model = YumonDec(cfg).to(device)
    use_mtp = cfg.mtp is not None
    print(f"Decoder: {model.param_count() / 1e6:.2f}M parameters (frozen JL maps are buffers, not counted)")
    if cfg.mhc is not None:
        mhc_params = sum(p.numel() for p in model.mhc.parameters()) + sum(p.numel() for p in model.mhc_out.parameters())
        dca_params = sum(p.numel() for p in model.dca.parameters())
        print(f"mHC: streams={cfg.mhc.streams}, dca_mode={cfg.mhc.dca_mode}, "
              f"sinkhorn_iters={cfg.mhc.sinkhorn_iters}, separate_pre_qkv={cfg.mhc.separate_pre_qkv}, "
              f"mhc={mhc_params / 1e3:.1f}k, dca={dca_params / 1e3:.1f}k params")
    if use_mtp:
        mtp_params = sum(p.numel() for p in model.mtp.parameters())
        print(f"MTP: depth={cfg.mtp.depth} (predicts t+1..t+{cfg.mtp.depth + 1}), "
              f"loss_weight={cfg.mtp.loss_weight}, {mtp_params / 1e6:.2f}M extra params")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=first_lr, betas=(0.9, 0.999), eps=1e-7, weight_decay=0.01)

    step = 0
    ckpt_path = os.path.join(out, "checkpoint.pt")
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu" if is_xla else device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        if use_scaler and "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        prev_eff = state.get("effective_batch_size")
        if prev_eff is not None and prev_eff != effective_batch:
            print(f"WARNING: checkpoint used effective_batch_size={prev_eff}, current run uses {effective_batch}")
        print(f"Resumed from step {step:,}")
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({
            "model": cfg.to_dict(),
            "code_config": code_cfg,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": effective_batch,
            "epochs": epochs,
            "precision": precision,
            "grad_checkpoint": args.grad_checkpoint,
        }, f, indent=2)
    if args.compile and is_xla:
        print("Note: skipping torch.compile on TPU/XLA (XLA compiles the graph natively)")
    fwd = torch.compile(model) if (args.compile and not is_xla) else model

    train_cols = ["step", "loss", "avg_loss", "lr", "top3", "entropy"] + (["mtp_loss"] if use_mtp else [])
    val_cols = ["step", "val_loss", "val_top3", "tokens", "val_b1", "val_b1_batched"] + (["val_mtp"] if use_mtp else [])
    train_csv = Csv(os.path.join(out, "train.csv"), train_cols)
    val_csv = Csv(os.path.join(out, "val.csv"), val_cols)
    gen_path = os.path.join(out, "inference_log.txt")

    def xla_sync():
        if torch_xla is not None:
            if hasattr(torch_xla, "sync"):
                torch_xla.sync()
            else:
                xm.mark_step()

    def save():
        saver = xm.save if is_xla else torch.save
        payload = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "effective_batch_size": effective_batch,
        }
        if use_scaler:
            payload["scaler"] = scaler.state_dict()
        saver(payload, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        saver(model.state_dict(), os.path.join(out, "model.pt"))

    def validate():
        loss, top3, tokens, b1, batched, val_mtp = evaluate(model, cache, val_idx, sep, cfg, batch_size, device, amp)
        mtp_str = f" val_mtp {val_mtp:.4f}" if use_mtp else ""
        print(f"val_loss {loss:.4f}{mtp_str} val_top3 {top3 * 100:.2f}% over {tokens} held-out tokens "
              f"(first 3 rows one at a time {b1:.4f}, batched {batched:.4f})")
        if use_mtp:
            val_csv.row(step, loss, top3, tokens, b1, batched, val_mtp)
        else:
            val_csv.row(step, loss, top3, tokens, b1, batched)
        if abs(b1 - batched) > 0.05:
            print(f"WARNING: held-out rows score {b1:.4f} alone but {batched:.4f} batched: rows are mixing")
        if cfg.mhc is not None and len(val_idx) > 0:
            diag_ids, _, _ = build_batch(cache, list(val_idx[:min(len(val_idx), 4)]), sep, cfg.max_seq_len, trim=not is_xla)
            with amp():
                stats = model.mhc_diagnostics(torch.from_numpy(diag_ids).to(device))
            if stats is not None:
                print(f"  mHC: res_diag={stats['res_diag']:.3f} res_ent={stats['res_ent']:.3f} "
                      f"pre_std={stats['pre_std']:.4f} post_mean={stats['post_mean']:.3f} "
                      f"stream_spread={stats['stream_spread']:.4f}")

    model.train()
    start, start_step = time.time(), step
    trim_train = not is_xla
    while step < total_steps:
        epoch, batch = divmod(step, steps_per_epoch)
        order = (np.random.default_rng(seed + epoch).permutation(train_idx) if shuffle else train_idx)
        loss_acc = torch.zeros((), device=device)
        top3_acc = torch.zeros((), dtype=torch.long, device=device)
        sup_sum, batches = 0, 0
        for batch in range(batch, steps_per_epoch):
            if args.max_steps and step >= args.max_steps:
                break
            progress = step / total_steps
            lr = first_lr + (last_lr - first_lr) * progress
            for group in opt.param_groups:
                group["lr"] = lr
            chunk = order[batch * effective_batch:(batch + 1) * effective_batch]
            micro_batches = []
            step_sup = 0
            step_tok = 0
            step_mtp_counts = [0] * cfg.mtp.depth if use_mtp else []
            for m in range(0, len(chunk), batch_size):
                m_ids, m_tgt, m_sup = build_batch(cache, chunk[m:m + batch_size], sep,
                                                  cfg.max_seq_len, trim=trim_train)
                if m_sup > 0:
                    m_tok = int((m_ids != PAD).sum())
                    micro_batches.append((m_ids, m_tgt, m_sup, m_tok))
                    step_sup += m_sup
                    step_tok += m_tok
                    if use_mtp:
                        c = mtp_valid_counts(m_tgt, cfg.mtp.depth)
                        for k in range(cfg.mtp.depth):
                            step_mtp_counts[k] += c[k]
            if step_sup == 0:
                step += 1
                continue
            opt.zero_grad(set_to_none=True)
            ce_step = torch.zeros((), device=device)
            mtp_step = torch.zeros((), device=device)
            top3_step = torch.zeros((), dtype=torch.long, device=device)
            active_depths = sum(1 for c in step_mtp_counts if c > 0) if use_mtp else 0
            for m_ids, m_tgt, m_sup, m_tok in micro_batches:
                w_ce = m_sup / step_sup
                w_aux = m_tok / max(step_tok, 1)
                ids = torch.from_numpy(m_ids).to(device, non_blocking=True)
                tgt = torch.from_numpy(m_tgt).to(device, non_blocking=True)
                with amp():
                    if use_mtp:
                        logits, aux, mtp_sums = fwd(ids, progress=progress,
                                                    grad_checkpoint=args.grad_checkpoint,
                                                    mtp_targets=tgt)
                    else:
                        logits, aux = fwd(ids, progress=progress, grad_checkpoint=args.grad_checkpoint)
                flat = logits.reshape(-1, logits.shape[-1])
                ce = F.cross_entropy(flat, tgt.reshape(-1), ignore_index=PAD)
                loss = ce * w_ce + aux * w_aux
                if use_mtp and active_depths > 0:
                    mtp_mean_sum = torch.zeros((), device=device, dtype=torch.float32)
                    for k, cnt in enumerate(step_mtp_counts):
                        if cnt > 0:
                            mtp_mean_sum = mtp_mean_sum + mtp_sums[k] / cnt
                    loss = loss + mtp_mean_sum * (cfg.mtp.loss_weight / cfg.mtp.depth)
                    mtp_step = mtp_step + mtp_mean_sum.detach() / active_depths
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                ce_step = ce_step + ce.detach() * w_ce
                top3_step = top3_step + top3_correct_tensor(flat.detach(), tgt.reshape(-1))
            if use_scaler:
                scaler.unscale_(opt)
            for p in params:  # Burn clips each gradient tensor on its own
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_([p], 1.0)
            if use_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            xla_sync()
            step += 1

            loss_acc = loss_acc + ce_step
            top3_acc = top3_acc + top3_step
            sup_sum += step_sup; batches += 1
            need_log = (step % args.log_every == 0 or step == total_steps)
            need_gen = (step % args.gen_every == 0)
            if need_log or need_gen:
                avg_loss_val = float(loss_acc) / batches
                if need_log:
                    ce_val = float(ce_step)
                    correct = int(top3_step)
                    avg_top3_val = int(top3_acc) / max(sup_sum, 1) * 100
                    with torch.no_grad():
                        lp = torch.log_softmax(logits.detach(), -1)
                        ent = -(lp.exp() * lp).sum(-1)
                        real = ids != PAD
                        entropy = float((ent * real).sum() / real.sum().clamp(min=1))
                    rate = (step - start_step) / max(time.time() - start, 1e-9)
                    scale_str = f" scale {scaler.get_scale():.0f}" if use_scaler else ""
                    mtp_val = float(mtp_step) if use_mtp else 0.0
                    mtp_str = f" mtp {mtp_val:.4f}" if use_mtp else ""
                    print(f"epoch {epoch + 1}/{epochs} batch {batch + 1}/{steps_per_epoch} loss {ce_val:.4f} "
                          f"avg {avg_loss_val:.4f}{mtp_str} lr {lr:.2e} entropy {entropy:.4f} top3 {correct / step_sup * 100:.2f}% "
                          f"avg_top3 {avg_top3_val:.2f}%{scale_str} ({rate:.1f} steps/s)", flush=True)
                    if use_mtp:
                        train_csv.row(step, ce_val, avg_loss_val, lr, correct / step_sup, entropy, mtp_val)
                    else:
                        train_csv.row(step, ce_val, avg_loss_val, lr, correct / step_sup, entropy)
                if need_gen:
                    title = f"epoch {epoch + 1}/{epochs} batch {batch + 1}/{steps_per_epoch} | avg_loss {avg_loss_val:.4f}"
                    for line in write_generations(model, tok, sep, gen_path, title, device, amp, seed + step)[:5]:
                        print(line)
            if step % args.val_every == 0:
                validate()
            if step % args.save_every == 0:
                save()
        if args.max_steps and step >= args.max_steps:
            break
    if step % args.val_every:
        validate()
    write_generations(model, tok, sep, gen_path, f"final step {step}", device, amp, seed + step)
    save()
    print(f"Done: step {step:,}, {step - start_step:,} steps this run in {(time.time() - start) / 60:.1f} min; checkpoint in {out}")
    if out.startswith("/content/drive"):
        print("Drive sync note: wait 15-30s or run google.colab.drive.flush_and_unmount() before disconnecting.")


if __name__ == "__main__":
    main()
