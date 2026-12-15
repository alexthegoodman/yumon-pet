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
    p.add_argument("--batch-size", type=int, help="override batch_size")
    p.add_argument("--epochs", type=int, help="override epochs")
    p.add_argument("--precision", choices=["bf16", "fp32"], default=None,
                   help="bf16 autocast (default on CUDA) or fp32 (default on CPU)")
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


def top3_correct(logits: torch.Tensor, targets: torch.Tensor) -> int:
    """Supervised targets among the three highest logits (ties prefer lower ids, as in Rust)."""
    mask = targets != PAD
    lg, tg = logits[mask], targets[mask]
    score = lg.gather(1, tg[:, None])
    ids = torch.arange(lg.shape[1], device=lg.device)[None]
    ahead = (lg > score) | ((lg == score) & (ids < tg[:, None]))
    return int((ahead.sum(1) < 3).sum())


@torch.no_grad()
def evaluate(model, cache, idx, sep, cfg, batch_size, device, amp):
    """Held-out (loss, top3, tokens) in batches of `batch_size`, plus the loss of the first
    three held-out rows run one at a time and in one batch (they must agree)."""
    model.eval()
    nll, correct, tokens = 0.0, 0, 0
    for s in range(0, len(idx), batch_size):
        ids, tgt, sup = build_batch(cache, idx[s:s + batch_size], sep, cfg.max_seq_len)
        if sup == 0:
            continue
        ids, tgt = torch.from_numpy(ids).to(device), torch.from_numpy(tgt).to(device)
        with amp():
            logits, _ = model(ids)
        flat = logits.reshape(-1, logits.shape[-1])
        nll += float(F.cross_entropy(flat, tgt.reshape(-1), ignore_index=PAD, reduction="sum"))
        correct += top3_correct(flat, tgt.reshape(-1))
        tokens += sup

    def rows_loss(groups):
        total, count = 0.0, 0
        for g in groups:
            ids, tgt, sup = build_batch(cache, g, sep, cfg.max_seq_len)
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
    return nll / max(tokens, 1), correct / max(tokens, 1), tokens, b1, batched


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


def main():
    args = parse_args()
    with open(args.config) as f:
        code_cfg = json.load(f)
    if code_cfg.get("curriculum") or code_cfg.get("docs") or code_cfg.get("blt"):
        raise SystemExit("curriculum/docs/blt configs are not ported; use a full Pet text cache config")
    for key in ("adaptive_loss", "adaptive_depth", "optimizer", "init_checkpoint"):
        if code_cfg.get(key):
            raise SystemExit(f"config key {key!r} is not ported")
    cfg = DecConfig.from_code_config(code_cfg)
    batch_size = args.batch_size or code_cfg["batch_size"]
    epochs = args.epochs or code_cfg["epochs"]
    first_lr, last_lr = code_cfg["first_lr"], code_cfg["last_lr"]
    seed = code_cfg["seed"]
    out = args.out or code_cfg["out_dir"]
    os.makedirs(out, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = args.precision or ("bf16" if device.type == "cuda" else "fp32")
    amp = (lambda: torch.autocast(device.type, dtype=torch.bfloat16)) if precision == "bf16" \
        else (lambda: torch.autocast(device.type, enabled=False))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name()}, torch {torch.__version__}, precision {precision}")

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
    steps_per_epoch = math.ceil(len(train_idx) / batch_size)
    total_steps = epochs * steps_per_epoch
    print(f"{len(train_idx):,} training / {len(val_idx):,} held-out samples, batch {batch_size}, "
          f"{steps_per_epoch:,} steps per epoch, {epochs} epochs, shuffle {shuffle}")

    torch.manual_seed(seed % 2**63)
    model = YumonDec(cfg).to(device)
    print(f"Decoder: {model.param_count() / 1e6:.2f}M parameters (frozen JL maps are buffers, not counted)")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=first_lr, betas=(0.9, 0.999), eps=1e-7, weight_decay=0.01)

    step = 0
    ckpt_path = os.path.join(out, "checkpoint.pt")
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"Resumed from step {step:,}")
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({"model": cfg.to_dict(), "code_config": code_cfg, "batch_size": batch_size,
                   "epochs": epochs}, f, indent=2)
    fwd = torch.compile(model) if args.compile else model

    train_csv = Csv(os.path.join(out, "train.csv"), ["step", "loss", "avg_loss", "lr", "top3", "entropy"])
    val_csv = Csv(os.path.join(out, "val.csv"), ["step", "val_loss", "val_top3", "tokens", "val_b1", "val_b1_batched"])
    gen_path = os.path.join(out, "inference_log.txt")

    def save():
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        torch.save(model.state_dict(), os.path.join(out, "model.pt"))

    def validate():
        loss, top3, tokens, b1, batched = evaluate(model, cache, val_idx, sep, cfg, batch_size, device, amp)
        print(f"val_loss {loss:.4f} val_top3 {top3 * 100:.2f}% over {tokens} held-out tokens "
              f"(first 3 rows one at a time {b1:.4f}, batched {batched:.4f})")
        val_csv.row(step, loss, top3, tokens, b1, batched)
        if abs(b1 - batched) > 0.05:
            print(f"WARNING: held-out rows score {b1:.4f} alone but {batched:.4f} batched: rows are mixing")

    model.train()
    start, start_step = time.time(), step
    while step < total_steps:
        epoch, batch = divmod(step, steps_per_epoch)
        order = (np.random.default_rng(seed + epoch).permutation(train_idx) if shuffle else train_idx)
        loss_sum, top3_sum, sup_sum, batches = 0.0, 0, 0, 0
        for batch in range(batch, steps_per_epoch):
            if args.max_steps and step >= args.max_steps:
                break
            progress = step / total_steps
            lr = first_lr + (last_lr - first_lr) * progress
            for group in opt.param_groups:
                group["lr"] = lr
            ids, tgt, sup = build_batch(cache, order[batch * batch_size:(batch + 1) * batch_size], sep, cfg.max_seq_len)
            if sup == 0:
                step += 1
                continue
            ids = torch.from_numpy(ids).to(device, non_blocking=True)
            tgt = torch.from_numpy(tgt).to(device, non_blocking=True)
            with amp():
                logits, aux = fwd(ids, progress=progress)
            flat = logits.reshape(-1, logits.shape[-1])
            ce = F.cross_entropy(flat, tgt.reshape(-1), ignore_index=PAD)
            opt.zero_grad(set_to_none=True)
            (ce + aux).backward()
            for p in params:  # Burn clips each gradient tensor on its own
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_([p], 1.0)
            opt.step()
            step += 1

            ce_val = float(ce.detach())
            correct = top3_correct(flat.detach(), tgt.reshape(-1))
            loss_sum += ce_val; top3_sum += correct; sup_sum += sup; batches += 1
            if step % args.log_every == 0 or step == total_steps:
                with torch.no_grad():
                    lp = torch.log_softmax(logits.detach(), -1)
                    ent = -(lp.exp() * lp).sum(-1)
                    real = ids != PAD
                    entropy = float(ent[real].mean())
                rate = (step - start_step) / max(time.time() - start, 1e-9)
                print(f"epoch {epoch + 1}/{epochs} batch {batch + 1}/{steps_per_epoch} loss {ce_val:.4f} "
                      f"avg {loss_sum / batches:.4f} lr {lr:.2e} entropy {entropy:.4f} top3 {correct / sup * 100:.2f}% "
                      f"avg_top3 {top3_sum / max(sup_sum, 1) * 100:.2f}% ({rate:.1f} steps/s)", flush=True)
                train_csv.row(step, ce_val, loss_sum / batches, lr, correct / sup, entropy)
            if step % args.gen_every == 0:
                title = f"epoch {epoch + 1}/{epochs} batch {batch + 1}/{steps_per_epoch} | avg_loss {loss_sum / batches:.4f}"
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


if __name__ == "__main__":
    main()
