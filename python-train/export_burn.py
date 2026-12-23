"""Export a train_dec.py checkpoint for the Rust decoder (YumonDecBrain).

    python export_burn.py --checkpoint <run dir> --out <burn dir>
    cargo run --release --bin import_torch_dec -- <burn dir>     (from yumon-pet/)

Writes into --out:
  torch_weights.pt  state dict renamed to Burn module paths (nn.Linear layout kept;
                    burn-store's PyTorch adapter transposes Linear weights on import)
  metadata.json     DecMetadata for YumonDecBrain::load
  tokenizer.json    copied from the run
  parity.json       token ids and fp32 CPU logits of a few prompts, which
                    import_torch_dec compares against the Burn model
The import bin then writes model.bin next to them, so --out becomes a normal
decoder checkpoint (yumon_portal --checkpoint <burn dir>).
"""
import argparse
import csv
import json
import os
import shutil

import torch
from tokenizers import Tokenizer

from dec_data import BOS, LANGUAGE_SEPARATOR
from dec_model import DecConfig, YumonDec

PARITY_PROMPTS = [
    ("How do plants grow?", "plants grow by taking in water and light."),
    ("Tell me about friendship.", "friends help each other."),
]


def burn_state(sd: dict, cfg: DecConfig) -> dict:
    """PyTorch names -> YumonDecBrain paths. JL maps: only the ffn site is ported, so
    jl[i] is block from_layer + i. N-Grammer / Engram: [i] is the i-th configured layer."""
    ngram_index = {str(l): i for i, l in enumerate(cfg.ngram.layers)} if cfg.ngram else {}
    engram_index = {str(l): i for i, l in enumerate(cfg.engram.layers)} if cfg.engram else {}
    out = {}
    for name, t in sd.items():
        parts = name.split(".")
        if parts[0] == "mtp":
            continue  # training-only MTP heads are not exported to Rust
        if parts[0] == "blocks" and parts[2] == "jl":
            name = f"jl.{int(parts[1]) - cfg.jl_from_layer}.weight"
        elif parts[0] == "blocks" and parts[2] == "gate":
            name = ".".join(["attn_gates", parts[1]] + parts[3:])
        elif parts[0] == "ngram":
            name = ".".join(["ngram", str(ngram_index[parts[1]])] + parts[2:])
        elif parts[0] == "engram":
            name = ".".join(["engram", str(engram_index[parts[1]])] + parts[2:])
        out[name] = t.detach().float().contiguous()
    return out


def last_value(path: str, column: str):
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))
        return float(rows[-1][column]) if rows else None
    except (OSError, KeyError, ValueError):
        return None


def metadata(run: dict, cfg: DecConfig, directory: str) -> dict:
    code = run.get("code_config", {})
    m = {
        "dropout_rate": cfg.dropout, "vocab_size": cfg.vocab_size, "epochs_trained": 0,
        "final_loss": last_value(os.path.join(directory, "train.csv"), "avg_loss") or 0.0,
        "val_loss": last_value(os.path.join(directory, "val.csv"), "val_loss"),
        "batch_size": run.get("batch_size", 1), "training_stage": "Language",
        "embed_dim": cfg.embed_dim, "hidden_units": code.get("hidden_units", cfg.embed_dim),
        "n_layers": cfg.n_layers, "attn_heads": cfg.attn_heads, "ff_dim": cfg.ff_dim,
        "max_seq_len": cfg.max_seq_len, "tie_embeddings": cfg.tie_embeddings,
    }
    if cfg.jl_ffn_dim is not None:
        m["jl"] = {"site": "ffn", "dim": cfg.jl_ffn_dim, "from_layer": cfg.jl_from_layer,
                   "ff_dim": None, "seed": cfg.jl_seed, "trainable": False}
    if cfg.token_embed_dim is not None:
        m["token_embed_dim"] = cfg.token_embed_dim
    if cfg.ngram:
        m["ngram"] = {k: v for k, v in cfg.ngram.__dict__.items() if v is not None}
    if cfg.gated_attention != "none":
        m["gated_attention"] = cfg.gated_attention
    if cfg.attention != "flash":
        m["attention"] = cfg.attention
    if cfg.engram:
        eg = dict(cfg.engram.__dict__)
        eg["som"] = [dict(s.__dict__) for s in cfg.engram.som]
        if not eg["som"]:
            del eg["som"]
        m["engram"] = eg
    if cfg.loop:
        m["loop"] = dict(cfg.loop.__dict__)
    if cfg.dca:
        m["dca"] = dict(cfg.dca.__dict__)
    return m


@torch.no_grad()
def parity(model: YumonDec, tok: Tokenizer) -> list:
    sep = tok.encode(LANGUAGE_SEPARATOR, add_special_tokens=False).ids
    cases = []
    for prompt, reply in PARITY_PROMPTS:
        ids = [BOS] + tok.encode("Human: " + prompt, add_special_tokens=False).ids + sep \
            + tok.encode(reply, add_special_tokens=False).ids
        ids = ids[:model.cfg.max_seq_len]
        logits, _ = model(torch.tensor([ids]))
        cases.append({"tokens": ids, "logits": [[round(v, 5) for v in row] for row in logits[0].tolist()]})
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="train_dec.py run dir (model.pt, config.json, tokenizer.json)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with open(os.path.join(args.checkpoint, "config.json")) as f:
        run = json.load(f)
    cfg = DecConfig.from_dict(run["model"])
    if cfg.mhc is not None:
        raise SystemExit("mHC checkpoints are python-train only and cannot be exported to Rust yet")
    model = YumonDec(cfg).eval()
    model.load_state_dict(torch.load(os.path.join(args.checkpoint, "model.pt"), map_location="cpu"))
    tok = Tokenizer.from_file(os.path.join(args.checkpoint, "tokenizer.json"))

    os.makedirs(args.out, exist_ok=True)
    torch.save(burn_state(model.state_dict(), cfg), os.path.join(args.out, "torch_weights.pt"))
    with open(os.path.join(args.out, "metadata.json"), "w") as f:
        json.dump(metadata(run, cfg, args.checkpoint), f, indent=2)
    shutil.copyfile(os.path.join(args.checkpoint, "tokenizer.json"), os.path.join(args.out, "tokenizer.json"))
    with open(os.path.join(args.out, "parity.json"), "w") as f:
        json.dump(parity(model, tok), f)
    mtp_note = f"; skipped {cfg.mtp.depth} MTP head(s)" if cfg.mtp else ""
    print(f"wrote {args.out} ({model.param_count():,} params{mtp_note}); next: "
          f"cargo run --release --bin import_torch_dec -- {args.out}")


if __name__ == "__main__":
    main()
