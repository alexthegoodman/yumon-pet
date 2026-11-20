"""Talk to a decoder trained by train_dec.py.

    python generate_dec.py --checkpoint /workspace/checkpoints/<run>            # interactive
    python generate_dec.py --checkpoint <run> --prompt "How do plants grow?" -n 3

The checkpoint directory needs model.pt, config.json and tokenizer.json. Prompts are
sent as "Human: <text>" followed by the separator "\\nYumon: ", the way the training
cache is laid out; --raw sends the text as is.
"""
import argparse
import json
import os

import torch
from tokenizers import Tokenizer

from dec_data import BOS, EOS, LANGUAGE_SEPARATOR, PAD
from dec_model import DecConfig, YumonDec, generate


def load(directory: str, device: torch.device):
    with open(os.path.join(directory, "config.json")) as f:
        cfg = DecConfig.from_dict(json.load(f)["model"])
    model = YumonDec(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(directory, "model.pt"), map_location=device))
    model.eval()
    return model, Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))


def reply(model, tok, text, raw, max_tokens, temperature, top_k, generator):
    sep = tok.encode(LANGUAGE_SEPARATOR, add_special_tokens=False).ids
    ids = [BOS] + tok.encode(text if raw else "Human: " + text, add_special_tokens=False).ids + sep
    out = generate(model, ids, max_tokens, temperature, top_k, generator)
    return tok.decode([t for t in out if t not in (PAD, BOS, EOS)], skip_special_tokens=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", help="one prompt; without it, read prompts interactively")
    p.add_argument("-n", type=int, default=1, help="replies per prompt")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int)
    p.add_argument("--raw", action="store_true", help="no 'Human: ' prefix")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(args.checkpoint, device)
    g = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    ask = lambda text: [print(f"Yumon: {reply(model, tok, text, args.raw, args.max_tokens, args.temperature, args.top_k, g)}")
                        for _ in range(args.n)]
    if args.prompt:
        ask(args.prompt)
        return
    while True:
        try:
            text = input("Human: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text:
            ask(text)


if __name__ == "__main__":
    main()
