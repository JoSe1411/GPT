#!/usr/bin/env python3
"""Generate stories from a trained checkpoint.

  python sample.py                                   # 5 stories, temperature 0.8, top-k 40
  python sample.py --temperature 1.2 --top_k 0       # wilder, no top-k
  python sample.py --prompt "The dog" --num 3
"""
import argparse

import torch

from model import GPT, GPTConfig

EOT = "<|endoftext|>"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--num", type=int, default=5)
    ap.add_argument("--max_new", type=int, default=600, help="characters to generate at most")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40, help="0 turns top-k off")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    ck = torch.load(a.ckpt, map_location=a.device, weights_only=False)
    model = GPT(GPTConfig(**ck["config"])).to(a.device)
    model.load_state_dict(ck["model"])
    model.eval()
    stoi, itos = ck["stoi"], ck["itos"]

    unknown = [ch for ch in a.prompt if ch not in stoi]
    if unknown:
        raise SystemExit(f"prompt has characters the model never saw: {unknown}")
    stop = [stoi[ch] for ch in EOT] if all(ch in stoi for ch in EOT) else None

    print(f"checkpoint step {ck['step']}, val loss {ck['val_loss']:.4f}\n")
    for n in range(a.num):
        idx = torch.tensor([[stoi[ch] for ch in a.prompt]], device=a.device)
        out = model.generate(idx, a.max_new, temperature=a.temperature,
                             top_k=a.top_k or None, stop_ids=stop)
        text = "".join(itos[i] for i in out[0].tolist())
        print(f"--- story {n + 1} ---")
        print(text.split(EOT)[0].strip())
        print()


if __name__ == "__main__":
    main()
