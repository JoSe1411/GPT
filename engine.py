"""Batched text generation, with or without the KV cache.

uv run python engine.py "Once upon a time" "The little dog"
"""
import argparse

import torch

from data import DATA, EOT, load_tokenizer
from model import GPT, GPTConfig, KVCache


def load_model(path=DATA / "model.pt", device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def sample(logits, temperature, top_k):
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k is not None:
        kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return torch.multinomial(logits.softmax(-1), 1).squeeze(1)


@torch.inference_mode()
def generate(model, prompts, max_new_tokens, temperature=1.0, top_k=None,
             eot=None, use_cache=True):
    """Extend every prompt (a list of token ids) in one batch.

    Rows stop at eot; with eot=None each row gets exactly max_new_tokens.
    """
    if not prompts or not all(prompts):
        raise ValueError("need at least one prompt, and no empty prompts")
    width = max(map(len, prompts))
    # Learned absolute positions: sliding the window would shift every position
    # and invalidate the whole cache, so generation ends at block_size instead.
    if width + max_new_tokens > model.cfg.block_size:
        raise ValueError(f"longest prompt ({width}) + {max_new_tokens} new tokens "
                         f"exceeds block_size {model.cfg.block_size}")

    device = model.lm_head.weight.device
    pads = [width - len(p) for p in prompts]
    idx = torch.tensor([[0] * n + list(p) for n, p in zip(pads, prompts)], device=device)
    pad = torch.tensor(pads, device=device) if any(pads) else None
    cache = None
    if use_cache:
        cache = KVCache(model.cfg, len(prompts), width + max_new_tokens, model.lm_head.weight)

    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    x = idx
    for _ in range(max_new_tokens):
        logits, _ = model(x, cache=cache, pad=pad)
        new = sample(logits, temperature, top_k)
        if eot is not None:
            new = new.masked_fill(done, eot)
            done |= new == eot
        idx = torch.cat([idx, new[:, None]], dim=1)
        if eot is not None and done.all():
            break
        x = new[:, None] if use_cache else idx

    out = []
    for row, n, prompt in zip(idx.tolist(), pads, prompts):
        new = row[width:]
        if eot in new:
            new = new[:new.index(eot)]
        out.append(row[n:width] + new)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompts", nargs="+")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    tok = load_tokenizer()
    outs = generate(load_model(device=args.device), [tok.encode(s) for s in args.prompts],
                    args.max_new_tokens, args.temperature, args.top_k, eot=EOT)
    print("\n\n---\n\n".join(tok.decode(ids) for ids in outs))
