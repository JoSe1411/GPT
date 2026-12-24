"""Train the GPT on the encoded TinyStories files. Writes data/model.pt."""
import argparse
import math
import time
from dataclasses import asdict

import numpy as np
import torch

from data import DATA
from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--eval-every", type=int, default=250)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

torch.manual_seed(1337)
cfg = GPTConfig()
splits = {s: torch.from_numpy(np.fromfile(DATA / f"{s}.bin", dtype=np.uint16).astype(np.int64))
          for s in ("train", "valid")}


def get_batch(split):
    ids = splits[split]
    starts = torch.randint(len(ids) - cfg.block_size, (args.batch,))
    rows = torch.stack([ids[i:i + cfg.block_size + 1] for i in starts]).to(args.device)
    return rows[:, :-1], rows[:, 1:]


@torch.no_grad()
def eval_loss(split, batches=20):
    return sum(model(*get_batch(split))[1].item() for _ in range(batches)) / batches


def lr_at(step, warmup=100):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    t = (step - warmup) / max(1, args.steps - warmup)
    return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))


model = GPT(cfg).to(args.device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {args.device}, "
      f"{torch.get_num_threads()} threads", flush=True)

t0 = time.time()
for step in range(args.steps + 1):
    if step % args.eval_every == 0 or step == args.steps:
        print(f"step {step}: train {eval_loss('train'):.3f}  valid {eval_loss('valid'):.3f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "config": asdict(cfg)}, DATA / "model.pt")
    if step == args.steps:
        break
    for group in opt.param_groups:
        group["lr"] = lr_at(step)
    _, loss = model(*get_batch("train"))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
