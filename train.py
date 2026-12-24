#!/usr/bin/env python3
"""Train the character-level GPT on the TinyStories token files.

  python train.py                      # picks the gpu preset if CUDA works, else cpu
  python train.py --preset cpu         # force the small CPU model
  python train.py --max_iters 300      # short test run
  python train.py --overfit_one_batch  # sanity check: loss should fall near 0

Writes out/ckpt.pt (best validation loss so far), out/last.pt (final step)
and out/losses.csv (step, train loss, val loss, learning rate).
"""
import argparse
import csv
import math
import os
import pickle
import signal
import time
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig

# Two sizes. The gpu preset is the one the roadmap plans for the RTX 3060 (6 GB).
# The cpu preset (about 2.7M parameters) sees about 20M tokens, one pass over the
# 20 MB slice, and should finish in well under an hour on a 12-core laptop CPU.
PRESETS = {
    "gpu": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.1,
                batch_size=32, max_iters=5000, lr=1e-3, eval_interval=250),
    "cpu": dict(n_layer=6, n_head=6, n_embd=192, block_size=128, dropout=0.0,
                batch_size=32, max_iters=5000, lr=1e-3, eval_interval=250),
}


def get_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--device", default=None, help="cuda or cpu; default: cuda if available")
    # Anything below left at None takes the preset's value.
    for name, typ in [("n_layer", int), ("n_head", int), ("n_embd", int), ("block_size", int),
                      ("dropout", float), ("batch_size", int), ("max_iters", int), ("lr", float),
                      ("eval_interval", int)]:
        ap.add_argument(f"--{name}", type=typ, default=None)
    ap.add_argument("--eval_iters", type=int, default=50, help="batches averaged per loss estimate")
    ap.add_argument("--warmup_iters", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--overfit_one_batch", action="store_true")
    a = ap.parse_args()

    if a.device is None:
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    preset = a.preset if a.preset != "auto" else ("gpu" if a.device == "cuda" else "cpu")
    for k, v in PRESETS[preset].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    a.preset = preset
    return a


def get_batch(data, block_size, batch_size, device):
    """Random windows of the token stream.

    x is block_size tokens starting at a random spot; y is the same window moved
    one token to the right. So at every position t, the target y[t] is the token
    that comes right after x[t]: one batch holds batch_size * block_size
    next-token examples.
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        # pinned memory + non_blocking lets the copy overlap with GPU work
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def lr_at(step, a):
    """Linear warmup for warmup_iters steps, then cosine decay down to lr/10 at max_iters."""
    if step < a.warmup_iters:
        return a.lr * (step + 1) / a.warmup_iters
    progress = min(1.0, (step - a.warmup_iters) / max(1, a.max_iters - a.warmup_iters))
    min_lr = a.lr / 10
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (a.lr - min_lr)


def make_optimizer(model, a):
    """AdamW. Weight decay only on matrices (2-D weights), not on biases or LayerNorm gains."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": a.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.99))


@torch.no_grad()
def estimate_loss(model, splits, a, ctx):
    """Average loss over eval_iters random batches per split, with dropout off."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(a.eval_iters)
        for i in range(a.eval_iters):
            x, y = get_batch(data, a.block_size, a.batch_size, a.device)
            with ctx:
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)

    with open(os.path.join(a.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    # np.memmap reads the .bin files from disk on demand instead of loading them whole.
    train_data = np.memmap(os.path.join(a.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(a.data_dir, "val.bin"), dtype=np.uint16, mode="r")

    cfg = GPTConfig(vocab_size=meta["vocab_size"], block_size=a.block_size, n_layer=a.n_layer,
                    n_head=a.n_head, n_embd=a.n_embd, dropout=a.dropout)
    model = GPT(cfg).to(a.device)
    opt = make_optimizer(model, a)

    # Mixed precision on the GPU: bf16 if the card supports it (RTX 30xx does),
    # else fp16 with a GradScaler (Colab's T4). Plain float32 on the CPU.
    scaler = None
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        if torch.cuda.is_bf16_supported():
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
            scaler = torch.amp.GradScaler("cuda")
    else:
        ctx = nullcontext()

    tokens_per_step = a.batch_size * a.block_size
    print(f"preset {a.preset} on {a.device} | {model.num_params() / 1e6:.2f}M parameters | "
          f"vocab {cfg.vocab_size} | {tokens_per_step:,} tokens per step | "
          f"train tokens {len(train_data):,}")
    print(f"expect the first loss near ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.2f}")

    fixed = get_batch(train_data, a.block_size, a.batch_size, a.device) if a.overfit_one_batch else None
    splits = {"train": train_data, "val": val_data}
    best_val = float("inf")
    log = open(os.path.join(a.out_dir, "losses.csv"), "a", newline="")
    writer = csv.writer(log)
    t0 = time.time()

    # Stop cleanly on Ctrl+C or a kill (watch_temp.py sends SIGTERM when the CPU is too hot):
    # finish the current step, save out/stopped.pt, then exit. The pid file lets the
    # watchdog find this process.
    stop = {"why": None}

    def on_signal(signum, frame):
        stop["why"] = signal.Signals(signum).name

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    with open(os.path.join(a.out_dir, "train.pid"), "w") as f:
        f.write(str(os.getpid()))

    def save(path, step, val_loss):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg),
                    "step": step, "val_loss": val_loss, "args": vars(a),
                    "stoi": meta["stoi"], "itos": meta["itos"]}, path)

    for step in range(a.max_iters + 1):
        if stop["why"]:
            save(os.path.join(a.out_dir, "stopped.pt"), step, best_val)
            log.close()
            print(f"stopped at step {step} by {stop['why']} | best val loss {best_val:.4f} | "
                  f"saved out/stopped.pt (best is still out/ckpt.pt)")
            return
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr

        # Every eval_interval steps: measure train and val loss, keep the best checkpoint.
        if (step % a.eval_interval == 0 or step == a.max_iters) and not a.overfit_one_batch:
            losses = estimate_loss(model, splits, a, ctx)
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | lr {lr:.2e}")
            writer.writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.2e}"])
            log.flush()
            if losses["val"] < best_val:
                best_val = losses["val"]
                if step > 0:
                    save(os.path.join(a.out_dir, "ckpt.pt"), step, best_val)
        if step == a.max_iters:
            break

        x, y = fixed if fixed is not None else get_batch(train_data, a.block_size, a.batch_size, a.device)
        with ctx:
            _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise SystemExit(f"loss became {loss.item()} at step {step}; lower --lr and check the data")
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            # Clip the total gradient size so one bad batch can't throw the weights far.
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()

        if step % a.log_interval == 0:
            if a.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.time() - t0
            tps = tokens_per_step * (step + 1) / elapsed
            eta_min = (a.max_iters - step) * tokens_per_step / tps / 60
            print(f"step {step:5d} | loss {loss.item():.4f} | {tps:,.0f} tokens/s | about {eta_min:.0f} min left")

    save(os.path.join(a.out_dir, "last.pt"), a.max_iters, best_val)
    log.close()
    print(f"done in {(time.time() - t0) / 60:.1f} min | best val loss {best_val:.4f}")


if __name__ == "__main__":
    main()
