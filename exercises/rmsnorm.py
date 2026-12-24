"""Exercise A: RMSNorm (roadmap week 3). Write it yourself; the tests come first.

Check yourself with:  python3 -m pytest tests/test_exercises.py -k rmsnorm -v

RMSNorm is LayerNorm without the mean: divide each vector by its root mean
square, then multiply by a learned per-channel weight. Llama and most recent
models use it because it is a little cheaper and works as well.

    rms(x) = sqrt(mean(x ** 2 over the last axis) + eps)
    out    = x / rms(x) * weight

When the tests pass, swap it in for nn.LayerNorm in model.py (ln1, ln2, ln_f),
train for the same number of steps, and compare validation loss.
"""
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # Your code: a learned weight of shape (dim,), starting at ones, and eps.
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Your code: normalise over the last axis, then scale by the weight.
        raise NotImplementedError
