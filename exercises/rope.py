"""Exercise B: rotary position embeddings, RoPE (roadmap week 3). Tests come first.

Check yourself with:  python3 -m pytest tests/test_exercises.py -k rope -v

Instead of adding a position vector to each token, RoPE rotates q and k inside
attention. Pairs of channels are treated as 2-D points and turned by an angle
that grows with the position. Because both q and k are turned, their dot product
ends up depending only on how far apart the two positions are.

For pair i (0 <= i < hs/2) at position m, the angle is  m * base ** (-2i / hs).
You can pair channels as (0,1), (2,3), ... or as (i, i + hs/2) ("rotate half",
as in Llama); the tests accept either.

When the tests pass: in model.py, apply it to q and k right after split_heads,
drop the wpe position table, train, and compare validation loss.
"""
import torch


def rope_cache(head_size: int, max_len: int, base: float = 10000.0):
    """Return (cos, sin), each (max_len, head_size // 2). Raise ValueError if head_size is odd."""
    raise NotImplementedError


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, nh, T, hs) with T <= max_len. Returns the rotated x, same shape."""
    raise NotImplementedError
