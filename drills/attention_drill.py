"""Drill 2: multi-head causal self-attention by hand (about 30 min).

Fill in the three functions below from memory, in order. No torch.nn.functional
attention helpers: only @, transpose, view, masked_fill, softmax, sqrt.
Check yourself with:  python3 -m pytest tests/test_drills.py -k attention -v

Afterwards, compare with CausalSelfAttention in model.py and write 3 lines in
drills/notes.md: what q, k and v each do, why you divide by sqrt(head_size),
and what the mask stops.

Shapes: B = batch, T = sequence length, C = width, nh = heads, hs = C // nh.
"""
import torch


def split_heads(x: torch.Tensor, n_head: int) -> torch.Tensor:
    """(B, T, C) -> (B, nh, T, hs): cut C into n_head pieces and move the head axis second."""
    raise NotImplementedError


def merge_heads(y: torch.Tensor) -> torch.Tensor:
    """(B, nh, T, hs) -> (B, T, C): the exact inverse of split_heads."""
    raise NotImplementedError


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q, k, v: (B, nh, T, hs). Returns (B, nh, T, hs).

    1. scores = q times k transposed, divided by sqrt(hs)   -> (B, nh, T, T)
    2. positions in the future (column > row) get -inf
    3. softmax over the last axis, so each row sums to 1
    4. weights times v
    """
    raise NotImplementedError
