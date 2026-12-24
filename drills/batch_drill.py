"""Drill 1: cut one training batch out of the token stream (about 15 min).

Fill in get_batch below from memory. Don't open train.py until the tests pass.
Check yourself with:  python3 -m pytest tests/test_drills.py -k batch -v

Afterwards, compare with get_batch in train.py and write 3 lines in drills/notes.md:
what x and y are, why y is x moved one place, and why the upper bound of the
random start is len(data) - block_size - 1.
"""
import numpy as np
import torch


def get_batch(data: np.ndarray, block_size: int, batch_size: int):
    """Return (x, y), each a LongTensor of shape (batch_size, block_size).

    data:  1-D array of token ids (uint16).
    x[b]:  block_size consecutive tokens starting at a random position.
    y[b]:  the same window moved one token to the right, so y[b, t] is the
           token that comes right after x[b, t].
    Every start position must keep both windows inside data.
    """
    raise NotImplementedError
