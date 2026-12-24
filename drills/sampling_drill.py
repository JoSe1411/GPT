"""Drill 3: pick the next token with temperature and top-k (about 20 min).

Fill in sample_next below from memory.
Check yourself with:  python3 -m pytest tests/test_drills.py -k sampling -v

Afterwards, compare with GPT.generate in model.py and write 3 lines in
drills/notes.md: what temperature does to the probabilities, what top-k cuts
off, and why generate only looks at the last position's logits.
"""
import torch


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: (B, V) scores for the next token. Returns (B, 1) token ids.

    temperature == 0: take the highest score (greedy), no randomness.
    otherwise:        divide the logits by temperature; if top_k is set, keep only
                      the top_k largest logits (the rest become -inf); softmax;
                      draw one id per row with torch.multinomial(..., generator=generator).
    """
    raise NotImplementedError
