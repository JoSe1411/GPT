"""Checks for the GPT, the batches and sampling. Run from the project folder:

    pytest tests/test_model.py -v

All of these run on the CPU in a few seconds.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig  # noqa: E402
from prepare import build_vocab, decode, encode  # noqa: E402
from train import get_batch, lr_at  # noqa: E402

V, T = 50, 16


def small(use_sdpa=True, dropout=0.0):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=V, block_size=T, n_layer=2, n_head=4, n_embd=32,
                    dropout=dropout, use_sdpa=use_sdpa)
    return GPT(cfg).eval()


# ------------------------------------------------------------------ shapes
def test_logits_shape_and_loss():
    m = small()
    idx = torch.randint(V, (3, T))
    logits, loss = m(idx, idx)
    assert logits.shape == (3, T, V)
    assert loss.ndim == 0


def test_shorter_sequence_works():
    logits, _ = small()(torch.randint(V, (2, 5)))
    assert logits.shape == (2, 5, V)


def test_longer_than_block_size_is_refused():
    with pytest.raises(AssertionError):
        small()(torch.randint(V, (1, T + 1)))


def test_first_loss_is_near_ln_vocab():
    # With small random weights every token is about equally likely: loss = ln(V).
    m = small()
    idx = torch.randint(V, (8, T))
    _, loss = m(idx, torch.randint(V, (8, T)))
    assert abs(loss.item() - math.log(V)) < 0.3


def test_weights_are_tied():
    m = small()
    assert m.lm_head.weight is m.wte.weight


# ------------------------------------------------------------------ causal mask
@pytest.mark.parametrize("use_sdpa", [True, False])
def test_future_tokens_do_not_change_earlier_logits(use_sdpa):
    m = small(use_sdpa)
    a = torch.randint(V, (1, T))
    b = a.clone()
    b[0, -1] = (a[0, -1] + 1) % V        # change only the last token
    la, _ = m(a)
    lb, _ = m(b)
    assert torch.allclose(la[0, :-1], lb[0, :-1], atol=1e-6)   # every earlier position unchanged
    assert not torch.allclose(la[0, -1], lb[0, -1])           # the last one does change


def test_hand_written_attention_matches_sdpa():
    a, b = small(True), small(False)
    b.load_state_dict(a.state_dict())
    idx = torch.randint(V, (2, T))
    assert torch.allclose(a(idx)[0], b(idx)[0], atol=1e-5)


# ------------------------------------------------------------------ learning
def test_overfits_one_batch():
    torch.manual_seed(0)
    m = small().train()
    x = torch.randint(V, (4, T))
    y = torch.randint(V, (4, T))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


# ------------------------------------------------------------------ batches
def test_targets_are_inputs_moved_one_right():
    data = np.arange(1000, dtype=np.uint16)
    x, y = get_batch(data, block_size=8, batch_size=4, device="cpu")
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)


def test_lr_schedule_warms_up_then_decays():
    class A: lr = 1e-3; warmup_iters = 10; max_iters = 100
    assert lr_at(0, A) < lr_at(9, A) <= A.lr
    assert lr_at(100, A) == pytest.approx(A.lr / 10)
    assert lr_at(50, A) < lr_at(20, A)


# ------------------------------------------------------------------ sampling
def test_temperature_zero_is_greedy_and_repeatable():
    m = small()
    idx = torch.randint(V, (1, 4))
    out1 = m.generate(idx, 10, temperature=0)
    out2 = m.generate(idx, 10, temperature=0)
    assert torch.equal(out1, out2)
    assert out1.shape == (1, 14)


def test_top_k_one_equals_greedy():
    m = small()
    idx = torch.randint(V, (1, 4))
    torch.manual_seed(1)
    assert torch.equal(m.generate(idx, 10, temperature=1.0, top_k=1), m.generate(idx, 10, temperature=0))


def test_top_k_only_picks_from_the_k_best():
    m = small()
    idx = torch.randint(V, (1, 4))
    logits, _ = m(idx)
    allowed = set(torch.topk(logits[0, -1], 3).indices.tolist())
    for seed in range(20):
        torch.manual_seed(seed)
        nxt = m.generate(idx, 1, temperature=2.0, top_k=3)[0, -1].item()
        assert nxt in allowed


def test_generation_can_run_past_block_size():
    out = small().generate(torch.zeros(1, 1, dtype=torch.long), T * 2, temperature=1.0)
    assert out.shape == (1, 1 + T * 2)


def test_stop_ids_end_generation_early():
    m = small()
    idx = torch.zeros(1, 1, dtype=torch.long)
    first = m.generate(idx, 1, temperature=0)[0, -1].item()   # what greedy picks next
    out = m.generate(idx, 20, temperature=0, stop_ids=[first])
    assert out.shape == (1, 2)


# ------------------------------------------------------------------ vocab
def test_encode_decode_round_trip():
    text = "Once upon a time, Lily saw a café. 🐶\n<|endoftext|>"
    stoi, itos = build_vocab(text)
    assert decode(encode(text, stoi), itos) == text
    assert len(stoi) == len(set(text))
