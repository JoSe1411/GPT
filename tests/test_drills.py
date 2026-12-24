"""Checks for the drills in drills/. A drill you haven't filled in yet is skipped.

    python3 -m pytest tests/test_drills.py -v            # all three drills
    python3 -m pytest tests/test_drills.py -k attention  # one drill

These test what the code does, never how you wrote it.
"""
import importlib.util
import math
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = os.environ.get("DRILL_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(name):
    path = os.path.join(ROOT, "drills", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        pytest.skip(f"{fn.__name__} not written yet")


# ------------------------------------------------------------------ drill 1: batches
class TestBatch:
    @pytest.fixture
    def gb(self):
        return load("batch_drill").get_batch

    def test_shapes_and_dtype(self, gb):
        x, y = run(gb, np.arange(1000, dtype=np.uint16), 8, 4)
        assert x.shape == y.shape == (4, 8)
        assert x.dtype == y.dtype == torch.long

    def test_y_is_x_moved_one_place(self, gb):
        x, y = run(gb, np.arange(1000, dtype=np.uint16), 8, 16)
        assert torch.equal(y[:, :-1], x[:, 1:])
        assert torch.equal(y[:, -1], x[:, -1] + 1)

    def test_windows_are_consecutive_tokens(self, gb):
        x, _ = run(gb, np.arange(1000, dtype=np.uint16), 8, 16)
        assert torch.equal(x[:, 1:] - x[:, :-1], torch.ones(16, 7, dtype=torch.long))

    def test_never_runs_off_the_end(self, gb):
        # Exactly block_size + 1 tokens: only one window fits, so every row must be it.
        data = np.arange(9, dtype=np.uint16)
        for _ in range(20):
            x, y = run(gb, data, 8, 4)
            assert torch.equal(x, torch.arange(8).repeat(4, 1))
            assert torch.equal(y, torch.arange(1, 9).repeat(4, 1))

    def test_starts_are_random(self, gb):
        torch.manual_seed(0)
        np.random.seed(0)
        x, _ = run(gb, np.arange(100_000, dtype=np.uint16), 8, 16)
        assert len(set(x[:, 0].tolist())) > 1


# ------------------------------------------------------------------ drill 2: attention
class TestAttention:
    @pytest.fixture
    def att(self):
        return load("attention_drill")

    def test_split_heads_shape_and_order(self, att):
        x = torch.randn(2, 5, 32)
        h = run(att.split_heads, x, 4)
        assert h.shape == (2, 4, 5, 8)
        for i in range(4):  # head i holds channels i*8 .. i*8+7
            assert torch.equal(h[:, i], x[:, :, i * 8:(i + 1) * 8])

    def test_merge_undoes_split(self, att):
        x = torch.randn(2, 5, 32)
        y = run(att.merge_heads, run(att.split_heads, x, 4))
        assert y.shape == x.shape
        assert torch.equal(y, x)

    def test_matches_pytorch_causal_attention(self, att):
        torch.manual_seed(0)
        q, k, v = (torch.randn(2, 3, 6, 4) for _ in range(3))
        out = run(att.causal_attention, q, k, v)
        assert out.shape == (2, 3, 6, 4)
        assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)

    def test_first_position_only_sees_itself(self, att):
        q, k, v = (torch.randn(1, 1, 5, 4) for _ in range(3))
        out = run(att.causal_attention, q, k, v)
        assert torch.allclose(out[0, 0, 0], v[0, 0, 0], atol=1e-6)

    def test_changing_the_future_changes_nothing_earlier(self, att):
        torch.manual_seed(1)
        q, k, v = (torch.randn(1, 2, 6, 4) for _ in range(3))
        k2, v2 = k.clone(), v.clone()
        k2[..., -1, :] += 5.0
        v2[..., -1, :] += 5.0
        a = run(att.causal_attention, q, k, v)
        b = run(att.causal_attention, q, k2, v2)
        assert torch.allclose(a[..., :-1, :], b[..., :-1, :], atol=1e-6)

    def test_equal_scores_give_a_running_average(self, att):
        # With q = 0 every score is equal, so position t averages v[0..t].
        v = torch.randn(1, 1, 5, 3)
        out = run(att.causal_attention, torch.zeros(1, 1, 5, 3), torch.randn(1, 1, 5, 3), v)
        expected = torch.cumsum(v, dim=2) / torch.arange(1, 6).view(1, 1, 5, 1)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_scaled_by_sqrt_head_size(self, att):
        # Two positions; if the scale is right, position 1's weights are softmax(s / sqrt(hs)).
        hs = 16
        q = torch.zeros(1, 1, 2, hs)
        q[..., 1, 0] = 1.0
        k = torch.zeros(1, 1, 2, hs)
        k[..., 0, 0] = 8.0
        v = torch.zeros(1, 1, 2, hs)
        v[..., 0, 0] = 1.0  # out[1, 0] = weight given to position 0
        w0 = run(att.causal_attention, q, k, v)[0, 0, 1, 0].item()
        assert w0 == pytest.approx(math.exp(8 / math.sqrt(hs)) / (math.exp(8 / math.sqrt(hs)) + 1), abs=1e-5)


# ------------------------------------------------------------------ drill 3: sampling
class TestSampling:
    @pytest.fixture
    def sample(self):
        return load("sampling_drill").sample_next

    def test_temperature_zero_is_greedy(self, sample):
        logits = torch.tensor([[0.1, 3.0, -1.0], [2.0, 0.0, 1.0]])
        out = run(sample, logits, temperature=0)
        assert out.shape == (2, 1)
        assert out.view(-1).tolist() == [1, 0]

    def test_top_k_one_is_greedy_even_when_hot(self, sample):
        logits = torch.randn(4, 50)
        g = torch.Generator().manual_seed(0)
        out = run(sample, logits, temperature=5.0, top_k=1, generator=g)
        assert torch.equal(out.view(-1), logits.argmax(-1))

    def test_top_k_only_picks_from_the_k_best(self, sample):
        logits = torch.randn(1, 50)
        allowed = set(torch.topk(logits[0], 3).indices.tolist())
        g = torch.Generator().manual_seed(0)
        picks = {run(sample, logits, temperature=3.0, top_k=3, generator=g).item() for _ in range(200)}
        assert picks <= allowed

    def test_low_temperature_is_almost_greedy_high_is_spread(self, sample):
        logits = torch.linspace(0, 10, 20).view(1, 20)
        g = torch.Generator().manual_seed(0)
        cold = [run(sample, logits, temperature=0.05, generator=g).item() for _ in range(200)]
        hot = [run(sample, logits, temperature=50.0, generator=g).item() for _ in range(200)]
        assert cold.count(19) > 190
        assert len(set(hot)) > 12

    def test_does_not_change_the_callers_logits(self, sample):
        logits = torch.randn(2, 10)
        before = logits.clone()
        run(sample, logits, temperature=0.7, top_k=4, generator=torch.Generator().manual_seed(0))
        assert torch.equal(logits, before)
