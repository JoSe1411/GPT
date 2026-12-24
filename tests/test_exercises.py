"""Tests written before the code, for exercises/rmsnorm.py and exercises/rope.py.

    python3 -m pytest tests/test_exercises.py -k rmsnorm -v
    python3 -m pytest tests/test_exercises.py -k rope -v

Anything you haven't written yet is skipped. The tests check properties, not a
particular way of writing it.
"""
import importlib.util
import os

import pytest
import torch

ROOT = os.environ.get("DRILL_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(name):
    path = os.path.join(ROOT, "exercises", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except NotImplementedError:
        pytest.skip(f"{getattr(fn, '__name__', fn)} not written yet")


# ------------------------------------------------------------------ RMSNorm
class TestRMSNorm:
    @pytest.fixture
    def RMSNorm(self):
        return load("rmsnorm").RMSNorm

    def test_weight_starts_at_ones_and_is_learned(self, RMSNorm):
        norm = run(RMSNorm, 16)
        weights = [p for p in norm.parameters()]
        assert len(weights) == 1 and weights[0].shape == (16,)
        assert torch.equal(weights[0].detach(), torch.ones(16)) and weights[0].requires_grad

    def test_shape_kept_and_rms_is_one(self, RMSNorm):
        x = torch.randn(3, 7, 16) * 5 + 2
        y = run(run(RMSNorm, 16), x)
        assert y.shape == x.shape
        assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(3, 7), atol=1e-4)

    def test_matches_the_formula(self, RMSNorm):
        torch.manual_seed(0)
        norm = run(RMSNorm, 8, eps=1e-6)
        with torch.no_grad():
            next(norm.parameters()).copy_(torch.linspace(0.5, 2.0, 8))
        x = torch.randn(4, 8)
        expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * torch.linspace(0.5, 2.0, 8)
        assert torch.allclose(run(norm, x), expected, atol=1e-5)

    def test_does_not_subtract_the_mean(self, RMSNorm):
        # LayerNorm would turn a constant vector into zeros; RMSNorm keeps it as ones.
        y = run(run(RMSNorm, 6), torch.full((1, 6), 3.0))
        assert torch.allclose(y, torch.ones(1, 6), atol=1e-4)

    def test_scale_invariant(self, RMSNorm):
        norm = run(RMSNorm, 10)
        x = torch.randn(2, 10)
        assert torch.allclose(run(norm, x), run(norm, 7.0 * x), atol=1e-4)


# ------------------------------------------------------------------ RoPE
class TestRoPE:
    @pytest.fixture
    def rope(self):
        return load("rope")

    def test_odd_head_size_is_refused(self, rope):
        with pytest.raises(ValueError):
            run(rope.rope_cache, 7, 16)

    def test_cache_shape_and_frequencies(self, rope):
        cos, sin = run(rope.rope_cache, 8, 16)
        assert cos.shape == sin.shape == (16, 4)
        m = torch.arange(16, dtype=torch.float32)
        assert torch.allclose(cos[:, 0], torch.cos(m), atol=1e-5)            # pair 0 turns 1 radian per step
        last = 10000.0 ** (-2 * 3 / 8)
        assert torch.allclose(sin[:, 3], torch.sin(m * last), atol=1e-5)     # pair 3 turns slowest

    def test_shape_kept_and_position_zero_unchanged(self, rope):
        cos, sin = run(rope.rope_cache, 8, 16)
        x = torch.randn(2, 3, 10, 8)
        y = run(rope.apply_rope, x, cos, sin)
        assert y.shape == x.shape
        assert torch.allclose(y[:, :, 0], x[:, :, 0], atol=1e-6)
        assert not torch.allclose(y[:, :, 1:], x[:, :, 1:], atol=1e-3)

    def test_rotation_keeps_length(self, rope):
        cos, sin = run(rope.rope_cache, 8, 16)
        x = torch.randn(2, 3, 16, 8)
        y = run(rope.apply_rope, x, cos, sin)
        assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)

    def test_dot_product_depends_only_on_distance(self, rope):
        torch.manual_seed(0)
        hs, T = 8, 16
        cos, sin = run(rope.rope_cache, hs, T)
        q, k = torch.randn(hs), torch.randn(hs)

        def score(m, n):
            Q = torch.zeros(1, 1, T, hs)
            K = torch.zeros(1, 1, T, hs)
            Q[0, 0, m] = q
            K[0, 0, n] = k
            return (run(rope.apply_rope, Q, cos, sin)[0, 0, m] @ run(rope.apply_rope, K, cos, sin)[0, 0, n]).item()

        assert score(3, 1) == pytest.approx(score(9, 7), abs=1e-4)
        assert score(5, 5) == pytest.approx(score(12, 12), abs=1e-4)
        assert score(3, 1) != pytest.approx(score(3, 2), abs=1e-3)

    def test_works_on_a_shorter_sequence(self, rope):
        cos, sin = run(rope.rope_cache, 8, 32)
        x = torch.randn(1, 2, 5, 8)
        assert run(rope.apply_rope, x, cos, sin).shape == x.shape
