import math

import torch

from src.training.attention_metrics import (
    NATURAL_LOG_49,
    is_healthy,
    max_min_ratio,
    merge_summaries,
    spatial_entropy,
    summarize,
)


def _uniform(n=49):
    return torch.full((n,), 1.0 / n)


def _peaked(n=49, peak_weight=0.6):
    """Peaked distribution: one cell gets peak_weight, rest share (1-peak_weight).
    peak_weight=0.6 gives max_weight_mean ≈ 0.6, passing the default 0.7 threshold,
    and failing the 0.5 threshold test in is_healthy()."""
    w = torch.full((n,), (1.0 - peak_weight) / (n - 1))
    k = n // 2
    w[k] = peak_weight
    return w


def test_uniform_entropy_is_ln49():
    entropy = spatial_entropy(_uniform())
    assert math.isclose(float(entropy.item()), NATURAL_LOG_49, rel_tol=1e-6)


def test_peaked_entropy_is_lower_than_uniform():
    peaked = spatial_entropy(_peaked())
    uniform = spatial_entropy(_uniform())
    assert float(peaked.item()) < float(uniform.item())


def test_uniform_ratio_is_one():
    ratio = max_min_ratio(_uniform())
    assert math.isclose(float(ratio.item()), 1.0, rel_tol=1e-9)


def test_peaked_ratio_is_large():
    ratio = max_min_ratio(_peaked())
    assert float(ratio.item()) > 10.0


def test_summarize_reports_counts_and_floats():
    weights = torch.stack([_peaked(), _peaked(), _uniform()])
    health = summarize(weights)
    assert health["n_words"] == 3
    assert health["entropy"] < NATURAL_LOG_49
    assert health["ratio_median"] > 1.0
    for key in ("entropy", "entropy_max", "ratio_median", "max_weight_mean"):
        assert isinstance(health[key], float)


def test_summarize_empty_is_zeroed():
    health = summarize(torch.empty(0, 49))
    assert health["n_words"] == 0
    assert health["entropy"] == 0.0


def test_merge_summaries_skips_empty_parts():
    merged = merge_summaries(
        [summarize(_uniform()), summarize(torch.empty(0, 49)), summarize(_peaked())]
    )
    assert merged["n_words"] == 2
    assert merged["entropy"] < NATURAL_LOG_49


def test_is_healthy_requires_peaked_and_low_entropy():
    assert not is_healthy(summarize(_uniform()))
    assert is_healthy(summarize(_peaked()))
    assert not is_healthy({"n_words": 0})
    # max_weight_mean default is 0.7; one-hot has max_weight_mean ≈ 1.0
    assert not is_healthy(summarize(_peaked()), max_weight_mean=0.5)
