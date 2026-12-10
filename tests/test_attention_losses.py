import math

import torch

from src.training.losses import (
    attention_entropy_band,
    attention_entropy_hard,
    doubly_stochastic_reg,
)

N = 49


def _uniform_weights(b=2, t=6):
    return torch.full((b, t, N), 1.0 / N)


def _peaked_weights(b=2, t=6):
    w = torch.full((b, t, N), 1e-4)
    w[:, :, 0] = 1.0 - 1e-4 * (N - 1)
    return w


def _labels(b=2, t=6, valid=3):
    labels = torch.zeros(b, t, dtype=torch.long)
    labels[:, 0] = 1
    labels[:, 1 : 1 + valid] = 5
    return labels


def test_reg_mean_is_sum_divided_by_regions():
    weights = _uniform_weights()
    labels = _labels()
    total = doubly_stochastic_reg(weights, labels, reduce="sum")
    mean = doubly_stochastic_reg(weights, labels, reduce="mean")
    assert torch.allclose(total, mean * N, atol=1e-5)


def test_reg_mean_is_o1():
    mean = doubly_stochastic_reg(_uniform_weights(), _labels(), reduce="mean")
    assert 0.0 < float(mean.item()) < 1.0


def test_entropy_of_uniform_is_ln49():
    entropy = attention_entropy_hard(_uniform_weights(), _labels(), pad_id=0)
    assert math.isclose(float(entropy.item()), math.log(N), rel_tol=1e-5)


def test_band_is_zero_when_inside():
    penalty = attention_entropy_band(
        _uniform_weights(), _labels(), low=3.0, high=4.0
    )
    assert float(penalty.item()) == 0.0


def test_band_penalizes_flat_attention():
    penalty = attention_entropy_band(
        _uniform_weights(), _labels(), low=0.0, high=3.0
    )
    assert math.isclose(float(penalty.item()), math.log(N) - 3.0, rel_tol=1e-4)


def test_band_penalizes_over_sharp_attention():
    penalty = attention_entropy_band(
        _peaked_weights(), _labels(), low=2.5, high=4.0
    )
    assert float(penalty.item()) > 2.0


def test_band_ignores_padded_timesteps():
    labels = _labels(valid=3)
    padded = _uniform_weights(t=6)
    with_extra = padded.clone()
    with_extra[:, 3:] = 0.0  # impossible weights behind the padding
    a = attention_entropy_band(with_extra, labels, low=0.0, high=3.0)
    b = attention_entropy_band(padded, labels, low=0.0, high=3.0)
    assert torch.isfinite(a) and torch.isfinite(b)
    assert torch.allclose(a, b, atol=1e-5)
