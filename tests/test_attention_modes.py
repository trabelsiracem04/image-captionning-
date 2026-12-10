import pytest
import torch

from src.models.attention import Attention


def _features(b=2, n=49, d=2048, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(b, n, d, generator=generator)


def _hidden(b=2, d=512, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(b, d, generator=generator)


def _attention(**kwargs):
    return Attention(encoder_dim=2048, decoder_dim=512, attention_dim=512, **kwargs)


def test_dot_mode_shapes_and_normalization():
    attn = _attention(score="dot")
    context, weights = attn(_features(), _hidden())
    assert context.shape == (2, 2048)
    assert weights.shape == (2, 49)
    assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-6)
    assert (weights >= 0).all()


def test_dot_mode_context_is_weighted_sum():
    attn = _attention(score="dot")
    features, hidden = _features(), _hidden()
    context, weights = attn(features, hidden)
    expected = (weights.unsqueeze(2) * features).sum(dim=1)
    assert torch.allclose(context, expected, atol=1e-6)


def test_dot_mode_gradients_survive_large_weights():
    attn = _attention(score="dot")
    with torch.no_grad():
        attn.key.weight.mul_(10.0)
        attn.query.weight.mul_(10.0)
    context, weights = attn(_features(), _hidden())
    (weights.sum() + context.sum()).backward()
    assert torch.isfinite(attn.key.weight.grad).all()
    assert attn.key.weight.grad.norm() > 0


def test_dot_mode_does_not_saturate():
    attn = _attention(score="dot")
    context, _ = attn(_features(), _hidden())
    assert torch.isfinite(context).all()
    # No tanh anywhere in the dot path, so saturation is structurally absent.
    assert attn.last_stats["saturated"] is None


def test_layernorm_makes_scores_invariant_to_per_region_scale():
    torch.manual_seed(0)
    plain = _attention(norm="none")
    torch.manual_seed(0)
    normalized = _attention(norm="layernorm")

    features, hidden = _features(b=1), _hidden(b=1)
    scales = torch.linspace(0.1, 10.0, features.shape[1]).view(1, -1, 1)
    scaled = features * scales

    _, w_plain = plain(features, hidden)
    _, w_plain_scaled = plain(scaled, hidden)
    _, w_norm = normalized(features, hidden)
    _, w_norm_scaled = normalized(scaled, hidden)

    # Raw features change the scores when regions are rescaled...
    assert not torch.allclose(w_plain, w_plain_scaled, atol=1e-4)
    # ...while per-region normalization removes that variation.
    assert torch.allclose(w_norm, w_norm_scaled, atol=1e-4)


def test_reset_parameters_restores_responsive_init():
    attn = _attention()
    with torch.no_grad():
        attn.encoder_att.weight.mul_(10.0)
        attn.encoder_att.bias.fill_(5.0)
    attn.reset_parameters()
    assert attn.encoder_att.bias.abs().max().item() == 0.0
    assert attn.encoder_att.weight.norm() < 60.0


def test_invalid_options_rejected():
    with pytest.raises(ValueError):
        _attention(score="nope")
    with pytest.raises(ValueError):
        _attention(norm="nope")
