import torch

from src.data.vocabulary import Vocabulary
from src.models.caption_model import CaptionModel
from src.models.decoder import build_decoder
from src.utils.config import load_config


def _vocab():
    return Vocabulary(["dog", "cat", "runs", "a", "the"], min_freq=1)


def test_decoder_builds_dot_attention_from_config():
    cfg = load_config()
    cfg.model.attention_score = "dot"
    cfg.model.attention_norm = "layernorm"
    decoder = build_decoder(cfg, _vocab())
    assert decoder.attention.score == "dot"
    assert decoder.attention.input_norm is not None


def test_forward_from_features_matches_decoder():
    cfg = load_config()
    cfg.model.attention_score = "dot"
    vocab = _vocab()
    decoder = build_decoder(cfg, vocab)
    decoder.eval()
    model = CaptionModel(encoder=None, decoder=decoder)

    features = torch.randn(2, 49, 2048)
    ids = torch.randint(1, len(vocab), (2, 6))
    ids[:, 0] = vocab.SOS
    ids[:, -1] = vocab.EOS

    logits, weights = decoder(features, ids)
    logits2, weights2 = model.forward_from_features(features, ids)
    assert logits.shape == (2, 6, len(vocab))
    assert weights.shape == (2, 6, 49)
    assert torch.allclose(logits, logits2)
    assert torch.allclose(weights, weights2)
    assert decoder.last_beta is not None


def test_reset_attention_clears_legacy_bias():
    cfg = load_config()
    decoder = build_decoder(cfg, _vocab())
    with torch.no_grad():
        decoder.attention.full_att.bias.fill_(11.0)
    decoder.reset_attention()
    assert decoder.attention.full_att.bias.abs().max().item() == 0.0
