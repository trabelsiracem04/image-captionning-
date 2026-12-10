import torch

from src.utils.checkpoints import (
    ARCH_VERSION,
    apply_model_config,
    load_checkpoint,
    load_payload,
    model_arch_config,
    save_checkpoint,
)
from src.utils.config import load_config


def _model():
    return torch.nn.Linear(4, 3)


def test_roundtrip_persists_model_config(tmp_path):
    cfg = load_config()
    cfg.model.attention_score = "dot"
    cfg.model.attention_norm = "layernorm"
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        _model(),
        epoch=3,
        stage=2,
        metrics={"best_bleu1": 0.5},
        model_config=model_arch_config(cfg),
    )
    payload = load_payload(path)
    assert payload["arch_version"] == ARCH_VERSION
    assert payload["stage"] == 2
    assert payload["model_config"]["attention_score"] == "dot"

    info = load_checkpoint(path, _model())
    assert info["epoch"] == 3
    assert info["arch_version"] == ARCH_VERSION
    assert info["model_config"]["attention_norm"] == "layernorm"


def test_legacy_checkpoint_without_config_still_loads(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "epoch": 7,
            "stage": 1,
            "metrics": {"best_bleu1": 0.6},
            "model_state_dict": _model().state_dict(),
            "optimizer_state_dict": None,
        },
        path,
    )
    info = load_checkpoint(path, _model())
    assert info["arch_version"] == 1
    assert info["model_config"] is None
    assert info["metrics"]["best_bleu1"] == 0.6


def test_apply_model_config_overrides_architecture_only():
    cfg = load_config()
    cfg.model.attention_score = "additive"
    cfg.model.encoder_pretrained = True
    changed = apply_model_config(
        cfg,
        {
            "attention_score": "dot",
            "attention_norm": "layernorm",
            "encoder_pretrained": False,  # must never be applied
            "not_a_field": 123,
        },
    )
    assert cfg.model.attention_score == "dot"
    assert cfg.model.attention_norm == "layernorm"
    assert cfg.model.encoder_pretrained is True
    assert "not_a_field" not in changed
    assert "encoder_pretrained" not in changed


def test_apply_model_config_is_noop_without_metadata():
    cfg = load_config()
    before = model_arch_config(cfg)
    assert apply_model_config(cfg, None) == []
    assert model_arch_config(cfg) == before
