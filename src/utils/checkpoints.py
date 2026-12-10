import os
from pathlib import Path

import torch

# Bump when the model architecture or the checkpoint payload layout changes.
# 1 = legacy: no stored model config, attention was always additive/un-normalized.
# 2 = stores `model_config` + attention-health metrics; supports dot-product
#     scoring and input LayerNorm.
ARCH_VERSION = 2

# Model fields worth persisting: they change the parameter shapes or the forward
# pass, so the loader must rebuild the model from the checkpoint, not from the
# current config file. `encoder_pretrained` is deliberately excluded: it only
# controls downloading ImageNet weights at build time and must not trigger a
# download during inference.
ARCH_KEYS = (
    "encoder",
    "embed_dim",
    "hidden_dim",
    "attention_dim",
    "dropout",
    "attention_score",
    "attention_norm",
)


def model_arch_config(cfg):
    """Extract the architecture-defining fields of a config as a plain dict."""
    model = getattr(cfg, "model", None)
    if model is None:
        return None
    return {key: getattr(model, key) for key in ARCH_KEYS if hasattr(model, key)}


def apply_model_config(cfg, model_config, logger=None):
    """Overwrite cfg.model architecture fields from a checkpoint payload.

    Unknown keys are ignored; ``encoder_pretrained`` is never applied. Returns
    the list of fields that were changed.
    """
    if not model_config or getattr(cfg, "model", None) is None:
        return []
    changed = []
    for key in ARCH_KEYS:
        if key not in model_config:
            continue
        value = model_config[key]
        if getattr(cfg.model, key, None) != value:
            setattr(cfg.model, key, value)
            changed.append(key)
    if logger is not None and changed:
        logger.info("checkpoint model config overrides: %s", ", ".join(changed))
    return changed


def save_checkpoint(
    path,
    model,
    optimizer=None,
    epoch=0,
    stage=1,
    metrics=None,
    model_config=None,
    arch_version=ARCH_VERSION,
):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "stage": stage,
        "metrics": metrics or {},
        "model_config": model_config,
        "arch_version": arch_version,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
    }
    # Write to a sibling temp file and atomically swap it in: a crash or a
    # concurrently running reader can then never observe a half-written zip.
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_payload(path, device=None):
    """Load a raw checkpoint payload (tensors on `device`, default CPU)."""
    return torch.load(path, map_location=device or "cpu")


def load_checkpoint(path, model, optimizer=None, device=None, payload=None):
    if payload is None:
        payload = load_payload(path, device=device)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return {
        "epoch": payload.get("epoch", 0),
        "stage": payload.get("stage", 1),
        "metrics": payload.get("metrics", {}),
        "model_config": payload.get("model_config"),
        "arch_version": payload.get("arch_version", 1),
    }


def checkpoint_paths(checkpoints_dir):
    """Return (best, last) checkpoint file paths under checkpoints_dir."""
    base = Path(checkpoints_dir)
    return base / "best.pt", base / "last.pt"
