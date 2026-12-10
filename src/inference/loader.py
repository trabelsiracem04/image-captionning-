"""Shared helpers for loading the vocabulary, model and preprocessing pipeline.

Used by the CLI entry points (predict.py / evaluate.py) and by the web backend so
the inference setup is defined exactly once.
"""

from src.data.split import load_captions, resolve_data_paths
from src.data.tokenizer import tokenize
from src.data.transforms import build_transforms
from src.data.vocabulary import Vocabulary
from src.models.caption_model import build_caption_model
from src.utils.checkpoints import apply_model_config, load_checkpoint, load_payload


def load_vocab(cfg) -> Vocabulary:
    """Build the training-split vocabulary exactly as train.py does."""
    paths = resolve_data_paths(cfg)
    train_ids = [
        line.strip()
        for line in (paths["splits_dir"] / "train.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    captions = load_captions(paths["captions_file"])
    tokens = []
    for iid in train_ids:
        for caption in captions.get(iid, []):
            tokens.extend(tokenize(caption))
    return Vocabulary(tokens, min_freq=getattr(cfg.data, "min_freq", 1))


def build_inference_model(cfg, vocab, checkpoint, device):
    """Build the model from the checkpoint's architecture, load weights, eval.

    Newer checkpoints carry their own ``model_config``; applying it means an
    attention architecture change (dot-product scoring, LayerNorm input) loads
    without editing the config file, while legacy checkpoints without it fall
    back to the current config (additive scoring, no normalization).
    """
    payload = load_payload(checkpoint, device="cpu")
    apply_model_config(cfg, payload.get("model_config"))
    model = build_caption_model(cfg, vocab).to(device)
    info = load_checkpoint(checkpoint, model, device=device, payload=payload)
    model.eval()
    return model, info


def build_transform(cfg):
    """Eval-time image transform (no augmentation)."""
    return build_transforms(cfg.data.image_size, augment=False)
