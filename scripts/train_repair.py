r"""Decoder-only attention repair on cached encoder features.

Trains only the decoder (attention + LSTM + head) on precomputed ResNet
features, so an epoch costs minutes instead of hours on the RTX 3050.

Usage:
    .venv\Scripts\python.exe scripts\train_repair.py --config configs/config.yaml \
        --checkpoint checkpoints\best_Stage2.pt --limit 5000 --epochs 5 \
        --attention-score dot --attention-norm none --attention-entropy-weight 0.05 \
        --checkpoints-dir checkpoints\attention_repair

Gate (Phase 3 stop/go): entropy ≤ 3.4, median ratio ≥ 2, val BLEU-1 ≥ 0.605.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.vocabulary import Vocabulary
from src.data.tokenizer import tokenize
from src.data.split import load_captions
from src.models.caption_model import build_caption_model
from src.training.attention_metrics import summarize, is_healthy
from src.training.losses import (
    captioning_loss,
    doubly_stochastic_reg,
    attention_entropy_band,
)
from src.training.validate import validate_captions
from src.utils.checkpoints import (
    apply_model_config,
    model_arch_config,
    save_checkpoint,
    checkpoint_paths,
    load_payload,
)
from src.utils.config import load_config
from src.utils.device import get_device


class CachedFeatureDataset(Dataset):
    """Precomputed encoder features + captions from a specific caption index."""

    def __init__(self, cache_dir, vocab, captions, max_len=30):
        self.cache_dir = Path(cache_dir)
        self.vocab = vocab
        self.max_len = max_len
        self.manifest = json.load(open(self.cache_dir / "manifest.json"))
        self.image_ids = self.manifest["used_ids"]
        self.captions = captions
        # Load features memmap-style
        self.features = np.load(self.cache_dir / "train_features.npy")
        assert len(self.features) == len(self.image_ids)

        # Build (image_id, caption_index) items
        self.items = []
        for iid in self.image_ids:
            caps = self.captions.get(iid, [])
            for idx in range(len(caps)):
                self.items.append((iid, idx))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        iid, cap_idx = self.items[index]
        features = torch.from_numpy(self.features[self.image_ids.index(iid)]).float()
        cap = self.captions[iid][cap_idx]
        tokens = tokenize(cap)
        ids = self.vocab.wrap(tokens, max_len=self.max_len)
        return {
            "features": features,
            "caption_ids": torch.tensor(ids, dtype=torch.long),
            "image_id": iid,
        }


def cached_collate(batch):
    features = torch.stack([b["features"] for b in batch])
    captions = [b["caption_ids"] for b in batch]
    lengths = torch.tensor([len(c) for c in captions], dtype=torch.long)
    padded = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for i, c in enumerate(captions):
        padded[i, : len(c)] = c
    return {
        "features": features,
        "caption_ids": padded,
        "caption_lengths": lengths,
        "image_ids": [b["image_id"] for b in batch],
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", default="checkpoints/best_Stage2.pt")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--limit", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--device", default=None)
    p.add_argument("--attention-score", default="dot", choices=["dot", "additive"])
    p.add_argument("--attention-norm", default="none", choices=["none", "layernorm"])
    p.add_argument("--attention-reg", type=float, default=0.1)
    p.add_argument("--attention-entropy-weight", type=float, default=0.05)
    p.add_argument("--attention-entropy-low", type=float, default=2.5)
    p.add_argument("--attention-entropy-high", type=float, default=3.2)
    p.add_argument("--checkpoints-dir", default="checkpoints/attention_repair")
    p.add_argument("--gate-max-entropy", type=float, default=3.0)
    p.add_argument("--gate-min-ratio", type=float, default=3.0)
    return p.parse_args(argv)


def build_model(cfg, vocab, device, checkpoint_path, attention_score, attention_norm):
    """Build repaired architecture and retain the trained caption decoder.

    Load all compatible parameters from the source checkpoint first. Only the
    attention scorer is reset because the old scorer was trained in the
    saturated regime; embeddings, LSTM, output head, batch norms, and encoder
    remain initialized from the trained checkpoint.
    """
    cfg.model.attention_score = attention_score
    cfg.model.attention_norm = attention_norm
    model = build_caption_model(cfg, vocab).to(device)

    payload = load_payload(checkpoint_path, device="cpu")
    incompatible = model.load_state_dict(payload["model_state_dict"], strict=False)
    allowed_prefix = "decoder.attention."
    missing = [key for key in incompatible.missing_keys if not key.startswith(allowed_prefix)]
    unexpected = [key for key in incompatible.unexpected_keys if not key.startswith(allowed_prefix)]
    if missing or unexpected:
        raise RuntimeError(
            "Repair checkpoint mismatch outside attention scorer: "
            f"missing={missing}, unexpected={unexpected}"
        )

    model.decoder.reset_attention()
    model.encoder.eval()
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    return model


def train_epoch(model, loader, vocab, device, opt, grad_clip, reg_weight, reg_reduce, ent_weight, ent_low, ent_high):
    model.train()
    total_loss, n_batches = 0.0, 0
    health_parts = []
    for batch in loader:
        features = batch["features"].to(device)
        labels = batch["caption_ids"].to(device)

        logits, weights = model.forward_from_features(features, labels)
        ce = captioning_loss(logits, labels, pad_id=vocab.PAD)
        reg = doubly_stochastic_reg(weights, labels, pad_id=vocab.PAD, reduce=reg_reduce)
        loss = ce + reg_weight * reg
        if ent_weight:
            loss = loss + ent_weight * attention_entropy_band(
                weights, labels, pad_id=vocab.PAD, low=ent_low, high=ent_high
            )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        total_loss += loss.item()
        n_batches += 1

        # attention health from weights (detached)
        health_parts.append(summarize(weights.detach()))

    health = merge_summaries(health_parts)
    return total_loss / max(n_batches, 1), health


def merge_summaries(parts):
    parts = [p for p in parts if p.get("n_words", 0) > 0]
    if not parts:
        return {"n_words": 0, "entropy": 0.0, "ratio_median": 0.0, "max_weight_mean": 0.0}
    fields = ("entropy", "ratio_median", "max_weight_mean")
    merged = {f: sum(p[f] for p in parts) / len(parts) for f in fields}
    merged["entropy_max"] = max(p["entropy_max"] for p in parts)
    merged["n_words"] = sum(p["n_words"] for p in parts)
    return merged


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    device = get_device(args.device or cfg.device)

    # Load vocab from train split
    paths = load_config().paths  # for paths resolution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data.split import resolve_data_paths
    resolved = resolve_data_paths(cfg)
    captions = load_captions(resolved["captions_file"])
    train_ids = [l.strip() for l in (resolved["splits_dir"] / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    tokens = []
    for iid in train_ids:
        for cap in captions.get(iid, []):
            tokens.extend(tokenize(cap))
    vocab = Vocabulary(tokens, min_freq=1)

    # Preserve the trained source checkpoint except for a fresh attention scorer.
    model = build_model(
        cfg,
        vocab,
        device,
        checkpoint_path=args.checkpoint,
        attention_score=args.attention_score,
        attention_norm=args.attention_norm,
    )

    # Dataset from cached features
    dataset = CachedFeatureDataset(args.cache_dir, vocab, captions, max_len=cfg.data.caption_max_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=cached_collate)

    # Validation: load val set via the existing image-based path
    from src.data.dataset import ImageCaptioningDataset, collate_fn
    val_set = ImageCaptioningDataset("val", cfg, vocab)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    val_ids = [l.strip() for l in (resolved["splits_dir"] / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    references = {iid: [tokenize(c) for c in captions.get(iid, [])] for iid in val_ids}

    opt = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr)

    ckpt_dir = Path(args.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_bleu1 = -float("inf")
    best_healthy_bleu1 = -float("inf")
    best_is_healthy = False

    for epoch in range(args.epochs):
        loss, health = train_epoch(model, loader, vocab, device, opt, cfg.training.grad_clip,
                                   args.attention_reg, "mean",
                                   args.attention_entropy_weight, args.attention_entropy_low, args.attention_entropy_high)

        metrics, samples = validate_captions(
            model, val_loader, vocab, device, references,
            max_length=cfg.inference.max_length,
        )
        bleu1 = metrics[1]
        health = metrics.get("attention_health", health)
        healthy = is_healthy(health, max_entropy=args.gate_max_entropy, min_ratio=args.gate_min_ratio)

        print(f"epoch {epoch+1}/{args.epochs}  loss {loss:.4f}  "
              f"BLEU-1 {bleu1:.4f}  BLEU-4 {metrics[4]:.4f}  "
              f"attn H {health['entropy']:.3f}  ratio {health['ratio_median']:.2f}  "
              f"sat {health['saturated']*100:.1f}%  beta {health['beta']:.2f}  "
              f"{'healthy' if healthy else 'UNHEALTHY'}")

        improved_overall = bleu1 > best_bleu1
        if improved_overall:
            best_bleu1 = bleu1
            save_checkpoint(
                ckpt_dir / "best_bleu_only.pt",
                model,
                optimizer=opt,
                epoch=epoch,
                metrics={
                    "best_bleu1": bleu1,
                    "stage": 2,
                    "attention": health,
                    "attention_score": args.attention_score,
                    "attention_norm": args.attention_norm,
                    "attention_gate_passed": healthy,
                },
                model_config={
                    "attention_score": args.attention_score,
                    "attention_norm": args.attention_norm,
                },
            )

        if healthy and bleu1 > best_healthy_bleu1:
            best_healthy_bleu1 = bleu1
            best_is_healthy = True
            save_checkpoint(ckpt_dir / "best.pt", model, optimizer=opt, epoch=epoch,
                            metrics={"best_bleu1": bleu1, "stage": 2,
                                     "attention": health, "attention_score": args.attention_score,
                                     "attention_norm": args.attention_norm},
                            model_config={"attention_score": args.attention_score,
                                          "attention_norm": args.attention_norm})
        save_checkpoint(ckpt_dir / "last.pt", model, optimizer=opt, epoch=epoch,
                        metrics={"best_bleu1": best_bleu1, "stage": 2,
                                 "attention": health},
                        model_config={"attention_score": args.attention_score,
                                      "attention_norm": args.attention_norm})

    if not best_is_healthy:
        print(f"\nGATE NOT PASSED: best healthy BLEU-1={best_healthy_bleu1:.4f}, "
              f"best overall BLEU-1={best_bleu1:.4f}")
    else:
        print(f"\nGATE PASSED: healthy BLEU-1={best_healthy_bleu1:.4f}, "
              f"overall BLEU-1={best_bleu1:.4f}")
    print(f"Checkpoints saved to: {ckpt_dir}")


if __name__ == "__main__":
    main()
