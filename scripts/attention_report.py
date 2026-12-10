"""Measure caption quality + attention health for a checkpoint.

This is the instrument that was missing: BLEU alone cannot tell whether the
decoder is actually using its attention. Run it on a split and read the health
block:

    entropy      mean spatial entropy in nats; ln(49) = 3.8918 is uniform
    ratio_median median per-word max/min attention ratio; ~1.0 is uniform
    saturated    fraction of tanh activations pinned at +-1 (additive scoring)
    beta         mean beta gate; near 0 means the decoder ignores the context

Examples:
    python scripts/attention_report.py --checkpoint checkpoints/best_Stage2.pt
    python scripts/attention_report.py --checkpoint checkpoints/best_attention.pt --limit 500
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import ImageCaptioningDataset, collate_fn  # noqa: E402
from src.data.split import load_captions, resolve_data_paths  # noqa: E402
from src.data.tokenizer import tokenize  # noqa: E402
from src.inference.loader import build_inference_model, load_vocab  # noqa: E402
from src.training.validate import validate_captions  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import get_device  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=200, help="images to score")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    device = get_device(args.device or cfg.device)

    vocab = load_vocab(cfg)
    model, info = build_inference_model(cfg, vocab, args.checkpoint, device)

    paths = resolve_data_paths(cfg)
    split_ids = [
        line.strip()
        for line in (paths["splits_dir"] / f"{args.split}.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    dataset = ImageCaptioningDataset(args.split, cfg, vocab, image_ids=split_ids)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    captions = load_captions(paths["captions_file"])
    references = {
        iid: [tokenize(c) for c in captions.get(iid, [])] for iid in split_ids
    }

    metrics, samples = validate_captions(
        model,
        loader,
        vocab,
        device,
        references,
        max_length=cfg.inference.max_length,
        max_samples=args.limit,
    )

    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": info["epoch"],
        "stage": info["stage"],
        "arch_version": info["arch_version"],
        "split": args.split,
        "items": len(samples),
        "bleu": {n: round(metrics[n], 4) for n in (1, 2, 3, 4)},
        "attention": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in metrics["attention_health"].items()
        },
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
