r"""Cache frozen Stage-2 encoder features for a subset of the training split.

Usage (from repo root, inside .venv):
    .venv\Scripts\python.exe scripts\cache_features.py --limit 5000

This loads ``best_Stage2.pt``, freezes the encoder in eval mode, runs the
first ``limit`` images from the train split through the CNN, and writes:

    cache/train_features.npy     float16  [N, 49, 2048]
    cache/image_ids.json         list of image id strings
    cache/manifest.json          hash of the checkpoint + limit used
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.split import load_captions, resolve_data_paths  # noqa: E402
from src.data.dataset import ImageCaptioningDataset  # noqa: E402
from src.data.transforms import build_transforms  # noqa: E402
from src.inference.loader import build_inference_model, load_vocab  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import get_device  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=5000,
                        help="number of images to cache")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    device = get_device(args.device or cfg.device)

    # Resolve paths and vocab
    paths = resolve_data_paths(cfg)
    captions = load_captions(paths["captions_file"])
    train_ids = [
        line.strip()
        for line in (paths["splits_dir"] / "train.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_ids = train_ids[: args.limit]

    vocab = load_vocab(cfg)

    # Build model and load checkpoint (encoder frozen)
    model, info = build_inference_model(cfg, vocab, args.checkpoint or None, device)
    model.eval()

    # Prepare output directory
    cache_dir = Path("cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Build transform (eval, no aug)
    transform = build_transforms(cfg.data.image_size, augment=False)

    # Cache features
    features_list = []
    id_list = []

    # Use the dataset to load images (matches train.py path)
    dataset = ImageCaptioningDataset("train", cfg, vocab)
    # Replace the image_ids so we only iterate over our limited set
    dataset.image_ids = train_ids

    # Simple loop without DataLoader overhead
    for iid in train_ids:
        # Check image exists
        img_path = paths["images_dir"] / iid
        if not img_path.exists():
            print(f"[cache] skipping missing: {iid}")
            continue
        # Load and transform image (this matches _load_image from dataset)
        from PIL import Image
        img = Image.open(str(img_path)).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)  # [1,3,224,224]

        # Encode with frozen encoder
        with torch.no_grad():
            features = model.encode(img_tensor)  # [1, 49, 2048]
        features_list.append(features.squeeze(0).cpu().numpy().astype(np.float16))
        id_list.append(iid)

    features_array = np.stack(features_list, axis=0)  # [N, 49, 2048]
    np.save(cache_dir / "train_features.npy", features_array)

    with open(cache_dir / "image_ids.json", "w", encoding="utf-8") as f:
        json.dump(id_list, f, ensure_ascii=False)

    # Manifest for reproducibility
    ckpt_path = Path(args.checkpoint or cfg.paths.checkpoints_dir / "best.pt")
    manifest = {
        "checkpoint": str(ckpt_path),
        "checksum": hashlib.md5(
            ckpt_path.read_bytes() if ckpt_path.exists() else b""
        ).hexdigest(),
        "limit": args.limit,
        "used_ids": id_list,
    }
    with open(cache_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[cache] wrote {len(id_list)} features to {cache_dir}/train_features.npy "
          f"(shape {features_array.shape}), float16")
    print(f"[cache] manifest: {json.dumps(manifest, indent=2)}")


if __name__ == "__main__":
    main()
