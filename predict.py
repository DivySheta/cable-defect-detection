"""
predict.py
----------
Classify cable images with a trained model.

  python predict.py path/to/image.png [more images ...]
  python predict.py image.png --checkpoint checkpoints/dense.pt
"""
from __future__ import annotations
import argparse

import torch

from config import Config
from data import CLASS_NAMES, CLASS_NOT_OK, CLASS_OK, CableDataset, build_transforms
from models import build_model


def load_model(path: str):
    """Rebuild the model and the preprocessing it was trained with."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**ckpt["config"])
    model = build_model(ckpt["kind"], cfg, ckpt["in_channels"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    transform = build_transforms(cfg, ckpt["mean"], ckpt["std"], train=False)
    return model, transform, cfg


@torch.no_grad()
def predict(paths, checkpoint: str):
    """Return a list of (path, label, defect score between 0 and 1)."""
    model, transform, cfg = load_model(checkpoint)
    # reuse the dataset class so images are resized exactly as in training
    cache_size = int(round(cfg.img_size * 1.15))
    ds = CableDataset(paths, [0] * len(paths), transform, cache_size, cfg.grayscale)
    results = []
    for i, path in enumerate(paths):
        score = torch.sigmoid(model(ds[i][0].unsqueeze(0))).item()
        label = CLASS_NAMES[CLASS_NOT_OK if score >= 0.5 else CLASS_OK]
        results.append((path, label, score))
    return results


def main():
    ap = argparse.ArgumentParser(description="Classify cable images as ok / not_ok")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--checkpoint", default="checkpoints/cnn.pt")
    args = ap.parse_args()
    for path, label, score in predict(args.images, args.checkpoint):
        print(f"{path}: {label} (defect score {score:.2f})")


if __name__ == "__main__":
    main()
