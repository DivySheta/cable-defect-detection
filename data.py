"""
data.py
-------
Everything around the dataset:

  build_index         recombine the MVTec folders into ok / not_ok
  stratified_split    60 / 20 / 20 train / val / test split
  build_transforms    scaling, augmentation (train only), normalisation

The recombination step is needed because the original train folder only contains
"good" cables, so it cannot be used as-is. We combine all good images into
class "ok" and every defect folder into class "not_ok", then make our own
60 / 20 / 20 stratified split.
"""
from __future__ import annotations
import os
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from sklearn.model_selection import train_test_split

# class indices used everywhere in the project
CLASS_OK = 0       # good cables
CLASS_NOT_OK = 1   # any defect
CLASS_NAMES = ["ok", "not_ok"]

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ---------------------------------------------------------------------------
# Recombination of the dataset
# ---------------------------------------------------------------------------
def _list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(IMG_EXTS)
    ]


def build_index(data_root: str) -> Tuple[List[str], List[int]]:
    """
    Return (paths, labels) for the recombined dataset:
        ok      = train/good  +  test/good
        not_ok  = test/<any defect folder>
    """
    train_good = os.path.join(data_root, "train", "good")
    test_dir = os.path.join(data_root, "test")

    if not os.path.isdir(test_dir):
        raise FileNotFoundError(
            f"Could not find '{test_dir}'. Expected:\n"
            f"  {data_root}/train/good/*.png\n"
            f"  {data_root}/test/good/*.png\n"
            f"  {data_root}/test/<defect>/*.png")

    paths: List[str] = []
    labels: List[int] = []

    # "ok" class: train/good + test/good
    ok_paths = _list_images(train_good) + _list_images(os.path.join(test_dir, "good"))
    paths += ok_paths
    labels += [CLASS_OK] * len(ok_paths)

    # "not_ok" class: every test sub-folder except "good"
    for sub in sorted(os.listdir(test_dir)):
        subdir = os.path.join(test_dir, sub)
        if not os.path.isdir(subdir) or sub == "good":
            continue
        defect_paths = _list_images(subdir)
        paths += defect_paths
        labels += [CLASS_NOT_OK] * len(defect_paths)

    if len(paths) == 0:
        raise RuntimeError(f"No images found under {data_root}.")
    return paths, labels


# ---------------------------------------------------------------------------
# Stratified train / val / test split
# ---------------------------------------------------------------------------
def stratified_split(paths: List[str], labels: List[int],
                     val_fraction: float, test_fraction: float, seed: int):
    """Stratified 60 / 20 / 20 split keeping the class ratio in every split."""
    labels_np = np.array(labels)
    idx = np.arange(len(paths))

    # first peel off the test set
    idx_trainval, idx_test = train_test_split(
        idx, test_size=test_fraction, stratify=labels_np, random_state=seed)

    # then split the remainder into train and validation
    rel_val = val_fraction / (1.0 - test_fraction)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=rel_val,
        stratify=labels_np[idx_trainval], random_state=seed)

    def take(ix):
        return [paths[i] for i in ix], [labels[i] for i in ix]

    return take(idx_train), take(idx_val), take(idx_test)


# ---------------------------------------------------------------------------
# Scaling, augmentation, normalisation
# ---------------------------------------------------------------------------
class AddGaussianNoise:
    """Add Gaussian noise to a tensor (used as a final augmentation step)."""
    def __init__(self, std: float):
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return x
        return x + torch.randn_like(x) * self.std


def build_transforms(cfg, mean, std, train: bool):
    """Compose the transform pipeline.

    Scaling happens for every split.
    Augmentation is applied to TRAINING images only.
    """
    n_ch = 1 if cfg.grayscale else 3
    ops = []

    # --- image scaling (and optional grayscale) ---
    if cfg.grayscale:
        ops.append(transforms.Grayscale(num_output_channels=1))
    ops.append(transforms.Resize((cfg.img_size, cfg.img_size)))

    # --- data augmentation (train split only) ---
    if train and cfg.augment:
        if cfg.aug_hflip:
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        if cfg.aug_vflip:
            ops.append(transforms.RandomVerticalFlip(p=0.5))
        if cfg.aug_rotation_deg > 0:
            ops.append(transforms.RandomRotation(cfg.aug_rotation_deg))
        if cfg.aug_color_jitter > 0 and not cfg.grayscale:
            cj = cfg.aug_color_jitter
            ops.append(transforms.ColorJitter(brightness=cj, contrast=cj, saturation=cj))

    # tensor conversion + normalisation
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean[:n_ch], std[:n_ch]))

    # additive noise (augmentation step, only during training)
    if train and cfg.augment and cfg.aug_gauss_noise_std > 0:
        ops.append(AddGaussianNoise(cfg.aug_gauss_noise_std))

    return transforms.Compose(ops)


# ---------------------------------------------------------------------------
# Dataset class & in-memory cache (decoded images cached at chosen size)
# ---------------------------------------------------------------------------
_IMG_CACHE: dict = {}


def _get_resized(path: str, size: int):
    key = (path, size)
    img = _IMG_CACHE.get(key)
    if img is None:
        img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
        _IMG_CACHE[key] = img
    return img


class CableDataset(Dataset):
    def __init__(self, paths: List[str], labels: List[int], transform,
                 cache_size: int, grayscale: bool = False):
        self.labels = labels
        self.transform = transform
        self._imgs = [_get_resized(p, cache_size) for p in paths]

    def __len__(self):
        return len(self._imgs)

    def __getitem__(self, i):
        x = self.transform(self._imgs[i])
        y = torch.tensor(self.labels[i], dtype=torch.float32)
        return x, y


def _estimate_mean_std(paths, img_size, grayscale, max_imgs=200):
    """Per-channel mean/std for normalisation (computed once on the training set)."""
    n_ch = 1 if grayscale else 3
    to_t = transforms.ToTensor()
    gs = transforms.Grayscale(1) if grayscale else None
    cache_size = int(round(img_size * 1.15))
    sample = paths[:max_imgs]
    acc = torch.zeros(n_ch)
    acc_sq = torch.zeros(n_ch)
    n = 0
    for p in sample:
        img = _get_resized(p, cache_size)
        if gs is not None:
            img = gs(img)
        x = to_t(img)
        acc += x.mean(dim=(1, 2))
        acc_sq += (x ** 2).mean(dim=(1, 2))
        n += 1
    mean = acc / n
    var = (acc_sq / n) - mean ** 2
    std = torch.sqrt(torch.clamp(var, min=1e-6))
    mean3 = torch.cat([mean, mean.new_full((3 - n_ch,), 0.5)])
    std3 = torch.cat([std, std.new_full((3 - n_ch,), 0.5)])
    return mean3.tolist(), std3.tolist()


def make_dataloaders(cfg):
    """Build train / val / test dataloaders and return some bookkeeping info."""
    # recombine into ok / not_ok
    paths, labels = build_index(cfg.data_root)

    # stratified split
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = stratified_split(
        paths, labels, cfg.val_fraction, cfg.test_fraction, cfg.seed)

    # normalisation stats from training images
    mean, std = _estimate_mean_std(tr_p, cfg.img_size, cfg.grayscale)

    # scaling + augmentation pipelines
    tf_train = build_transforms(cfg, mean, std, train=True)
    tf_eval = build_transforms(cfg, mean, std, train=False)
    cache_size = int(round(cfg.img_size * 1.15))

    ds_train = CableDataset(tr_p, tr_y, tf_train, cache_size, cfg.grayscale)
    ds_val = CableDataset(va_p, va_y, tf_eval, cache_size, cfg.grayscale)
    ds_test = CableDataset(te_p, te_y, tf_eval, cache_size, cfg.grayscale)

    # BatchNorm cannot train on a single image, so drop a last batch of size 1
    drop_last = len(ds_train) % cfg.batch_size == 1

    g = torch.Generator().manual_seed(cfg.seed)
    loaders = {
        "train": DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True,
                            num_workers=cfg.num_workers, generator=g, drop_last=drop_last),
        "val":   DataLoader(ds_val,   batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers),
        "test":  DataLoader(ds_test,  batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers),
    }

    # class imbalance -> positive-class weight for BCE
    n_ok = sum(1 for y in tr_y if y == CLASS_OK)
    n_notok = sum(1 for y in tr_y if y == CLASS_NOT_OK)
    pos_weight = n_ok / max(n_notok, 1)

    info = {
        "n_total": len(paths),
        "counts_all": {"ok": labels.count(CLASS_OK), "not_ok": labels.count(CLASS_NOT_OK)},
        "counts_train": {"ok": n_ok, "not_ok": n_notok},
        "counts_val":   {"ok": va_y.count(CLASS_OK), "not_ok": va_y.count(CLASS_NOT_OK)},
        "counts_test":  {"ok": te_y.count(CLASS_OK), "not_ok": te_y.count(CLASS_NOT_OK)},
        "mean": mean, "std": std,
        "pos_weight": pos_weight,
        "in_channels": 1 if cfg.grayscale else 3,
    }
    return loaders, info
