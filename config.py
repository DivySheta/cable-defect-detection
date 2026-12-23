"""
config.py
---------
All hyperparameters and paths in one place so a single dataclass can be edited
for every experiment (sweeps, grid search, etc.).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List
import json


@dataclass
class Config:
    # ---- data ----
    data_root: str = "./cable"
    img_size: int = 64
    grayscale: bool = False
    val_fraction: float = 0.20
    test_fraction: float = 0.20
    seed: int = 0

    # ---- augmentation ----
    augment: bool = True
    aug_hflip: bool = True
    aug_vflip: bool = True
    aug_rotation_deg: float = 15.0
    aug_color_jitter: float = 0.15
    aug_gauss_noise_std: float = 0.03

    # ---- dense model ----
    dense_hidden: List[int] = field(default_factory=lambda: [512, 128])
    dense_dropout: float = 0.4
    dense_batchnorm: bool = True

    # ---- cnn model ----
    cnn_channels: List[int] = field(default_factory=lambda: [16, 32, 64, 128])
    cnn_kernel: int = 3
    cnn_head_hidden: int = 128
    cnn_dropout: float = 0.4
    cnn_batchnorm: bool = True

    # ---- training ----
    optimizer: str = "adam"
    lr: float = 5e-4
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 60
    early_stopping_patience: int = 12

    # ---- bookkeeping ----
    out_dir: str = "./results"
    ckpt_dir: str = "./checkpoints"
    num_workers: int = 0
    device: str = "auto"

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            return cls(**json.load(f))
