"""
models.py
---------
The two architectures we compare:

  DenseNet   fully connected network (baseline)
  ConvNet    convolutional network

Both end in a single output neuron because the task is binary
(ok / not_ok). We use BCEWithLogitsLoss in engine.py, so the sigmoid is
applied inside the loss for numerical stability.
"""
from __future__ import annotations
from typing import List
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Dense (fully connected) network
# ---------------------------------------------------------------------------
class DenseNet(nn.Module):
    """Flatten -> [Linear + BN + ReLU + Dropout] xN -> Linear(1).

    Dense networks on images blow up in parameter count, so we scale images
    down before flattening (img_size in config).
    """
    def __init__(self, in_channels: int, img_size: int,
                 hidden: List[int], dropout: float, batchnorm: bool):
        super().__init__()
        in_dim = in_channels * img_size * img_size
        layers: List[nn.Module] = [nn.Flatten()]
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))   # single output logit
        self.net = nn.Sequential(*layers)
        self.apply(_init_weights)

    def forward(self, x):
        return self.net(x).squeeze(1)


# ---------------------------------------------------------------------------
# Convolutional network
# ---------------------------------------------------------------------------
class ConvNet(nn.Module):
    """A stack of conv blocks (feature extractor) + a small dense head.

    Each block is:
        Conv3x3 -> BN -> ReLU  (keeps the spatial size)
        Conv3x3 stride 2 -> BN -> ReLU  (downsamples)

    The stride-2 conv replaces the usual pooling step.
    """
    def __init__(self, in_channels: int, img_size: int, channels: List[int],
                 kernel: int, head_hidden: int, dropout: float, batchnorm: bool):
        super().__init__()
        pad = kernel // 2
        feats: List[nn.Module] = []
        c_prev = in_channels
        for c in channels:
            # feature conv (keeps spatial size)
            feats.append(nn.Conv2d(c_prev, c, kernel, stride=1, padding=pad,
                                   bias=not batchnorm))
            if batchnorm:
                feats.append(nn.BatchNorm2d(c))
            feats.append(nn.ReLU(inplace=True))
            # downsampling conv
            feats.append(nn.Conv2d(c, c, kernel, stride=2, padding=pad,
                                   bias=not batchnorm))
            if batchnorm:
                feats.append(nn.BatchNorm2d(c))
            feats.append(nn.ReLU(inplace=True))
            c_prev = c
        self.features = nn.Sequential(*feats)

        # figure out flattened feature size with a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, img_size, img_size)
            flat = self.features(dummy).flatten(1).shape[1]

        head: List[nn.Module] = [nn.Flatten()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(flat, head_hidden))
        head.append(nn.ReLU(inplace=True))
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(head_hidden, 1))
        self.classifier = nn.Sequential(*head)
        self.apply(_init_weights)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x).squeeze(1)


# ---------------------------------------------------------------------------
# Weight initialisation
# ---------------------------------------------------------------------------
def _init_weights(m: nn.Module):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def build_model(kind: str, cfg, in_channels: int) -> nn.Module:
    if kind == "dense":
        return DenseNet(in_channels, cfg.img_size, cfg.dense_hidden,
                        cfg.dense_dropout, cfg.dense_batchnorm)
    elif kind == "cnn":
        return ConvNet(in_channels, cfg.img_size, cfg.cnn_channels, cfg.cnn_kernel,
                       cfg.cnn_head_hidden, cfg.cnn_dropout, cfg.cnn_batchnorm)
    raise ValueError(f"unknown model kind: {kind}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
