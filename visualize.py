"""
visualize.py
------------
Plotting helpers for the project: training curves, confusion matrices,
sweep curves and the comparison bar chart. All figures are saved as PNG.
"""
from __future__ import annotations
import os
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import CLASS_NAMES


def plot_history(history: Dict, title: str, path: str):
    """Loss and error rate vs. epoch — one figure per model."""
    ep = history["epoch"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    ax[0].plot(ep, history["train_loss"], label="train")
    ax[0].plot(ep, history["val_loss"], label="val")
    ax[0].axvline(history.get("best_epoch", ep[-1]), ls="--", c="grey", lw=1,
                  label="best (early stop)")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].set_title("Loss")
    ax[0].legend()

    ax[1].plot(ep, history["train_er"], label="train")
    ax[1].plot(ep, history["val_er"], label="val")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("error rate")
    ax[1].set_title("Error rate")
    ax[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, title: str, path: str):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=14)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sweep(param_name: str, values: List, metric_name: str,
               train_vals: List[float], val_vals: List[float],
               test_vals: List[float], path: str, logx: bool = False):
    """Metric on every split for one hyperparameter sweep."""
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [str(v) for v in values]
    ax.plot(xs, train_vals, "o-", label="train")
    ax.plot(xs, val_vals, "s-", label="val")
    ax.plot(xs, test_vals, "^-", label="test")
    ax.set_xlabel(param_name); ax.set_ylabel(metric_name)
    ax.set_title(f"Influence of '{param_name}' on {metric_name}")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(results: Dict[str, Dict[str, float]], path: str):
    """Bar chart comparing dense vs. cnn across several metrics."""
    metrics = ["accuracy", "balanced_accuracy", "f1_notok", "recall_notok"]
    models = list(results.keys())
    x = np.arange(len(metrics))
    w = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate(models):
        vals = [results[m][k] for k in metrics]
        ax.bar(x + i * w, vals, w, label=m)
    ax.set_xticks(x + w * (len(models) - 1) / 2)
    ax.set_xticklabels(metrics, rotation=15)
    ax.set_ylim(0, 1.05); ax.set_ylabel("score")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_sample_grid(loaders, mean, std, path, n=8):
    """Show a small grid of (augmented) training samples."""
    import torch
    mean_t = torch.tensor(mean).view(-1, 1, 1)
    std_t = torch.tensor(std).view(-1, 1, 1)
    xs, ys = next(iter(loaders["train"]))
    n = min(n, xs.size(0))
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.4))
    if n == 1:
        axes = [axes]
    for i in range(n):
        img = xs[i] * std_t[:xs.size(1)] + mean_t[:xs.size(1)]
        img = img.clamp(0, 1).permute(1, 2, 0).numpy()
        if img.shape[2] == 1:
            axes[i].imshow(img[:, :, 0], cmap="gray")
        else:
            axes[i].imshow(img)
        axes[i].set_title(CLASS_NAMES[int(ys[i])], fontsize=9)
        axes[i].axis("off")
    fig.suptitle("Augmented training samples")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
