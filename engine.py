"""
engine.py
---------
Training and evaluation of the networks.

What lives here:
    * Adam optimiser (with weight decay = L2 regularisation)
    * BCEWithLogitsLoss with pos_weight to handle the class imbalance
    * The main training loop (fit) with minibatches and progress monitoring
    * Early stopping on validation loss
    * Evaluation helper that reuses the same loss / metrics
"""
from __future__ import annotations
from typing import Dict, Tuple
import copy
import time
import numpy as np
import torch
import torch.nn as nn

from metrics import compute_metrics


def get_device(cfg) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


def make_optimizer(model, cfg):
    if cfg.optimizer.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                betas=(cfg.beta1, cfg.beta2),
                                weight_decay=cfg.weight_decay)
    elif cfg.optimizer.lower() == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.beta1,
                               weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """Run a full pass over a loader. Returns (mean_loss, metrics, y_true, logits)."""
    model.eval()
    losses, ys, logits = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        losses.append(loss.item() * x.size(0))
        ys.append(y.cpu().numpy())
        logits.append(out.cpu().numpy())
    y_true = np.concatenate(ys)
    log = np.concatenate(logits)
    mean_loss = float(np.sum(losses) / len(y_true))
    return mean_loss, compute_metrics(y_true, log), y_true, log


# ---------------------------------------------------------------------------
# Main training loop with early stopping
# ---------------------------------------------------------------------------
def fit(model, loaders, cfg, pos_weight: float, verbose: bool = True):
    """Train the model. Returns (model_with_best_weights, history)."""
    device = get_device(cfg)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    optimizer = make_optimizer(model, cfg)

    history = {k: [] for k in
               ["epoch", "train_loss", "val_loss", "train_er", "val_er", "val_f1"]}
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience_left = cfg.early_stopping_patience
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        # ---- one epoch over the training minibatches ----
        model.train()
        run = 0.0
        n = 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            run += loss.item() * x.size(0)
            n += x.size(0)
        train_loss = run / n

        # ---- monitor train + val performance ----
        tr_loss_eval, tr_m, _, _ = evaluate(model, loaders["train"], criterion, device)
        va_loss, va_m, _, _ = evaluate(model, loaders["val"], criterion, device)

        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss_eval)
        history["val_loss"].append(va_loss)
        history["train_er"].append(tr_m["error_rate"])
        history["val_er"].append(va_m["error_rate"])
        history["val_f1"].append(va_m["f1_notok"])

        if verbose:
            print(f"  epoch {epoch:3d} | train_loss {tr_loss_eval:.4f} "
                  f"val_loss {va_loss:.4f} | train_ER {tr_m['error_rate']:.3f} "
                  f"val_ER {va_m['error_rate']:.3f} val_F1 {va_m['f1_notok']:.3f}")

        # ---- early stopping ----
        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_left = cfg.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                if verbose:
                    print(f"  early stopping at epoch {epoch} "
                          f"(best epoch {best_epoch}, val_loss {best_val:.4f})")
                break

    # restore best weights
    model.load_state_dict(best_state)
    history["train_time_s"] = time.time() - t0
    history["best_epoch"] = best_epoch
    return model, history
