"""
hyperparam.py
-------------
Hyperparameter studies:

  sweep_one     vary one hyperparameter, keep everything else fixed
  grid_search   try all combinations, select on the validation set
"""
from __future__ import annotations
from typing import Dict, List, Any
import copy
import itertools
import os
import numpy as np
import torch
import torch.nn as nn

from config import Config
from models import build_model
from engine import fit, evaluate, get_device
from metrics import compute_metrics
from visualize import plot_sweep


def _train_eval_once(cfg: Config, model_kind: str, loaders, info, verbose=False):
    """Train one model with the given cfg and return metrics on every split."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(model_kind, cfg, info["in_channels"])
    model, hist = fit(model, loaders, cfg, info["pos_weight"], verbose=verbose)

    device = get_device(cfg)
    crit = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(info["pos_weight"], device=device))
    out = {}
    for split in ["train", "val", "test"]:
        _, m, _, _ = evaluate(model, loaders[split], crit, device)
        out[split] = m
    return out, hist


# ---------------------------------------------------------------------------
# One-hyperparameter influence study
# ---------------------------------------------------------------------------
def sweep_one(cfg: Config, model_kind: str, param_name: str, values: List[Any],
              make_loaders, metric: str = "f1_notok",
              logx: bool = False):
    """Train one model per value of `param_name`, keep everything else fixed.

    `make_loaders(cfg)` returns (loaders, info). We rebuild loaders every
    time because some hyperparameters (img_size, batch_size, augmentation
    switches) change the data pipeline itself.
    """
    train_s, val_s, test_s = [], [], []
    rows = []
    print(f"  [{model_kind}] sweeping {param_name} over {values}")
    for v in values:
        c = copy.deepcopy(cfg)
        setattr(c, param_name, v)
        loaders, info = make_loaders(c)
        res, _ = _train_eval_once(c, model_kind, loaders, info, verbose=False)
        train_s.append(res["train"][metric])
        val_s.append(res["val"][metric])
        test_s.append(res["test"][metric])
        rows.append({"model": model_kind, "param": param_name, "value": v,
                     "train": res["train"][metric],
                     "val": res["val"][metric], "test": res["test"][metric]})
        print(f"    {param_name}={v!r:>10} -> "
              f"train {res['train'][metric]:.3f} | "
              f"val {res['val'][metric]:.3f} | "
              f"test {res['test'][metric]:.3f}")

    os.makedirs(cfg.out_dir, exist_ok=True)
    plot_sweep(param_name, values, metric, train_s, val_s, test_s,
               os.path.join(cfg.out_dir, f"sweep_{model_kind}_{param_name}.png"),
               logx=logx)
    return rows


# ---------------------------------------------------------------------------
# Hyperparameter optimisation (grid search)
# ---------------------------------------------------------------------------
def grid_search(cfg: Config, model_kind: str, grid: Dict[str, List[Any]],
                make_loaders, metric: str = "f1_notok"):
    """Plain grid search over the cartesian product of `grid`.

    Selection is done on the VALIDATION metric so the test set stays clean.
    Returns the best Config and a table of all trials.
    """
    keys = list(grid.keys())
    best_val = -np.inf
    best_cfg = None
    trials = []
    combos = list(itertools.product(*[grid[k] for k in keys]))
    print(f"  grid search: {len(combos)} combinations over {keys}")
    for combo in combos:
        c = copy.deepcopy(cfg)
        for k, v in zip(keys, combo):
            setattr(c, k, v)
        loaders, info = make_loaders(c)
        res, _ = _train_eval_once(c, model_kind, loaders, info, verbose=False)
        val_score = res["val"][metric]
        trials.append({**dict(zip(keys, combo)),
                       "val_" + metric: val_score,
                       "test_" + metric: res["test"][metric]})
        print(f"    {dict(zip(keys, combo))} -> val {val_score:.3f}")
        if val_score > best_val:
            best_val = val_score
            best_cfg = c
    print(f"  best val {metric} = {best_val:.3f}")
    return best_cfg, trials
