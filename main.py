"""
main.py
-------
Command-line entry point. Modes:

  python main.py --mode compare    # train both models and compare
  python main.py --mode sweep      # vary one hyperparameter at a time
  python main.py --mode gridsearch # hyperparameter optimisation
  python main.py --mode quick      # 4-epoch smoke test

Outputs (CSV / JSON / PNG) are written to --out_dir (default ./results).
Trained models are written to --ckpt_dir (default ./checkpoints).
"""
from __future__ import annotations
import argparse, json, os, csv
from dataclasses import asdict
import numpy as np
import torch
import torch.nn as nn

from config import Config
from data import make_dataloaders
from models import build_model, count_parameters
from engine import fit, evaluate, get_device
from metrics import confusion
from visualize import (plot_history, plot_confusion, plot_comparison,
                       save_sample_grid)
import hyperparam as hp


def _make_loaders(cfg):
    return make_dataloaders(cfg)


def _save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def train_and_eval(cfg: Config, model_kind: str, loaders, info, tag: str):
    """Train one model, save curves + confusion matrix, return test metrics."""
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    model = build_model(model_kind, cfg, info["in_channels"])
    n_params = count_parameters(model)
    print(f"\n=== Training {model_kind.upper()} ({n_params:,} parameters) ===")
    model, hist = fit(model, loaders, cfg, info["pos_weight"], verbose=True)

    device = get_device(cfg)
    crit = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(info["pos_weight"], device=device))
    test_loss, test_m, y_true, logits = evaluate(model, loaders["test"], crit, device)

    plot_history(hist, f"{model_kind} training",
                 os.path.join(cfg.out_dir, f"curves_{tag}.png"))
    cm = confusion(y_true, logits)
    plot_confusion(cm, f"{model_kind} confusion (test)",
                   os.path.join(cfg.out_dir, f"confusion_{tag}.png"))

    test_m["n_params"] = n_params
    test_m["train_time_s"] = hist["train_time_s"]
    test_m["best_epoch"] = hist["best_epoch"]
    test_m["confusion"] = cm.tolist()

    # everything predict.py needs to rebuild the model and its preprocessing
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    paths = {"data_root", "out_dir", "ckpt_dir"}   # local paths are not needed
    config = {k: v for k, v in asdict(cfg).items() if k not in paths}
    torch.save({"kind": model_kind, "config": config,
                "mean": info["mean"], "std": info["std"],
                "in_channels": info["in_channels"],
                "state_dict": model.state_dict()},
               os.path.join(cfg.ckpt_dir, f"{tag}.pt"))
    return model, hist, test_m


# ---------------------------------------------------------------------------
# Train both models and compare them
# ---------------------------------------------------------------------------
def mode_compare(cfg: Config, which: str):
    os.makedirs(cfg.out_dir, exist_ok=True)
    loaders, info = _make_loaders(cfg)

    print("Dataset info:", json.dumps(
        {k: v for k, v in info.items() if k not in ("mean", "std")}, indent=2))
    cfg.save(os.path.join(cfg.out_dir, "config.json"))
    _save_json(info, os.path.join(cfg.out_dir, "dataset_info.json"))
    save_sample_grid(loaders, info["mean"], info["std"],
                     os.path.join(cfg.out_dir, "samples.png"))

    kinds = ["dense", "cnn"] if which == "both" else [which]
    results = {}
    for k in kinds:
        _, _, m = train_and_eval(cfg, k, loaders, info, tag=k)
        results[k] = m
        print(f"  {k} test: acc {m['accuracy']:.3f} | "
              f"bal_acc {m['balanced_accuracy']:.3f} | "
              f"F1 {m['f1_notok']:.3f} | recall {m['recall_notok']:.3f}")

    _save_json(results, os.path.join(cfg.out_dir, "comparison.json"))
    if len(results) > 1:
        plot_comparison(results, os.path.join(cfg.out_dir, "comparison.png"))

    with open(os.path.join(cfg.out_dir, "comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = ["model", "accuracy", "balanced_accuracy", "f1_notok",
                "recall_notok", "precision_notok", "error_rate",
                "n_params", "train_time_s", "best_epoch"]
        w.writerow(cols)
        for k, m in results.items():
            w.writerow([k] + [m[c] for c in cols[1:]])
    print(f"\nSaved everything to {cfg.out_dir}/")
    return results


# ---------------------------------------------------------------------------
# Hyperparameter sweeps
# ---------------------------------------------------------------------------
SWEEPS = {
    "lr":           [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "dropout":      [0.0, 0.2, 0.4, 0.6],
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "batch_size":   [8, 16, 32, 64],
}


def mode_sweep(cfg: Config, which: str, param: str):
    """Sweep one hyperparameter (or all of them) and save a CSV + plot for each."""
    os.makedirs(cfg.out_dir, exist_ok=True)
    kinds = ["dense", "cnn"] if which == "both" else [which]
    params = list(SWEEPS) if param == "all" else [param]
    for k in kinds:
        for name in params:
            # dropout is stored separately for each model
            field = f"{k}_dropout" if name == "dropout" else name
            rows = hp.sweep_one(cfg, k, field, SWEEPS[name], _make_loaders)
            path = os.path.join(cfg.out_dir, f"sweep_{k}_{field}.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------
def mode_gridsearch(cfg: Config, which: str):
    os.makedirs(cfg.out_dir, exist_ok=True)
    kind = "cnn" if which in ("both", "cnn") else "dense"
    grid = {
        "lr": [3e-4, 1e-3, 3e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "cnn_dropout" if kind == "cnn" else "dense_dropout": [0.2, 0.4],
    }
    best_cfg, trials = hp.grid_search(cfg, kind, grid, _make_loaders,
                                      metric="f1_notok")
    best_cfg.save(os.path.join(cfg.out_dir, f"best_config_{kind}.json"))
    with open(os.path.join(cfg.out_dir, f"gridsearch_{kind}.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trials[0].keys()))
        w.writeheader(); w.writerows(trials)
    print(f"\nBest config saved to {cfg.out_dir}/best_config_{kind}.json")


# ---------------------------------------------------------------------------
def build_cfg(args) -> Config:
    cfg = Config()
    cfg.data_root = args.data_root
    cfg.out_dir = args.out_dir
    cfg.ckpt_dir = args.ckpt_dir
    cfg.img_size = args.img_size
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.seed = args.seed
    if args.no_augment:
        cfg.augment = False
    if args.mode == "quick":
        cfg.epochs = min(cfg.epochs, 4)
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Cable ok/not-ok classification")
    ap.add_argument("--mode", default="compare",
                    choices=["compare", "sweep", "gridsearch", "quick"])
    ap.add_argument("--model", default="both", choices=["dense", "cnn", "both"])
    ap.add_argument("--data_root", default="./cable")
    ap.add_argument("--param", default="all", choices=["all", *SWEEPS],
                    help="hyperparameter to vary in sweep mode")
    ap.add_argument("--out_dir", default="./results")
    ap.add_argument("--ckpt_dir", default="./checkpoints")
    ap.add_argument("--img_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_augment", action="store_true")
    args = ap.parse_args()

    cfg = build_cfg(args)
    print("Device:", get_device(cfg))
    if args.mode in ("compare", "quick"):
        mode_compare(cfg, args.model)
    elif args.mode == "sweep":
        mode_sweep(cfg, args.model, args.param)
    elif args.mode == "gridsearch":
        mode_gridsearch(cfg, args.model)


if __name__ == "__main__":
    main()
