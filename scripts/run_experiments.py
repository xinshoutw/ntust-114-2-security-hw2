"""Batch-run all configurations across multiple seeds and emit aggregated
summaries, figures, and per-run JSONs that the report can cite.

Protocol per seed s in SEEDS:
  1.  set_seed(s); construct the model ONCE to produce a base state_dict that
      represents the (seed-controlled) initial weights for that seed.
  2.  For every configuration (baseline + each DP target epsilon):
        - set_seed(s) again so data shuffling and (for DP) Poisson sampling
          and Gaussian noise draws are reproducible across configs.
        - Build a fresh model and load the base state_dict. Every config
          under a given seed therefore starts from exactly the same weights;
          observed accuracy differences reflect the privacy mechanism and
          training dynamics, not different random initializations.
        - Train and record per-epoch metrics + wall-clock duration.

Outputs under `results/`:
    runs/seed_<s>/<config>.json    raw per-run payload
    metrics.csv                    one row per (run, seed, epoch)
    per_seed_summary.csv           one row per (run, seed) at final epoch
    summary.csv                    aggregated across seeds: mean/std of
                                   final accuracy and final epsilon
    runtime_meta.json              device, torch/opacus versions, platform
    figures/acc_vs_epoch.png       mean test acc ± std per epoch
    figures/acc_vs_epsilon.png     final accuracy vs. epsilon (error bars)
"""
from __future__ import annotations

import copy
import json
import platform
import socket
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import opacus
import pandas as pd
import torch

from dp_mnist.data import get_loaders
from dp_mnist.dp_train import DPConfig, train_dp
from dp_mnist.model import build_model
from dp_mnist.privacy import find_noise_multiplier_for_epsilon
from dp_mnist.seeding import set_seed
from dp_mnist.train import TrainConfig, pick_device, train_baseline

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
RUN_DIR = RESULTS / "runs"

EPOCHS = 15
BATCH_SIZE = 256
DELTA = 1e-5
TARGET_EPSILONS = [0.5, 2.0, 8.0]
SEEDS = [0, 1, 2]


def _common_hyperparams() -> dict:
    """Hyperparameters shared across all DP runs (sigma varies per target ε)."""
    return dict(
        epochs=EPOCHS,
        lr=0.5,
        momentum=0.0,
        batch_size=BATCH_SIZE,
        max_grad_norm=1.0,
        target_delta=DELTA,
    )


def _run_config(
    name: str,
    mode: str,
    seed: int,
    base_state_dict,
    train_loader,
    test_loader,
    device,
    target_epsilon: float | None,
) -> dict:
    """Instantiate a fresh model from `base_state_dict` and train one config."""
    # Re-seed for training-time randomness (data shuffle, Poisson, noise).
    set_seed(seed)
    model = build_model()
    model.load_state_dict(copy.deepcopy(base_state_dict))

    if mode == "baseline":
        cfg = TrainConfig(epochs=EPOCHS, lr=0.1, momentum=0.9, batch_size=BATCH_SIZE, seed=seed)
        result = train_baseline(model, train_loader, test_loader, cfg, device)
        return {
            "name": name,
            "mode": "baseline",
            "seed": seed,
            "sigma": None,
            "target_epsilon": None,
            "final_epsilon": None,
            "config": {k: v for k, v in vars(cfg).items() if k != "log_fn"},
            "history": [asdict(h) for h in result.history],
            "final_accuracy": result.history[-1].test_acc,
            "duration_sec": result.duration_sec,
            "device": result.device,
        }

    # DP run
    sigma = find_noise_multiplier_for_epsilon(
        target_epsilon=target_epsilon,
        lot_size=BATCH_SIZE,
        dataset_size=len(train_loader.dataset),
        epochs=EPOCHS,
        delta=DELTA,
    )
    print(f"\n=== DP run [{name}, seed={seed}]: target_eps={target_epsilon} -> sigma={sigma:.4f} ===")
    cfg = DPConfig(**_common_hyperparams(), noise_multiplier=sigma, seed=seed)
    result, epsilon = train_dp(model, train_loader, test_loader, cfg, device)
    return {
        "name": name,
        "mode": "dp",
        "seed": seed,
        "sigma": sigma,
        "target_epsilon": target_epsilon,
        "final_epsilon": epsilon,
        "config": {k: v for k, v in vars(cfg).items() if k != "log_fn"},
        "history": [asdict(h) for h in result.history],
        "final_accuracy": result.history[-1].test_acc,
        "duration_sec": result.duration_sec,
        "device": result.device,
    }


def save_run(payload: dict) -> None:
    out_dir = RUN_DIR / f"seed_{payload['seed']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{payload['name']}.json").write_text(json.dumps(payload, indent=2, default=str))


def metrics_dataframe(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        for h in run["history"]:
            rows.append(
                {
                    "run": run["name"],
                    "mode": run["mode"],
                    "seed": run["seed"],
                    "target_epsilon": run["target_epsilon"],
                    "sigma": run["sigma"],
                    **h,
                }
            )
    return pd.DataFrame(rows)


def per_seed_summary(runs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "run": r["name"],
                "mode": r["mode"],
                "seed": r["seed"],
                "target_epsilon": r["target_epsilon"],
                "sigma": r["sigma"],
                "final_epsilon": r["final_epsilon"],
                "final_accuracy": r["final_accuracy"],
                "duration_sec": r["duration_sec"],
            }
            for r in runs
        ]
    )


def aggregate(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Aggregate across seeds: mean/std of final accuracy (and eps for DP)."""
    agg = (
        per_seed.groupby(["run", "mode"], sort=False)
        .agg(
            target_epsilon=("target_epsilon", "first"),
            sigma=("sigma", "first"),
            n_seeds=("seed", "count"),
            final_acc_mean=("final_accuracy", "mean"),
            final_acc_std=("final_accuracy", "std"),
            final_eps_mean=("final_epsilon", "mean"),
            final_eps_std=("final_epsilon", "std"),
        )
        .reset_index()
    )
    return agg


def plot_acc_vs_epoch(df: pd.DataFrame, path: Path) -> None:
    """Mean accuracy per epoch with ± 1 std band across seeds."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for run, g in df.groupby("run", sort=False):
        per_epoch = g.groupby("epoch")["test_acc"].agg(["mean", "std"]).reset_index()
        label = run
        mode = g["mode"].iloc[0]
        if mode == "dp":
            label = f"DP (target ε={g['target_epsilon'].iloc[0]})"
        else:
            label = "baseline (no DP)"
        (line,) = ax.plot(per_epoch["epoch"], per_epoch["mean"], marker="o", label=label)
        std = per_epoch["std"].fillna(0.0)
        ax.fill_between(
            per_epoch["epoch"],
            per_epoch["mean"] - std,
            per_epoch["mean"] + std,
            alpha=0.15,
            color=line.get_color(),
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"MNIST test accuracy vs. epoch (mean ± 1σ over {len(SEEDS)} seeds)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_acc_vs_epsilon(agg: pd.DataFrame, path: Path) -> None:
    dp = agg[agg["mode"] == "dp"].sort_values("final_eps_mean")
    if dp.empty:
        return
    baseline = agg[agg["mode"] == "baseline"].iloc[0] if not agg[agg["mode"] == "baseline"].empty else None

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(
        dp["final_eps_mean"],
        dp["final_acc_mean"],
        yerr=dp["final_acc_std"].fillna(0.0),
        xerr=dp["final_eps_std"].fillna(0.0),
        fmt="o-",
        capsize=4,
        label=f"DP-SGD (n={int(dp['n_seeds'].iloc[0])} seeds)",
    )
    if baseline is not None:
        ax.axhline(
            baseline["final_acc_mean"],
            linestyle="--",
            color="gray",
            label=(
                f"baseline (no DP) = {baseline['final_acc_mean']:.3f} "
                f"± {baseline['final_acc_std']:.3f}"
            ),
        )
    ax.set_xscale("log")
    ax.set_xlabel("final ε (δ = 1e-5, log scale)")
    ax.set_ylabel("final test accuracy")
    ax.set_title("Privacy / utility trade-off on MNIST")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def runtime_metadata(device: torch.device) -> dict:
    return {
        "device": str(device),
        "torch_version": torch.__version__,
        "opacus_version": opacus.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "hostname": socket.gethostname(),
        "python_version": platform.python_version(),
        "seeds": SEEDS,
        "target_epsilons": TARGET_EPSILONS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "delta": DELTA,
        "dp_secure_mode": False,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    device = pick_device()
    meta = runtime_metadata(device)
    meta["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"device: {device}  torch={torch.__version__}  opacus={opacus.__version__}")
    print(f"seeds: {SEEDS}   target ε: {TARGET_EPSILONS}   epochs: {EPOCHS}")

    train_loader, test_loader = get_loaders(batch_size=BATCH_SIZE, seed=SEEDS[0])

    runs: list[dict] = []
    overall_start = time.perf_counter()
    for seed in SEEDS:
        print(f"\n##### SEED {seed} #####")
        # Establish the shared initial weights for this seed.
        set_seed(seed)
        init_model = build_model()
        base_state = copy.deepcopy(init_model.state_dict())

        # Baseline.
        print("\n--- baseline ---")
        run = _run_config(
            name="baseline",
            mode="baseline",
            seed=seed,
            base_state_dict=base_state,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            target_epsilon=None,
        )
        save_run(run)
        runs.append(run)

        # DP configurations.
        for target_eps in TARGET_EPSILONS:
            run = _run_config(
                name=f"dp_eps_{target_eps}",
                mode="dp",
                seed=seed,
                base_state_dict=base_state,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                target_epsilon=target_eps,
            )
            save_run(run)
            runs.append(run)

    meta["total_duration_sec"] = time.perf_counter() - overall_start
    meta["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (RESULTS / "runtime_meta.json").write_text(json.dumps(meta, indent=2))

    # Per-epoch long-form metrics.
    df = metrics_dataframe(runs)
    df.to_csv(RESULTS / "metrics.csv", index=False)

    # Per-seed final-epoch snapshot.
    per_seed = per_seed_summary(runs)
    per_seed.to_csv(RESULTS / "per_seed_summary.csv", index=False)

    # Aggregated across seeds.
    agg = aggregate(per_seed)
    agg.to_csv(RESULTS / "summary.csv", index=False)

    print("\n=== Per-seed summary ===")
    print(per_seed.to_string(index=False))
    print("\n=== Aggregated summary (mean ± std across seeds) ===")
    print(agg.to_string(index=False))

    plot_acc_vs_epoch(df, FIG_DIR / "acc_vs_epoch.png")
    plot_acc_vs_epsilon(agg, FIG_DIR / "acc_vs_epsilon.png")
    print(
        f"\nFinished in {meta['total_duration_sec'] / 60:.1f} min. "
        f"Outputs under {RESULTS}"
    )


if __name__ == "__main__":
    main()
