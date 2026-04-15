"""Batch-run all four experiments (baseline + 3 DP privacy levels) and emit
figures + a summary CSV that the report can cite.

Outputs:
    results/metrics.csv       per-epoch metrics across all runs
    results/summary.csv       one row per run: final acc and final epsilon
    results/runs/<name>.json  raw per-run payload
    results/figures/acc_vs_epoch.png
    results/figures/acc_vs_epsilon.png
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dp_mnist.data import get_loaders
from dp_mnist.dp_train import DPConfig, train_dp
from dp_mnist.model import build_model
from dp_mnist.privacy import find_noise_multiplier_for_epsilon
from dp_mnist.train import TrainConfig, pick_device, train_baseline

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
RUN_DIR = RESULTS / "runs"

EPOCHS = 15
BATCH_SIZE = 256
DELTA = 1e-5
TARGET_EPSILONS = [0.5, 2.0, 8.0]


def run_baseline(train_loader, test_loader, device):
    model = build_model()
    cfg = TrainConfig(epochs=EPOCHS, lr=0.1, momentum=0.9, batch_size=BATCH_SIZE)
    history = train_baseline(model, train_loader, test_loader, cfg, device)
    return {
        "name": "baseline",
        "mode": "baseline",
        "sigma": None,
        "target_epsilon": None,
        "final_epsilon": None,
        "history": [asdict(h) for h in history],
        "final_accuracy": history[-1].test_acc,
    }


def run_dp(target_epsilon, train_loader, test_loader, device):
    sigma = find_noise_multiplier_for_epsilon(
        target_epsilon=target_epsilon,
        lot_size=BATCH_SIZE,
        dataset_size=len(train_loader.dataset),
        epochs=EPOCHS,
        delta=DELTA,
    )
    print(f"\n=== DP run: target_eps={target_epsilon} -> sigma={sigma:.4f} ===")
    model = build_model()
    cfg = DPConfig(
        epochs=EPOCHS,
        lr=0.5,
        momentum=0.0,
        batch_size=BATCH_SIZE,
        max_grad_norm=1.0,
        noise_multiplier=sigma,
        target_delta=DELTA,
    )
    history, epsilon = train_dp(model, train_loader, test_loader, cfg, device)
    return {
        "name": f"dp_eps_{target_epsilon}",
        "mode": "dp",
        "sigma": sigma,
        "target_epsilon": target_epsilon,
        "final_epsilon": epsilon,
        "history": [asdict(h) for h in history],
        "final_accuracy": history[-1].test_acc,
    }


def save_run(payload: dict) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / f"{payload['name']}.json").write_text(json.dumps(payload, indent=2, default=str))


def collect_metrics(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for run in runs:
        for h in run["history"]:
            rows.append(
                {
                    "run": run["name"],
                    "mode": run["mode"],
                    "target_epsilon": run["target_epsilon"],
                    "sigma": run["sigma"],
                    **h,
                }
            )
    return pd.DataFrame(rows)


def plot_acc_vs_epoch(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for run, g in df.groupby("run", sort=False):
        label = run
        if g["mode"].iloc[0] == "dp":
            label = f"DP (target ε={g['target_epsilon'].iloc[0]})"
        ax.plot(g["epoch"], g["test_acc"], marker="o", label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy")
    ax.set_title("MNIST test accuracy vs. epoch (baseline vs. DP-SGD)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_acc_vs_epsilon(runs: list[dict], path: Path) -> None:
    dp_runs = [r for r in runs if r["mode"] == "dp"]
    if not dp_runs:
        return
    eps = [r["final_epsilon"] for r in dp_runs]
    acc = [r["final_accuracy"] for r in dp_runs]
    baseline_acc = next((r["final_accuracy"] for r in runs if r["mode"] == "baseline"), None)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(eps, acc, marker="o", label="DP-SGD")
    if baseline_acc is not None:
        ax.axhline(baseline_acc, linestyle="--", color="gray",
                   label=f"baseline (no DP) = {baseline_acc:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("final ε (δ = 1e-5, log scale)")
    ax.set_ylabel("final test accuracy")
    ax.set_title("Privacy / utility trade-off on MNIST")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"device: {device}")
    train_loader, test_loader = get_loaders(batch_size=BATCH_SIZE)

    runs: list[dict] = []
    print("\n=== Baseline (no DP) ===")
    runs.append(run_baseline(train_loader, test_loader, device))
    save_run(runs[-1])
    for target_eps in TARGET_EPSILONS:
        runs.append(run_dp(target_eps, train_loader, test_loader, device))
        save_run(runs[-1])

    df = collect_metrics(runs)
    df.to_csv(RESULTS / "metrics.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "run": r["name"],
                "mode": r["mode"],
                "target_epsilon": r["target_epsilon"],
                "sigma": r["sigma"],
                "final_epsilon": r["final_epsilon"],
                "final_accuracy": r["final_accuracy"],
            }
            for r in runs
        ]
    )
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    plot_acc_vs_epoch(df, FIG_DIR / "acc_vs_epoch.png")
    plot_acc_vs_epsilon(runs, FIG_DIR / "acc_vs_epsilon.png")
    print(f"\nSaved metrics + figures under {RESULTS}")


if __name__ == "__main__":
    main()
