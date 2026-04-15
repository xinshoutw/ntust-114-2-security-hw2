"""CLI entry point — run a single training configuration.

Examples:
    uv run dp-train --mode baseline --epochs 15
    uv run dp-train --mode dp --target-epsilon 2 --epochs 15
    uv run dp-train --mode dp --noise-multiplier 1.0 --epochs 15
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .data import get_loaders
from .dp_train import DPConfig, train_dp
from .model import build_model
from .privacy import find_noise_multiplier_for_epsilon
from .seeding import set_seed
from .train import TrainConfig, pick_device, train_baseline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MNIST with (optionally) DP-SGD.")
    p.add_argument("--mode", choices=["baseline", "dp"], default="dp")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=None,
                   help="Defaults: 0.1 for baseline, 0.5 for DP-SGD.")
    p.add_argument("--momentum", type=float, default=None)
    p.add_argument("--max-grad-norm", type=float, default=1.0,
                   help="Per-sample gradient L2 clipping norm C (DP only).")
    p.add_argument("--noise-multiplier", type=float, default=None,
                   help="Noise multiplier sigma (DP only). Mutually exclusive "
                        "with --target-epsilon.")
    p.add_argument("--target-epsilon", type=float, default=None,
                   help="If set, solve for the smallest sigma that yields this "
                        "final epsilon (DP only).")
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("results/last_run.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = pick_device()
    print(f"device: {device}")

    # Seed before building the model so the initial weights are reproducible.
    set_seed(args.seed)
    model = build_model()

    # Re-seed before building loaders / training so data shuffling and (for DP)
    # Poisson sampling and Gaussian noise draws are reproducible too.
    set_seed(args.seed)
    train_loader, test_loader = get_loaders(batch_size=args.batch_size, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "baseline":
        cfg = TrainConfig(
            epochs=args.epochs,
            lr=args.lr if args.lr is not None else 0.1,
            momentum=args.momentum if args.momentum is not None else 0.9,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        result = train_baseline(model, train_loader, test_loader, cfg, device)
        payload = {
            "mode": "baseline",
            "config": {k: v for k, v in vars(cfg).items() if k != "log_fn"},
            "history": [asdict(h) for h in result.history],
            "final_accuracy": result.history[-1].test_acc,
            "final_epsilon": None,
            "duration_sec": result.duration_sec,
            "device": result.device,
        }
    else:
        if args.target_epsilon is not None and args.noise_multiplier is not None:
            raise SystemExit("--target-epsilon and --noise-multiplier are mutually exclusive")
        if args.target_epsilon is not None:
            sigma = find_noise_multiplier_for_epsilon(
                target_epsilon=args.target_epsilon,
                lot_size=args.batch_size,
                dataset_size=len(train_loader.dataset),
                epochs=args.epochs,
                delta=args.delta,
            )
            print(f"Solved sigma={sigma:.4f} for target epsilon={args.target_epsilon}")
        else:
            sigma = args.noise_multiplier if args.noise_multiplier is not None else 1.0

        cfg = DPConfig(
            epochs=args.epochs,
            lr=args.lr if args.lr is not None else 0.5,
            momentum=args.momentum if args.momentum is not None else 0.0,
            batch_size=args.batch_size,
            max_grad_norm=args.max_grad_norm,
            noise_multiplier=sigma,
            target_delta=args.delta,
            seed=args.seed,
        )
        result, epsilon = train_dp(model, train_loader, test_loader, cfg, device)
        payload = {
            "mode": "dp",
            "config": {k: v for k, v in vars(cfg).items() if k != "log_fn"},
            "history": [asdict(h) for h in result.history],
            "final_accuracy": result.history[-1].test_acc,
            "final_epsilon": epsilon,
            "target_epsilon": args.target_epsilon,
            "duration_sec": result.duration_sec,
            "device": result.device,
        }

    args.output.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Saved run metrics to {args.output}")


if __name__ == "__main__":
    main()
