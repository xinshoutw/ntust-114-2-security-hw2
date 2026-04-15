"""DP-SGD training loop using Opacus' PrivacyEngine.

Implements Algorithm 1 of Abadi et al. 2016 via Opacus:

1.  Poisson sampling of a lot at rate L/N (Opacus installs a
    UniformWithReplacementSampler on the train loader).
2.  Per-sample gradient computation via GradSampleModule hooks.
3.  Per-sample L2 gradient clipping at norm C (`max_grad_norm`).
4.  Addition of Gaussian noise N(0, sigma^2 * C^2 * I) to the summed clipped
    gradients, then averaging by L (`noise_multiplier` = sigma).
5.  Privacy accounting via the RDP accountant; epsilon is queried at
    `target_delta` (we use 1e-5 for MNIST, which is below 1/N ≈ 1.67e-5
    and the standard choice in the literature).

The PrivacyEngine is constructed with default `secure_mode=False`. This is
appropriate for experiments but the final (ε, δ) claim is not cryptographically
formal — it would require `torchcsprng` + `secure_mode=True`. This caveat is
echoed in the report.

Seeding is the caller's responsibility: set RNGs before constructing the
model and again before calling `train_dp` to keep initial weights, data
shuffling and Gaussian noise draws reproducible across runs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .train import EpochMetric, RunResult, evaluate, pick_device


@dataclass
class DPConfig:
    epochs: int = 15
    lr: float = 0.5  # DP-SGD often tolerates higher LR than non-private SGD
    momentum: float = 0.0  # momentum complicates noise accounting; default off
    batch_size: int = 256  # nominal lot size (expected under Poisson sampling)
    max_physical_batch_size: int = 256  # caps per-step memory via microbatching
    max_grad_norm: float = 1.0  # clipping norm C (per-sample L2)
    noise_multiplier: float = 1.0  # sigma — higher = stronger privacy, lower acc
    target_delta: float = 1e-5  # standard delta for MNIST (< 1/N ≈ 1.67e-5)
    seed: int = 42
    log_fn: Callable[[str], None] = print


def train_dp(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: DPConfig,
    device: torch.device | None = None,
) -> tuple[RunResult, float]:
    """Run DP-SGD training. Caller must seed RNGs beforehand.

    Returns (RunResult with per-epoch metrics including running epsilon,
    final epsilon at `target_delta`).
    """
    device = device or pick_device()
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)

    privacy_engine = PrivacyEngine(accountant="rdp")
    model, optimizer, dp_train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=cfg.noise_multiplier,
        max_grad_norm=cfg.max_grad_norm,
        poisson_sampling=True,
    )

    history: list[EpochMetric] = []
    start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        # BatchMemoryManager lets us report the lot size as `batch_size`
        # while processing it in smaller physical chunks — important when
        # Poisson sampling occasionally yields oversized lots.
        with BatchMemoryManager(
            data_loader=dp_train_loader,
            max_physical_batch_size=cfg.max_physical_batch_size,
            optimizer=optimizer,
        ) as memory_safe_loader:
            pbar = tqdm(memory_safe_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
            for xb, yb in pbar:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * yb.size(0)
                seen += yb.size(0)

        epsilon = privacy_engine.get_epsilon(cfg.target_delta)
        train_loss = loss_sum / max(seen, 1)
        test_loss, test_acc = evaluate(model, test_loader, device)
        history.append(
            EpochMetric(
                epoch=epoch,
                train_loss=train_loss,
                test_loss=test_loss,
                test_acc=test_acc,
                epsilon=epsilon,
            )
        )
        cfg.log_fn(
            f"[dp seed={cfg.seed} sigma={cfg.noise_multiplier:.3f} C={cfg.max_grad_norm}] "
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  "
            f"test_loss={test_loss:.4f}  test_acc={test_acc:.4f}  "
            f"eps={epsilon:.3f} (delta={cfg.target_delta})"
        )

    duration = time.perf_counter() - start
    final_epsilon = privacy_engine.get_epsilon(cfg.target_delta)
    return RunResult(history=history, duration_sec=duration, device=str(device)), final_epsilon
