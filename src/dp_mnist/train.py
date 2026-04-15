"""Training loops — non-private baseline and DP-SGD variant.

The baseline (`train_baseline`) uses plain SGD and is used as an upper-bound
reference for accuracy. The DP variant is provided in a sibling function
(`train_dp`) that wraps the model/optimizer/loader with Opacus' PrivacyEngine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class EpochMetric:
    epoch: int
    train_loss: float
    test_loss: float
    test_acc: float
    epsilon: float | None = None  # populated by DP runs


@dataclass
class TrainConfig:
    epochs: int = 15
    lr: float = 0.1
    momentum: float = 0.9
    batch_size: int = 256
    seed: int = 42
    log_fn: Callable[[str], None] = field(default=print)


def pick_device() -> torch.device:
    """Prefer MPS on Apple Silicon, then CUDA, else CPU.

    Opacus' per-sample gradient hooks occasionally miss ops on MPS; callers
    can override this by passing a device explicitly to the train loop.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += yb.size(0)
    return loss_sum / total, correct / total


def train_baseline(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device | None = None,
) -> list[EpochMetric]:
    """Standard non-private SGD training loop used as the accuracy ceiling."""
    device = device or pick_device()
    torch.manual_seed(cfg.seed)
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)

    history: list[EpochMetric] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
        for xb, yb in pbar:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * yb.size(0)
            seen += yb.size(0)
        train_loss = loss_sum / seen
        test_loss, test_acc = evaluate(model, test_loader, device)
        history.append(EpochMetric(epoch, train_loss, test_loss, test_acc))
        cfg.log_fn(
            f"[baseline] epoch {epoch:02d}  train_loss={train_loss:.4f}  "
            f"test_loss={test_loss:.4f}  test_acc={test_acc:.4f}"
        )
    return history
