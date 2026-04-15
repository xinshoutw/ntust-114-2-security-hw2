"""MNIST data loading utilities.

MNIST is the primary benchmark used in Abadi et al. 2016 (§4.1). The standard
60k/10k train/test split is used with per-channel normalization (mean 0.1307,
std 0.3081 — the canonical MNIST statistics).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def _default_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )


def get_mnist_datasets(data_dir: str | Path = "data"):
    """Return (train_dataset, test_dataset). Downloads to `data_dir` if absent."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    tfm = _default_transform()
    train = datasets.MNIST(str(data_dir), train=True, download=True, transform=tfm)
    test = datasets.MNIST(str(data_dir), train=False, download=True, transform=tfm)
    return train, test


def get_loaders(
    batch_size: int = 256,
    test_batch_size: int = 1024,
    data_dir: str | Path = "data",
    num_workers: int = 0,
    seed: int | None = 42,
) -> tuple[DataLoader, DataLoader]:
    """Build train/test DataLoaders.

    Opacus replaces the train loader sampler at runtime with a
    UniformWithReplacementSampler (Poisson sampling over lots). We therefore
    keep the plain shuffling sampler here; `PrivacyEngine.make_private_with_epsilon`
    rebuilds the loader as needed.
    """
    train_ds, test_ds = get_mnist_datasets(data_dir)

    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, test_loader
