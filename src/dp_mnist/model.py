"""CNN architecture for MNIST under DP-SGD.

Follows the small convolutional network used by Abadi et al. 2016 (§4.1):

    Conv(16, 8x8, stride 2, padding 3) - ReLU - MaxPool(2, 1)
    Conv(32, 4x4, stride 2, padding 0) - ReLU - MaxPool(2, 1)
    FC(32) - ReLU - FC(10)

No BatchNorm is used: BN mixes statistics across the lot and is therefore
incompatible with per-sample gradient accounting in DP-SGD. Opacus rejects
BN layers in `validate`; GroupNorm or no normalization is preferred.
"""
from __future__ import annotations

import torch
from torch import nn


class MnistCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        # ReLU must be out-of-place: Opacus wraps layers with per-sample
        # gradient hooks and inplace ops on hook-returned views raise
        # "view is being modified inplace" during the backward pass.
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=8, stride=2, padding=3),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=1),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=0),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 32),
            nn.ReLU(inplace=False),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model() -> MnistCNN:
    return MnistCNN()
