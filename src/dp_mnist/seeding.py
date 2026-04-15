"""Seeding utilities for reproducible runs.

All training sources of non-determinism go through the Python `random`, NumPy
and Torch RNGs (Opacus' Poisson sampler and Gaussian noise both read from the
Torch default generator). Calling `set_seed(s)` once before building a model
fixes the initial weights; calling it again before `train_*` fixes data
shuffling and noise draws for that run. The experiment runner uses this to
start every config (baseline + DP with different ε) from the same initial
parameters, so observed accuracy differences reflect the privacy mechanism
rather than a different random initialization.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # MPS does not expose a seedable generator API yet; torch.manual_seed
    # still covers CPU-side ops and the Python/NumPy RNGs above cover the
    # rest. Deterministic algorithms aren't forced to avoid breaking MPS ops.
