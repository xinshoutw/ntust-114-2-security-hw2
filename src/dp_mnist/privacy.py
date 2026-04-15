"""Privacy accounting helpers.

Opacus ships an RDP accountant that follows the moments accountant introduced
by Abadi et al. 2016 (§3.2). This module wraps the two queries we need:

- `predict_epsilon`: given (sigma, lot_size, dataset_size, epochs, delta),
  return the DP-SGD epsilon that would be spent.
- `find_noise_multiplier_for_epsilon`: inverse — search for the smallest
  sigma such that the final epsilon does not exceed a target value. This is
  what the experiment runner uses to turn target epsilons {0.5, 2, 8} into
  concrete sigmas before training.
"""
from __future__ import annotations

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


def predict_epsilon(
    noise_multiplier: float,
    lot_size: int,
    dataset_size: int,
    epochs: int,
    delta: float = 1e-5,
) -> float:
    """Forward query of the RDP accountant.

    Simulates the sequence of Poisson-sampled gradient steps that DP-SGD
    would perform, stepping the accountant once per batch.
    """
    sample_rate = lot_size / dataset_size
    steps = int(epochs * (dataset_size / lot_size))
    accountant = RDPAccountant()
    for _ in range(steps):
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
    return accountant.get_epsilon(delta=delta)


def find_noise_multiplier_for_epsilon(
    target_epsilon: float,
    lot_size: int,
    dataset_size: int,
    epochs: int,
    delta: float = 1e-5,
) -> float:
    """Binary-search the smallest sigma that keeps epsilon <= target.

    Delegates to Opacus' shipped solver which uses the RDP accountant.
    """
    sample_rate = lot_size / dataset_size
    return get_noise_multiplier(
        target_epsilon=target_epsilon,
        target_delta=delta,
        sample_rate=sample_rate,
        epochs=epochs,
        accountant="rdp",
    )
