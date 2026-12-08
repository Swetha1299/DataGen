"""Differential privacy budget tracking via Opacus RDP accounting.

Contract:
  - validate_budget() raises PrivacyBudgetExceeded BEFORE training.
  - compute_epsilon() returns the actual ε spent using Opacus's RDP accountant.
  - All public reporting exposes (ε, δ) pairs only — never raw RDP orders/values.
  - δ is auto-computed as 1/n² from dataset size when not supplied.
"""

from __future__ import annotations

from dataclasses import dataclass

from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

from synthforge.core.config import PrivacyConfig
from synthforge.core.exceptions import PrivacyBudgetExceeded


def compute_delta(dataset_size: int) -> float:
    """Standard δ = 1/n² choice; negligible relative to dataset size."""
    if dataset_size <= 0:
        raise ValueError(f"dataset_size must be positive, got {dataset_size}")
    return 1.0 / (dataset_size**2)


def compute_noise_multiplier(
    config: PrivacyConfig,
    dataset_size: int,
    batch_size: int,
    epochs: int,
) -> float:
    """Return the noise_multiplier that achieves *config.epsilon* for the given setup.

    Wraps opacus.accountants.utils.get_noise_multiplier so the rest of the
    training code never has to import Opacus directly.
    """
    delta = config.delta if config.delta is not None else compute_delta(dataset_size)
    steps = _compute_steps(dataset_size, batch_size, epochs)
    sample_rate = opacus_sample_rate(dataset_size, batch_size)

    return float(
        get_noise_multiplier(
            target_epsilon=config.epsilon,
            target_delta=delta,
            sample_rate=sample_rate,
            steps=steps,
            accountant="rdp",
        )
    )


@dataclass
class SpentBudget:
    """Snapshot of privacy budget actually consumed during training."""

    epsilon: float
    delta: float
    noise_multiplier: float
    steps: int
    sample_rate: float
    mechanism: str = "dp_sgd"


class DPAccountant:
    """Wraps Opacus RDPAccountant with a clean (ε, δ) interface.

    Usage:
        accountant = DPAccountant()
        accountant.validate_budget(config, dataset_size, batch_size, epochs)
        # ... training loop ...
        accountant.step(noise_multiplier, sample_rate)  # once per optimizer step
        spent = accountant.spent_budget(delta)
        report = accountant.to_report()
    """

    def __init__(self) -> None:
        self._rdp = RDPAccountant()
        self._noise_multiplier: float | None = None
        self._sample_rate: float | None = None
        self._steps: int = 0

    # ------------------------------------------------------------------
    # Pre-training validation
    # ------------------------------------------------------------------

    def validate_budget(
        self,
        config: PrivacyConfig,
        dataset_size: int,
        batch_size: int,
        epochs: int,
    ) -> None:
        """Raise PrivacyBudgetExceeded if the requested ε cannot be met.

        Call this BEFORE training starts. Never touches the actual data.
        """
        if config.mechanism == "none":
            return  # DP disabled; no budget to validate

        delta = config.delta if config.delta is not None else compute_delta(dataset_size)
        steps = _compute_steps(dataset_size, batch_size, epochs)
        sample_rate = opacus_sample_rate(dataset_size, batch_size)

        noise_mult = (
            config.noise_multiplier
            if config.noise_multiplier is not None
            else get_noise_multiplier(
                target_epsilon=config.epsilon,
                target_delta=delta,
                sample_rate=sample_rate,
                steps=steps,
                accountant="rdp",
            )
        )

        # Verify the computed noise_multiplier actually satisfies the budget.
        test_accountant = RDPAccountant()
        test_accountant.history = [(noise_mult, sample_rate, steps)]
        actual_epsilon = test_accountant.get_epsilon(delta=delta)

        if actual_epsilon > config.epsilon:
            raise PrivacyBudgetExceeded(
                f"Cannot satisfy ε={config.epsilon} with the given training config. "
                f"Estimated ε with noise_multiplier={noise_mult:.4f}: {actual_epsilon:.4f}. "
                f"Increase noise_multiplier, reduce epochs, or relax epsilon."
            )

    # ------------------------------------------------------------------
    # Per-step tracking (called during training)
    # ------------------------------------------------------------------

    def step(self, noise_multiplier: float, sample_rate: float) -> None:
        """Record one optimizer step. Call after every gradient update."""
        self._rdp.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
        self._noise_multiplier = noise_multiplier
        self._sample_rate = sample_rate
        self._steps += 1

    # ------------------------------------------------------------------
    # Post-training reporting
    # ------------------------------------------------------------------

    def compute_epsilon(self, delta: float) -> float:
        """Return actual ε spent so far given *delta*."""
        if self._steps == 0:
            return 0.0
        return float(self._rdp.get_epsilon(delta=delta))

    def spent_budget(self, delta: float) -> SpentBudget:
        """Return a full snapshot of the budget consumed."""
        return SpentBudget(
            epsilon=self.compute_epsilon(delta),
            delta=delta,
            noise_multiplier=self._noise_multiplier or 0.0,
            steps=self._steps,
            sample_rate=self._sample_rate or 0.0,
        )

    def to_report(self, delta: float) -> dict[str, float | str | int]:
        """Serialise accounting results to the privacy_report.json format."""
        spent = self.spent_budget(delta)
        return {
            "mechanism": spent.mechanism,
            "epsilon_spent": spent.epsilon,
            "delta": spent.delta,
            "noise_multiplier": spent.noise_multiplier,
            "steps": spent.steps,
            "sample_rate": spent.sample_rate,
        }

    def reset(self) -> None:
        """Reset accounting state (e.g. for a new training run)."""
        self._rdp = RDPAccountant()
        self._noise_multiplier = None
        self._sample_rate = None
        self._steps = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def opacus_sample_rate(dataset_size: int, batch_size: int) -> float:
    """Per-step sampling probability that Opacus actually uses.

    make_private() swaps the DataLoader for a Poisson-sampling DPDataLoader
    with sample_rate = 1 / len(data_loader). With drop_last=True that is
    1 / (dataset_size // batch_size), which is larger than
    batch_size / dataset_size whenever batch_size does not divide the
    dataset. Using the smaller value understated ε.
    """
    return 1.0 / max(dataset_size // batch_size, 1)


def _compute_steps(dataset_size: int, batch_size: int, epochs: int) -> int:
    """Steps per epoch × epochs."""
    steps_per_epoch = max(dataset_size // batch_size, 1)
    return steps_per_epoch * epochs
