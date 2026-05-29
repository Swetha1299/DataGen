"""Differential privacy budget tracking — implemented in Phase 1, Week 4.

Contract:
  - validate_budget() raises PrivacyBudgetExceeded BEFORE training starts
  - compute_epsilon() returns actual ε spent using Opacus RDPAccountant
  - All reporting exposes (ε, δ) pairs only — never raw RDP values
"""

from synthforge.core.config import PrivacyConfig


def compute_delta(dataset_size: int) -> float:
    """Standard δ = 1/n² choice; negligible relative to dataset size."""
    return 1.0 / (dataset_size**2)


class DPAccountant:
    """Wraps Opacus RDPAccountant with a clean (ε, δ) interface.

    Implemented in Phase 1, Week 4. See plan.md for the full interface spec.
    """

    def validate_budget(
        self,
        config: PrivacyConfig,
        dataset_size: int,
        batch_size: int,
        epochs: int,
    ) -> None:
        """Raise PrivacyBudgetExceeded if the requested ε cannot be met."""
        raise NotImplementedError("DPAccountant.validate_budget() — Phase 1")

    def compute_epsilon(
        self,
        delta: float,
        dataset_size: int,
        batch_size: int,
        steps: int,
        noise_multiplier: float,
        max_grad_norm: float,
    ) -> float:
        """Return actual ε spent. Uses Opacus RDPAccountant internally."""
        raise NotImplementedError("DPAccountant.compute_epsilon() — Phase 1")

    def to_report(self) -> dict[str, float | str]:
        """Serialise accounting results to privacy_report.json format."""
        raise NotImplementedError("DPAccountant.to_report() — Phase 1")
