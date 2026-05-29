"""Tests for the DP accountant and privacy mechanisms — Phase 1, Week 4."""

import pytest

from synthforge.privacy.accountant import compute_delta


def test_compute_delta_formula() -> None:
    """δ = 1/n² per scope doc Section 5.3."""
    assert compute_delta(1000) == pytest.approx(1e-6)
    assert compute_delta(100) == pytest.approx(1e-4)


def test_compute_delta_decreases_with_dataset_size() -> None:
    assert compute_delta(10_000) < compute_delta(1_000)


@pytest.mark.skip(reason="DPAccountant not yet implemented — Phase 1")
def test_validate_budget_raises_on_overrun() -> None:
    pass


@pytest.mark.skip(reason="DPAccountant not yet implemented — Phase 1")
def test_validate_budget_passes_on_valid_config() -> None:
    pass
