"""Full benchmark suite against the UCI Adult Income dataset — Phase 5.

Requires the dataset to be downloaded locally. Excluded from CI.
Run manually with: pytest -m benchmark
"""

import pytest


@pytest.mark.benchmark
def test_tvae_adult_income_utility_ratio() -> None:
    """TSTR/TRTR ratio must be >= 0.85 (Goal G1)."""
    pytest.skip("Full benchmark suite — Phase 5")


@pytest.mark.benchmark
def test_tvae_adult_income_mia_auc() -> None:
    """MIA AUC must be <= 0.55 (Goal G2)."""
    pytest.skip("Full benchmark suite — Phase 5")
