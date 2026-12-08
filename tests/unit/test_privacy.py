"""Tests for the DP accountant and privacy mechanisms."""

import pytest

from synthforge.core.config import PrivacyConfig
from synthforge.core.exceptions import PrivacyBudgetExceeded
from synthforge.privacy.accountant import (
    DPAccountant,
    _compute_steps,
    compute_delta,
    compute_noise_multiplier,
)

# ---------------------------------------------------------------------------
# compute_delta
# ---------------------------------------------------------------------------


def test_compute_delta_formula() -> None:
    """δ = 1/n² per scope doc Section 5.3."""
    assert compute_delta(1000) == pytest.approx(1e-6)
    assert compute_delta(100) == pytest.approx(1e-4)


def test_compute_delta_decreases_with_dataset_size() -> None:
    assert compute_delta(10_000) < compute_delta(1_000)


def test_compute_delta_raises_on_nonpositive() -> None:
    with pytest.raises(ValueError):
        compute_delta(0)
    with pytest.raises(ValueError):
        compute_delta(-1)


# ---------------------------------------------------------------------------
# _compute_steps
# ---------------------------------------------------------------------------


def test_compute_steps_basic() -> None:
    assert _compute_steps(1000, 100, 10) == 100   # 10 steps/epoch × 10 epochs


def test_compute_steps_rounds_down() -> None:
    assert _compute_steps(105, 10, 5) == 50  # 10 steps/epoch × 5 epochs


def test_compute_steps_minimum_one_per_epoch() -> None:
    # batch_size > dataset_size → at least 1 step per epoch
    assert _compute_steps(10, 100, 3) == 3


# ---------------------------------------------------------------------------
# compute_noise_multiplier
# ---------------------------------------------------------------------------


def test_noise_multiplier_positive() -> None:
    cfg = PrivacyConfig(epsilon=10.0)
    nm = compute_noise_multiplier(cfg, dataset_size=10_000, batch_size=256, epochs=10)
    assert nm > 0.0


def test_noise_multiplier_increases_with_stricter_epsilon() -> None:
    """Tighter ε → more noise."""
    cfg_loose = PrivacyConfig(epsilon=10.0)
    cfg_strict = PrivacyConfig(epsilon=1.0)
    nm_loose = compute_noise_multiplier(cfg_loose, 10_000, 256, 10)
    nm_strict = compute_noise_multiplier(cfg_strict, 10_000, 256, 10)
    assert nm_strict > nm_loose


def test_noise_multiplier_increases_with_more_epochs() -> None:
    """More training steps → more noise needed to stay within budget."""
    cfg = PrivacyConfig(epsilon=5.0)
    nm_few = compute_noise_multiplier(cfg, 10_000, 256, 5)
    nm_many = compute_noise_multiplier(cfg, 10_000, 256, 50)
    assert nm_many > nm_few


# ---------------------------------------------------------------------------
# DPAccountant.validate_budget
# ---------------------------------------------------------------------------


def test_validate_budget_passes_for_loose_epsilon() -> None:
    """ε=10 with standard settings should not raise."""
    cfg = PrivacyConfig(epsilon=10.0)
    acc = DPAccountant()
    acc.validate_budget(cfg, dataset_size=10_000, batch_size=256, epochs=10)  # no raise


def test_validate_budget_passes_for_strict_epsilon() -> None:
    """ε=1 with large dataset and small batch should be achievable."""
    cfg = PrivacyConfig(epsilon=1.0)
    acc = DPAccountant()
    acc.validate_budget(cfg, dataset_size=50_000, batch_size=256, epochs=5)


def test_validate_budget_no_op_when_mechanism_is_none() -> None:
    """mechanism='none' skips all budget validation."""
    cfg = PrivacyConfig(mechanism="none", epsilon=0.0001)  # absurdly tight epsilon
    acc = DPAccountant()
    acc.validate_budget(cfg, dataset_size=10, batch_size=5, epochs=1000)  # no raise


def test_validate_budget_raises_with_tiny_noise_multiplier() -> None:
    """Explicitly setting a tiny noise_multiplier that can't satisfy budget should raise."""
    cfg = PrivacyConfig(epsilon=0.01, noise_multiplier=0.001)  # tiny noise → huge ε
    acc = DPAccountant()
    with pytest.raises(PrivacyBudgetExceeded):
        acc.validate_budget(cfg, dataset_size=1000, batch_size=64, epochs=100)


# ---------------------------------------------------------------------------
# DPAccountant step + compute_epsilon
# ---------------------------------------------------------------------------


def test_epsilon_zero_before_any_steps() -> None:
    acc = DPAccountant()
    assert acc.compute_epsilon(delta=1e-5) == 0.0


def test_epsilon_positive_after_steps() -> None:
    cfg = PrivacyConfig(epsilon=10.0)
    nm = compute_noise_multiplier(cfg, 10_000, 256, 10)
    sample_rate = 256 / 10_000

    acc = DPAccountant()
    for _ in range(100):
        acc.step(noise_multiplier=nm, sample_rate=sample_rate)

    delta = compute_delta(10_000)
    eps = acc.compute_epsilon(delta)
    assert eps > 0.0


def test_epsilon_increases_with_more_steps() -> None:
    nm, sr = 1.0, 0.01
    acc = DPAccountant()
    for _ in range(10):
        acc.step(nm, sr)
    eps_10 = acc.compute_epsilon(delta=1e-5)

    for _ in range(90):
        acc.step(nm, sr)
    eps_100 = acc.compute_epsilon(delta=1e-5)

    assert eps_100 > eps_10


def test_reset_clears_steps() -> None:
    acc = DPAccountant()
    acc.step(1.0, 0.01)
    assert acc._steps == 1
    acc.reset()
    assert acc._steps == 0
    assert acc.compute_epsilon(delta=1e-5) == 0.0


# ---------------------------------------------------------------------------
# DPAccountant.to_report
# ---------------------------------------------------------------------------


def test_to_report_contains_required_keys() -> None:
    acc = DPAccountant()
    acc.step(noise_multiplier=1.2, sample_rate=0.02)
    report = acc.to_report(delta=1e-5)

    assert "epsilon_spent" in report
    assert "delta" in report
    assert "noise_multiplier" in report
    assert "steps" in report
    assert "mechanism" in report


def test_to_report_delta_matches_input() -> None:
    acc = DPAccountant()
    delta = 1e-6
    report = acc.to_report(delta=delta)
    assert report["delta"] == delta


# ---------------------------------------------------------------------------
# ε reported must match what Opacus actually did (review item 9)
# ---------------------------------------------------------------------------


def test_opacus_sample_rate_uses_number_of_batches() -> None:
    from synthforge.privacy.accountant import opacus_sample_rate

    # 1,050 rows, batch 100, drop_last → 10 batches → Poisson rate 1/10, not 100/1050
    assert opacus_sample_rate(1050, 100) == pytest.approx(0.1)


def test_tvae_epsilon_matches_independent_rdp_calculation() -> None:
    """Recompute ε from the noise used and Opacus's real sample rate and steps."""
    import numpy as np
    import pandas as pd
    from opacus.accountants import RDPAccountant

    from synthforge.core.config import PrivacyConfig
    from synthforge.generators.tvae import TVAEGenerator
    from synthforge.profiler.statistical import StatisticalProfiler

    n, batch, epochs, eps = 1050, 100, 3, 1.0
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(5, 2, n)})
    schema = StatisticalProfiler().profile(df)
    gen = TVAEGenerator(latent_dim=4, hidden_dims=(8,), batch_size=batch, epochs=epochs)
    gen.fit(df, schema, PrivacyConfig(mechanism="dp_sgd", epsilon=eps))

    delta_train = (1.0 / n**2) / 2.0
    rdp = RDPAccountant()
    rdp.history = [(gen._noise_multiplier, 1.0 / (n // batch), (n // batch) * epochs)]
    true_train_eps = rdp.get_epsilon(delta=delta_train)

    pre_eps = 0.1 * eps
    assert true_train_eps <= (eps - pre_eps) + 1e-6, "noise too small for the target ε"
    assert gen.epsilon_spent == pytest.approx(pre_eps + true_train_eps, rel=1e-6)
    assert gen.epsilon_spent <= eps + 1e-6
