"""Tests for Phase 3 quality scorers: fidelity, privacy risk, and utility."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from synthforge.quality.fidelity import FidelityScorer, _jsd, _ks, _wasserstein_normalized
from synthforge.quality.privacy_risk import PrivacyRiskScorer, compute_dcr, compute_detection_auc
from synthforge.quality.report import (
    FidelityMetrics,
    PrivacyMetrics,
    QualityReport,
    QualityScorer,
    SemanticMetrics,
    UtilityMetrics,
)
from synthforge.quality.utility import UtilityScorer

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


def _real_df(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "age": rng.integers(18, 70, n).astype(float),
        "income": rng.lognormal(10, 1, n),
        "region": rng.choice(["north", "south", "east", "west"], n),
        "label": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
    })


def _synth_random(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    return pd.DataFrame({
        "age": rng.integers(18, 70, n).astype(float),
        "income": rng.lognormal(10, 1, n),
        "region": rng.choice(["north", "south", "east", "west"], n),
        "label": rng.choice(["yes", "no"], n, p=[0.5, 0.5]),
    })


# ---------------------------------------------------------------------------
# Raw metric helpers
# ---------------------------------------------------------------------------


def test_jsd_identical_distributions() -> None:
    s = pd.Series(["a", "b", "a", "b", "c"] * 20)
    assert _jsd(s, s) == pytest.approx(0.0, abs=1e-6)


def test_jsd_completely_different() -> None:
    p = pd.Series(["a"] * 50)
    q = pd.Series(["b"] * 50)
    assert _jsd(p, q) > 0.5


def test_jsd_bounded_zero_one() -> None:
    p = pd.Series(["a", "b", "c"] * 20)
    q = pd.Series(["a", "d", "e"] * 20)
    assert 0.0 <= _jsd(p, q) <= 1.0


def test_ks_identical() -> None:
    s = pd.Series(RNG.normal(0, 1, 200))
    assert _ks(s, s) == pytest.approx(0.0, abs=1e-6)


def test_ks_different_distributions() -> None:
    p = pd.Series(RNG.normal(0, 1, 300))
    q = pd.Series(RNG.normal(10, 1, 300))
    assert _ks(p, q) > 0.5


def test_ks_bounded_zero_one() -> None:
    p = pd.Series(RNG.normal(0, 1, 200))
    q = pd.Series(RNG.normal(5, 2, 200))
    assert 0.0 <= _ks(p, q) <= 1.0


def test_wasserstein_identical() -> None:
    s = pd.Series(RNG.normal(0, 1, 200))
    assert _wasserstein_normalized(s, s) == pytest.approx(0.0, abs=1e-6)


def test_wasserstein_bounded_zero_one() -> None:
    p = pd.Series(RNG.uniform(0, 10, 200))
    q = pd.Series(RNG.uniform(0, 10, 200))
    assert 0.0 <= _wasserstein_normalized(p, q) <= 1.0


# ---------------------------------------------------------------------------
# FidelityScorer
# ---------------------------------------------------------------------------


def test_fidelity_identical_data_scores_near_one() -> None:
    real = _real_df()
    metrics = FidelityScorer().score(real, real.copy())
    assert metrics.overall_score >= 0.95
    assert metrics.passed


def test_fidelity_random_data_scores_lower_than_identical() -> None:
    real = _real_df()
    m_id = FidelityScorer().score(real, real.copy())
    m_rnd = FidelityScorer().score(real, _synth_random())
    assert m_id.overall_score > m_rnd.overall_score


def test_fidelity_per_column_count(mixed_type_df: pd.DataFrame) -> None:
    metrics = FidelityScorer().score(mixed_type_df, mixed_type_df.copy())
    assert len(metrics.per_column) == len(mixed_type_df.columns)


def test_fidelity_categorical_has_jsd() -> None:
    real = _real_df()
    metrics = FidelityScorer().score(real, real.copy())
    region_col = next(c for c in metrics.per_column if c.column == "region")
    assert region_col.jsd is not None
    assert region_col.ks_statistic is None


def test_fidelity_continuous_has_ks_and_wasserstein() -> None:
    real = _real_df()
    metrics = FidelityScorer().score(real, real.copy())
    age_col = next(c for c in metrics.per_column if c.column == "age")
    assert age_col.ks_statistic is not None
    assert age_col.wasserstein is not None
    assert age_col.jsd is None


def test_fidelity_correlation_delta_zero_for_identical() -> None:
    real = _real_df()
    metrics = FidelityScorer().score(real, real.copy())
    assert metrics.correlation_delta_mean == pytest.approx(0.0, abs=1e-6)


def test_fidelity_score_in_range() -> None:
    real = _real_df()
    metrics = FidelityScorer().score(real, _synth_random())
    assert 0.0 <= metrics.overall_score <= 1.0


def test_fidelity_returns_fidelity_metrics_type() -> None:
    real = _real_df()
    assert isinstance(FidelityScorer().score(real, real.copy()), FidelityMetrics)


# ---------------------------------------------------------------------------
# DCR / detection helpers
# ---------------------------------------------------------------------------


def test_dcr_zero_for_identical_data() -> None:
    arr = RNG.random((100, 5)).astype(float)
    assert compute_dcr(arr, arr).mean() == pytest.approx(0.0, abs=1e-6)


def test_dcr_positive_for_far_data() -> None:
    real = RNG.random((200, 5)).astype(float)
    synth = RNG.random((200, 5)).astype(float) + 10.0
    assert compute_dcr(real, synth).mean() > 1.0


def test_detection_auc_near_half_for_same_distribution() -> None:
    # Different samples from the same distribution → classifier can't distinguish → AUC ≈ 0.5
    real = np.random.default_rng(1).random((300, 5)).astype(float)
    synth = np.random.default_rng(2).random((300, 5)).astype(float)
    auc = compute_detection_auc(real, synth)
    assert 0.3 <= auc <= 0.75


def test_detection_auc_high_for_clearly_separable() -> None:
    real = RNG.random((200, 5)).astype(float)
    synth = RNG.random((200, 5)).astype(float) + 5.0
    assert compute_detection_auc(real, synth) > 0.80


# ---------------------------------------------------------------------------
# PrivacyRiskScorer
# ---------------------------------------------------------------------------


def test_privacy_returns_privacy_metrics_type() -> None:
    result = PrivacyRiskScorer(sample_size=100).score(_real_df(), _synth_random())
    assert isinstance(result, PrivacyMetrics)


def test_privacy_score_in_range() -> None:
    result = PrivacyRiskScorer(sample_size=100).score(_real_df(), _synth_random())
    assert 0.0 <= result.overall_score <= 1.0


def test_privacy_dcr_non_negative() -> None:
    result = PrivacyRiskScorer(sample_size=100).score(_real_df(), _synth_random())
    assert result.dcr_mean >= 0.0
    assert result.dcr_p5 >= 0.0


def test_privacy_detection_bounded() -> None:
    result = PrivacyRiskScorer(sample_size=100).score(_real_df(), _synth_random())
    assert 0.0 <= result.detection_auc <= 1.0


def test_privacy_sample_size_capped() -> None:
    result = PrivacyRiskScorer(sample_size=50).score(_real_df(500), _synth_random(500))
    assert result.sample_size_used == 50


# ---------------------------------------------------------------------------
# UtilityScorer
# ---------------------------------------------------------------------------


def test_utility_returns_utility_metrics_type() -> None:
    real = _real_df(200)
    train, test = real.iloc[:150], real.iloc[150:]
    result = UtilityScorer().score(_synth_random(150), train, test, "label")
    assert isinstance(result, UtilityMetrics)


def test_utility_aucs_in_range() -> None:
    real = _real_df(200)
    train, test = real.iloc[:150], real.iloc[150:]
    result = UtilityScorer().score(_synth_random(150), train, test, "label")
    assert 0.0 <= result.tstr_auc <= 1.0
    assert 0.0 <= result.trtr_auc <= 1.0


def test_utility_ratio_near_one_for_identical_synthetic() -> None:
    real = _real_df(300)
    train, test = real.iloc[:200], real.iloc[200:]
    result = UtilityScorer().score(train.copy(), train, test, "label")
    assert result.ratio == pytest.approx(1.0, abs=0.15)


def test_utility_overall_score_capped_at_one() -> None:
    real = _real_df(200)
    train, test = real.iloc[:150], real.iloc[150:]
    result = UtilityScorer().score(train.copy(), train, test, "label")
    assert result.overall_score <= 1.0


# ---------------------------------------------------------------------------
# QualityScorer orchestration
# ---------------------------------------------------------------------------


def test_quality_scorer_returns_report() -> None:
    real = _real_df(200)
    report = QualityScorer().score(real, _synth_random(200))
    assert isinstance(report, QualityReport)


def test_quality_scorer_overall_in_range() -> None:
    real = _real_df(200)
    report = QualityScorer().score(real, _synth_random(200))
    assert 0.0 <= report.overall_score <= 1.0


def test_quality_scorer_no_utility_without_test_set() -> None:
    real = _real_df(200)
    report = QualityScorer().score(real, _synth_random(200))
    assert report.utility is None


def test_quality_scorer_with_utility() -> None:
    real = _real_df(300)
    train, test = real.iloc[:200], real.iloc[200:]
    report = QualityScorer().score(train, _synth_random(200), real_test=test, target_column="label")
    assert report.utility is not None


def test_quality_report_invalid_score_raises() -> None:
    with pytest.raises(ValidationError):
        QualityReport(
            run_id="x",
            timestamp=datetime.now(UTC),
            fidelity=FidelityScorer().score(_real_df(50), _synth_random(50)),
            privacy_risk=PrivacyRiskScorer(sample_size=30).score(_real_df(50), _synth_random(50)),
            semantic=SemanticMetrics(passed=True, sample_size=0),
            overall_score=1.5,
            pass_fail=True,
        )


def test_privacy_metrics_accepts_and_exposes_old_mia_names() -> None:
    """Old field names still work for callers written before the rename."""
    m = PrivacyMetrics(
        dcr_p5=0.2, dcr_mean=0.5, dcr_passed=True,
        mia_auc=0.52, mia_passed=True,
        sample_size_used=50, overall_score=0.8, passed=True,
    )
    assert m.detection_auc == 0.52 and m.detection_passed is True
    assert m.mia_auc == 0.52 and m.mia_passed is True
    assert "detection_auc" in m.model_dump() and "mia_auc" not in m.model_dump()


# ---------------------------------------------------------------------------
# Utility label encoding (review item 8)
# ---------------------------------------------------------------------------


def _labelled(n: int, classes: list[str], seed: int) -> pd.DataFrame:
    """Feature x identifies the class exactly, so a good model scores AUC ≈ 1."""
    rng = np.random.default_rng(seed)
    label = rng.choice(classes, n)
    x = np.array([classes.index(v) for v in label], dtype=float) + rng.normal(0, 0.05, n)
    return pd.DataFrame({"x": x, "noise": rng.random(n), "label": label})


def test_utility_unaffected_by_class_missing_from_synthetic() -> None:
    """A class absent from synthetic data must not shift the other labels."""
    from synthforge.quality.utility import UtilityScorer

    classes = ["a", "b", "c"]
    real_train = _labelled(600, classes, 1)
    real_test = _labelled(300, classes, 2)
    synthetic = real_train[real_train["label"] != "a"].reset_index(drop=True)

    m = UtilityScorer().score(synthetic, real_train, real_test, target_column="label")

    assert m.trtr_auc > 0.95
    # b and c are still separated perfectly; only class a is never predicted
    assert m.tstr_auc > 0.70


def test_utility_identical_data_gives_ratio_near_one() -> None:
    from synthforge.quality.utility import UtilityScorer

    real_train = _labelled(600, ["no", "yes"], 3)
    real_test = _labelled(300, ["no", "yes"], 4)
    m = UtilityScorer().score(real_train.copy(), real_train, real_test, target_column="label")
    assert m.ratio == pytest.approx(1.0, abs=0.02)


def test_utility_unknown_synthetic_label_is_ignored() -> None:
    from synthforge.quality.utility import UtilityScorer

    real_train = _labelled(600, ["no", "yes"], 5)
    real_test = _labelled(300, ["no", "yes"], 6)
    synthetic = real_train.copy()
    synthetic.loc[:9, "label"] = "other"  # not a real class
    m = UtilityScorer().score(synthetic, real_train, real_test, target_column="label")
    assert m.tstr_auc > 0.95
