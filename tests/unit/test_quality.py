"""Tests for quality report models and scorers — Phase 3."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from synthforge.quality.report import (
    ColumnFidelityScore,
    FidelityMetrics,
    PrivacyMetrics,
    QualityReport,
    SemanticMetrics,
)


def test_quality_report_overall_score_range() -> None:
    fidelity = FidelityMetrics(
        per_column=[],
        correlation_delta_mean=0.05,
        overall_score=0.8,
        passed=True,
    )
    privacy = PrivacyMetrics(
        dcr_p5=0.15,
        dcr_mean=0.30,
        dcr_passed=True,
        mia_auc=0.52,
        mia_passed=True,
        sample_size_used=1000,
        overall_score=0.9,
        passed=True,
    )
    semantic = SemanticMetrics(passed=True)
    report = QualityReport(
        run_id="test-run-001",
        timestamp=datetime(2026, 1, 1),
        fidelity=fidelity,
        privacy_risk=privacy,
        semantic=semantic,
        overall_score=0.85,
        pass_fail=True,
    )
    assert 0.0 <= report.overall_score <= 1.0


def test_quality_report_invalid_score_raises() -> None:
    fidelity = FidelityMetrics(
        per_column=[], correlation_delta_mean=0.0, overall_score=0.8, passed=True
    )
    privacy = PrivacyMetrics(
        dcr_p5=0.1, dcr_mean=0.2, dcr_passed=True,
        mia_auc=0.51, mia_passed=True,
        sample_size_used=100, overall_score=0.9, passed=True,
    )
    with pytest.raises(ValidationError):
        QualityReport(
            run_id="x",
            timestamp=datetime(2026, 1, 1),
            fidelity=fidelity,
            privacy_risk=privacy,
            semantic=SemanticMetrics(),
            overall_score=1.5,   # out of range
            pass_fail=True,
        )


def test_column_fidelity_score_fields() -> None:
    score = ColumnFidelityScore(
        column="amount", dtype="continuous",
        ks_statistic=0.12, wasserstein=0.08,
        missing_rate_delta=0.01, score=0.88,
    )
    assert score.jsd is None
    assert score.ks_statistic == pytest.approx(0.12)


@pytest.mark.skip(reason="FidelityScorer not yet implemented — Phase 3")
def test_fidelity_scorer_end_to_end() -> None:
    pass
