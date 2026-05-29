"""Quality report Pydantic models and report assembly — scorer implemented in Phase 3."""

from datetime import datetime

from pydantic import BaseModel, Field, model_validator

from synthforge.core.types import SeverityLevel

# ---------------------------------------------------------------------------
# Fidelity
# ---------------------------------------------------------------------------


class ColumnFidelityScore(BaseModel):
    """Per-column statistical similarity between real and synthetic data."""

    column: str
    dtype: str
    jsd: float | None = None          # Jensen-Shannon divergence (categorical/boolean)
    ks_statistic: float | None = None  # KS test statistic (continuous)
    wasserstein: float | None = None   # Wasserstein-1 distance (continuous)
    missing_rate_delta: float = 0.0
    score: float                       # normalised 0–1; higher is better


class FidelityMetrics(BaseModel):
    """Aggregate statistical fidelity of synthetic vs real data."""

    per_column: list[ColumnFidelityScore]
    correlation_delta_mean: float      # mean |corr_real - corr_synthetic|
    overall_score: float               # weighted average of per-column scores
    passed: bool


# ---------------------------------------------------------------------------
# Privacy risk
# ---------------------------------------------------------------------------


class PrivacyMetrics(BaseModel):
    """Privacy risk assessment of the synthetic output."""

    dcr_p5: float                      # 5th-percentile distance to closest real record
    dcr_mean: float
    dcr_passed: bool
    mia_auc: float                     # membership inference attack AUC (target ≤ 0.55)
    mia_passed: bool
    sample_size_used: int
    overall_score: float               # normalised 0–1; higher = more private
    passed: bool


# ---------------------------------------------------------------------------
# Utility (TSTR)
# ---------------------------------------------------------------------------


class UtilityMetrics(BaseModel):
    """Train-on-Synthetic / Test-on-Real utility evaluation."""

    tstr_auc: float
    trtr_auc: float                    # baseline: Train-on-Real / Test-on-Real
    ratio: float                       # tstr_auc / trtr_auc; target ≥ 0.85
    overall_score: float
    passed: bool


# ---------------------------------------------------------------------------
# Semantic validation
# ---------------------------------------------------------------------------


class SemanticViolation(BaseModel):
    """A single implausible combination of values flagged by the LLM validator."""

    row_index: int
    affected_columns: list[str]
    description: str
    severity: SeverityLevel


class SemanticMetrics(BaseModel):
    """LLM-based plausibility check results."""

    violations: list[SemanticViolation] = Field(default_factory=list)
    violation_rate: float = 0.0        # violations / rows_sampled
    sample_size: int = 0
    passed: bool = True                # True if violation_rate < threshold


# ---------------------------------------------------------------------------
# Composite report
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: dict[str, float] = {
    "fidelity": 0.40,
    "privacy": 0.40,
    "utility": 0.20,
}


class QualityReport(BaseModel):
    """Full quality report attached to every SyntheticDataPackage."""

    run_id: str
    timestamp: datetime
    fidelity: FidelityMetrics
    privacy_risk: PrivacyMetrics
    utility: UtilityMetrics | None = None   # None if no real test set was provided
    semantic: SemanticMetrics
    overall_score: float
    pass_fail: bool

    @model_validator(mode="after")
    def check_overall_score_range(self) -> "QualityReport":
        if not 0.0 <= self.overall_score <= 1.0:
            raise ValueError(f"overall_score must be in [0, 1], got {self.overall_score}")
        return self
