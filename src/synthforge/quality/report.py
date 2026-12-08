"""Quality report Pydantic models and QualityScorer orchestrator."""

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, model_validator

from synthforge.core.types import SeverityLevel

if TYPE_CHECKING:
    import pandas as pd

    from synthforge.core.schema import SchemaProfile
    from synthforge.quality.fidelity import FidelityScorer
    from synthforge.quality.privacy_risk import PrivacyRiskScorer
    from synthforge.quality.utility import UtilityScorer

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
    # AUC of a classifier telling real rows from synthetic rows (target ≤ 0.55).
    # A detection test, NOT a membership inference attack: it does not test
    # whether specific training records can be identified. Accepts the old
    # names mia_auc / mia_passed as input.
    detection_auc: float
    detection_passed: bool
    sample_size_used: int
    overall_score: float               # normalised 0–1; higher = more private
    passed: bool

    @model_validator(mode="before")
    @classmethod
    def _accept_old_mia_names(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            for old, new in (("mia_auc", "detection_auc"), ("mia_passed", "detection_passed")):
                if old in data and new not in data:
                    data[new] = data.pop(old)
        return data

    @property
    def mia_auc(self) -> float:
        """Deprecated name for ``detection_auc``."""
        return self.detection_auc

    @property
    def mia_passed(self) -> bool:
        """Deprecated name for ``detection_passed``."""
        return self.detection_passed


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


SemanticStatus = Literal["passed", "failed", "skipped", "error"]


class SemanticMetrics(BaseModel):
    """LLM-based plausibility check results.

    status:
      passed   the check ran and the violation rate is under the threshold
      failed   the check ran and found too many violations
      skipped  the check was not run (LLM disabled, no API key, no schema)
      error    the check was attempted but the call or its parsing failed
    ``passed`` is True only for status "passed": a check that did not run
    never counts as passing.
    """

    status: SemanticStatus = "skipped"
    reason: str = ""                   # why it was skipped or errored
    violations: list[SemanticViolation] = Field(default_factory=list)
    violation_rate: float = 0.0        # violations / rows_sampled
    sample_size: int = 0
    passed: bool = False

    @model_validator(mode="before")
    @classmethod
    def _status_from_legacy_passed(cls, data: Any) -> Any:
        # Older callers set only passed=...; map it to a status.
        if isinstance(data, dict) and "status" not in data and "passed" in data:
            data = {**data, "status": "passed" if data["passed"] else "failed"}
        return data

    @model_validator(mode="after")
    def _passed_matches_status(self) -> "SemanticMetrics":
        self.passed = self.status == "passed"
        return self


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


# ---------------------------------------------------------------------------
# QualityScorer — orchestrates all three scorers and logs to MLflow
# ---------------------------------------------------------------------------


class QualityScorer:
    """Run all quality scorers and assemble a QualityReport.

    Parameters
    ----------
    weights:          Score weights for fidelity/privacy/utility (must sum to 1).
    fidelity_scorer:  Optional pre-configured FidelityScorer.
    privacy_scorer:   Optional pre-configured PrivacyRiskScorer.
    utility_scorer:   Optional pre-configured UtilityScorer.
    log_to_mlflow:    Whether to log metrics to the active MLflow run.
    run_semantic:     Whether to run the LLM semantic validator. Set False to
                      guarantee no LLM call is made during scoring.
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        fidelity_scorer: "FidelityScorer | None" = None,
        privacy_scorer: "PrivacyRiskScorer | None" = None,
        utility_scorer: "UtilityScorer | None" = None,
        log_to_mlflow: bool = False,
        run_semantic: bool = True,
    ) -> None:
        from synthforge.quality.fidelity import FidelityScorer
        from synthforge.quality.privacy_risk import PrivacyRiskScorer
        from synthforge.quality.utility import UtilityScorer

        self._weights = weights or DEFAULT_WEIGHTS
        self._fidelity = fidelity_scorer or FidelityScorer()
        self._privacy = privacy_scorer or PrivacyRiskScorer()
        self._utility = utility_scorer or UtilityScorer()
        self._log_mlflow = log_to_mlflow
        self._run_semantic = run_semantic

    def score(
        self,
        real_train: "pd.DataFrame",
        synthetic: "pd.DataFrame",
        real_test: "pd.DataFrame | None" = None,
        target_column: str | None = None,
        schema: "SchemaProfile | None" = None,
        output_dir: Path | None = None,
    ) -> QualityReport:
        """Run all scorers and return a QualityReport.

        Parameters
        ----------
        real_train:     Real training data (used for fidelity + privacy scoring).
        synthetic:      Generated synthetic data.
        real_test:      Held-out real data for TSTR utility scoring (optional).
        target_column:  Column name used as label in TSTR (required if real_test given).
        schema:         SchemaProfile for semantic validator context (optional).
        output_dir:     If given, write Evidently HTML report here (optional).
        """
        # --- Fidelity ---
        fidelity = self._fidelity.score(real_train, synthetic, output_dir=output_dir)

        # --- Privacy risk ---
        privacy = self._privacy.score(real_train, synthetic)

        # --- Utility (TSTR) ---
        utility: UtilityMetrics | None = None
        if real_test is not None and target_column is not None:
            utility = self._utility.score(
                synthetic_train=synthetic,
                real_train=real_train,
                real_test=real_test,
                target_column=target_column,
            )

        # --- Semantic (skip if disabled or no schema; LLM unavailable degrades gracefully) ---
        if self._run_semantic and schema is not None:
            from synthforge.quality.semantic import SemanticValidator
            semantic = SemanticValidator().validate(synthetic, schema)
        elif not self._run_semantic:
            semantic = SemanticMetrics(status="skipped", reason="LLM use disabled")
        else:
            semantic = SemanticMetrics(status="skipped", reason="no schema profile given")

        # --- Composite score ---
        w = self._weights
        components: list[float] = [
            w.get("fidelity", 0.40) * fidelity.overall_score,
            w.get("privacy", 0.40) * privacy.overall_score,
        ]
        if utility is not None:
            components.append(w.get("utility", 0.20) * utility.overall_score)
        else:
            # redistribute utility weight to fidelity + privacy
            scale = 1.0 / (1.0 - w.get("utility", 0.20))
            components = [c * scale for c in components]

        overall = float(min(sum(components), 1.0))
        # A semantic check that ran and failed, or errored, fails the report.
        # "skipped" does not (it was not requested or no LLM is available);
        # the status in the report shows it did not run.
        semantic_ok = semantic.status in ("passed", "skipped")
        pass_fail = (
            fidelity.passed
            and privacy.passed
            and (utility is None or utility.passed)
            and semantic_ok
        )

        report = QualityReport(
            run_id=str(uuid.uuid4()),
            timestamp=datetime.now(UTC),
            fidelity=fidelity,
            privacy_risk=privacy,
            utility=utility,
            semantic=semantic,
            overall_score=overall,
            pass_fail=pass_fail,
        )

        if self._log_mlflow:
            self._log_to_mlflow(report)

        return report

    # ------------------------------------------------------------------
    # MLflow logging
    # ------------------------------------------------------------------

    def _log_to_mlflow(self, report: QualityReport) -> None:
        try:
            import mlflow

            mlflow.log_metrics({
                "quality/overall": report.overall_score,
                "quality/fidelity": report.fidelity.overall_score,
                "quality/fidelity_corr_delta": report.fidelity.correlation_delta_mean,
                "quality/privacy": report.privacy_risk.overall_score,
                "quality/privacy_dcr_p5": report.privacy_risk.dcr_p5,
                "quality/privacy_detection_auc": report.privacy_risk.detection_auc,
            })
            if report.utility is not None:
                mlflow.log_metrics({
                    "quality/utility_tstr": report.utility.tstr_auc,
                    "quality/utility_trtr": report.utility.trtr_auc,
                    "quality/utility_ratio": report.utility.ratio,
                })
            mlflow.log_dict(report.model_dump(mode="json"), "quality_report.json")
        except Exception:
            pass  # MLflow errors are non-fatal
