"""Statistical fidelity scorer: measures similarity between real and synthetic data.

Per-column metrics:
  Categorical / boolean  — Jensen-Shannon Divergence (JSD)
  Continuous / discrete  — KS statistic + Wasserstein-1 distance

Cross-column metrics:
  Pearson correlation matrix delta (continuous / discrete columns)

Evidently AI HTML report generated as a supplementary artefact when
*output_dir* is provided to score().
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from synthforge.quality.report import ColumnFidelityScore, FidelityMetrics

if TYPE_CHECKING:
    pass  # avoid circular imports


# ---------------------------------------------------------------------------
# Per-column helpers
# ---------------------------------------------------------------------------


def _jsd(real: pd.Series, synth: pd.Series) -> float:
    """Jensen-Shannon divergence between two categorical distributions (0=identical)."""
    all_values = sorted(set(real.dropna().astype(str)) | set(synth.dropna().astype(str)))
    if not all_values:
        return 0.0
    p = real.dropna().astype(str).value_counts(normalize=True)
    q = synth.dropna().astype(str).value_counts(normalize=True)
    p_arr = np.array([p.get(v, 0.0) for v in all_values]) + 1e-12
    q_arr = np.array([q.get(v, 0.0) for v in all_values]) + 1e-12
    p_arr /= p_arr.sum()
    q_arr /= q_arr.sum()
    return float(jensenshannon(p_arr, q_arr))


def _ks(real: pd.Series, synth: pd.Series) -> float:
    """KS test statistic between two continuous distributions (0=identical)."""
    r = real.dropna().to_numpy(dtype=float)
    s = synth.dropna().to_numpy(dtype=float)
    if len(r) == 0 or len(s) == 0:
        return 0.0
    stat, _ = ks_2samp(r, s)
    return float(stat)


def _wasserstein_normalized(real: pd.Series, synth: pd.Series) -> float:
    """Wasserstein-1 distance normalised by the real data range (0=identical, 1=full range)."""
    r = real.dropna().to_numpy(dtype=float)
    s = synth.dropna().to_numpy(dtype=float)
    if len(r) == 0 or len(s) == 0:
        return 0.0
    data_range = float(r.max() - r.min())
    if data_range < 1e-12:
        return 0.0
    raw = float(wasserstein_distance(r, s))
    return min(raw / data_range, 1.0)


def _missing_rate_delta(real: pd.Series, synth: pd.Series) -> float:
    return abs(float(real.isna().mean()) - float(synth.isna().mean()))


def _column_score(
    jsd: float | None,
    ks: float | None,
    wasserstein_norm: float | None,
) -> float:
    """Normalised 0-1 score; higher = more similar. Average of available metrics."""
    parts: list[float] = []
    if jsd is not None:
        parts.append(1.0 - jsd)
    if ks is not None:
        parts.append(1.0 - ks)
    if wasserstein_norm is not None:
        parts.append(1.0 - wasserstein_norm)
    return float(np.mean(parts)) if parts else 1.0


# ---------------------------------------------------------------------------
# FidelityScorer
# ---------------------------------------------------------------------------


class FidelityScorer:
    """Measure statistical similarity between real and synthetic DataFrames.

    Parameters
    ----------
    passed_threshold:  Minimum overall_score to set passed=True (default 0.6).
    """

    def __init__(self, passed_threshold: float = 0.6) -> None:
        self._threshold = passed_threshold

    def score(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
        output_dir: Path | None = None,
    ) -> FidelityMetrics:
        """Return fidelity metrics comparing *real* and *synthetic*.

        If *output_dir* is given, an Evidently HTML drift report is saved there.
        """
        common_cols = [c for c in real.columns if c in synthetic.columns]

        per_column: list[ColumnFidelityScore] = []
        for col in common_cols:
            per_column.append(self._score_column(col, real[col], synthetic[col]))

        corr_delta = self._correlation_delta(real[common_cols], synthetic[common_cols])
        scores = [c.score for c in per_column]
        overall = float(np.mean(scores)) if scores else 1.0

        if output_dir is not None:
            self._evidently_report(real[common_cols], synthetic[common_cols], output_dir)

        return FidelityMetrics(
            per_column=per_column,
            correlation_delta_mean=corr_delta,
            overall_score=overall,
            passed=overall >= self._threshold,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _score_column(
        self, col: str, real: pd.Series, synth: pd.Series
    ) -> ColumnFidelityScore:
        dtype_str = str(real.dtype)
        missing_delta = _missing_rate_delta(real, synth)

        is_numeric = pd.api.types.is_numeric_dtype(real) and not pd.api.types.is_bool_dtype(real)

        jsd_val: float | None = None
        ks_val: float | None = None
        wass_val: float | None = None

        if is_numeric:
            ks_val = _ks(real, synth)
            wass_val = _wasserstein_normalized(real, synth)
        else:
            jsd_val = _jsd(real, synth)

        score = _column_score(jsd_val, ks_val, wass_val)
        # Penalise for missing rate difference
        score = max(0.0, score - missing_delta)

        return ColumnFidelityScore(
            column=col,
            dtype=dtype_str,
            jsd=jsd_val,
            ks_statistic=ks_val,
            wasserstein=wass_val,
            missing_rate_delta=missing_delta,
            score=score,
        )

    def _correlation_delta(self, real: pd.DataFrame, synth: pd.DataFrame) -> float:
        """Mean absolute difference in Pearson correlation matrices."""
        num_cols = real.select_dtypes(include="number").columns.tolist()
        if len(num_cols) < 2:
            return 0.0
        corr_real = real[num_cols].corr().values
        corr_synth = synth[num_cols].corr().values
        # Replace NaN (constant columns) with 0
        corr_real = np.nan_to_num(corr_real)
        corr_synth = np.nan_to_num(corr_synth)
        # Upper triangle only (exclude diagonal)
        mask = np.triu(np.ones_like(corr_real, dtype=bool), k=1)
        deltas = np.abs(corr_real[mask] - corr_synth[mask])
        return float(np.mean(deltas)) if len(deltas) > 0 else 0.0

    def _evidently_report(
        self, real: pd.DataFrame, synth: pd.DataFrame, output_dir: Path
    ) -> None:
        """Generate an Evidently HTML drift report (supplementary artefact)."""
        try:
            from evidently.metrics import DataDriftTable, DatasetDriftMetric
            from evidently.report import Report

            output_dir.mkdir(parents=True, exist_ok=True)
            report = Report(metrics=[DatasetDriftMetric(), DataDriftTable()])
            report.run(reference_data=real, current_data=synth)
            report.save_html(str(output_dir / "evidently_drift_report.html"))
        except Exception:
            pass  # Evidently errors are non-fatal
