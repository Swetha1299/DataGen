"""Statistical fidelity scorer — implemented in Phase 3."""

import pandas as pd

from synthforge.quality.report import FidelityMetrics


class FidelityScorer:
    """Measure statistical similarity between real and synthetic DataFrames.

    Metrics (Phase 3):
      per-column  — JSD (categorical), KS + Wasserstein (continuous)
      cross-column — Pearson correlation delta, Cramér's V delta
      Evidently AI HTML drift report as a supplementary artefact
    """

    def score(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
    ) -> FidelityMetrics:
        """Return fidelity metrics comparing *real* and *synthetic*."""
        raise NotImplementedError("FidelityScorer.score() — Phase 3")
