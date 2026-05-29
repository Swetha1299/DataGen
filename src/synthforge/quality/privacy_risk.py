"""Privacy risk scorer — implemented in Phase 3.

Two metrics:
  DCR  — Distance to Closest Record (5th-percentile + mean)
  MIA  — Membership Inference Attack AUC via shadow model (LightGBM)

Both run on a sample to bound compute cost. See plan.md — Phase 3.
"""

import pandas as pd

from synthforge.quality.report import PrivacyMetrics


class PrivacyRiskScorer:
    """Assess re-identification and membership inference risk."""

    def score(
        self,
        real_train: pd.DataFrame,
        synthetic: pd.DataFrame,
        sample_size: int = 10_000,
    ) -> PrivacyMetrics:
        """Return privacy risk metrics.

        *real_train* is the data used to train the generator.
        *synthetic* is the generated output.
        *sample_size* caps the number of rows used for DCR and MIA (performance).
        """
        raise NotImplementedError("PrivacyRiskScorer.score() — Phase 3")
