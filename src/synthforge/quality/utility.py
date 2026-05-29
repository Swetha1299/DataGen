"""TSTR utility scorer — implemented in Phase 3.

Train on Synthetic, Test on Real.
Requires a held-out real test set separate from the generator training data.
Uses LightGBM as the downstream classifier.
"""

import pandas as pd

from synthforge.quality.report import UtilityMetrics


class UtilityScorer:
    """Measure downstream ML utility of the synthetic data via TSTR."""

    def score(
        self,
        synthetic_train: pd.DataFrame,
        real_train: pd.DataFrame,
        real_test: pd.DataFrame,
        target_column: str,
    ) -> UtilityMetrics:
        """Return TSTR utility metrics.

        Trains LightGBM on *synthetic_train* and *real_train* separately,
        evaluates both on *real_test*, and returns the TSTR/TRTR AUC ratio.
        Target ratio ≥ 0.85 (Goal G1 from scope doc).
        """
        raise NotImplementedError("UtilityScorer.score() — Phase 3")
