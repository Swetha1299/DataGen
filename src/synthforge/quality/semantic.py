"""LLM-based semantic (plausibility) validator — implemented in Phase 2, Week 9."""

import pandas as pd

from synthforge.core.schema import SchemaProfile
from synthforge.quality.report import SemanticMetrics


class SemanticValidator:
    """Sample synthetic rows and ask the LLM to flag implausible combinations.

    Uses GPT-4o-mini. Samples 100 rows from the synthetic output.
    Returns structured SemanticMetrics — does NOT auto-fix violations.
    Falls back to an empty (passed=True) SemanticMetrics if LLM is unavailable.
    """

    def validate(
        self,
        synthetic: pd.DataFrame,
        schema: SchemaProfile,
        sample_size: int = 100,
    ) -> SemanticMetrics:
        """Return semantic validation results for *synthetic* data."""
        raise NotImplementedError("SemanticValidator.validate() — Phase 2")
