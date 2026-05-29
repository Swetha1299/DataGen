"""Statistical data profiler — implemented in Phase 2, Week 7.

Produces a SchemaProfile from a DataFrame with no LLM dependency.
This is the input to LLMAnalyzer and the fallback when LLM is unavailable.
"""

import pandas as pd

from synthforge.core.schema import SchemaProfile


class StatisticalProfiler:
    """Compute structural and statistical properties of a DataFrame.

    Fills all ColumnProfile fields except the LLM-generated ones
    (semantic_description, is_pii, pii_type, constraints, distribution_hint).

    Also computes the schema fingerprint used for LLM result caching.
    Implemented in Phase 2, Week 7. See plan.md for field-level spec.
    """

    def profile(self, data: pd.DataFrame) -> SchemaProfile:
        """Return a SchemaProfile populated from statistical analysis of *data*."""
        raise NotImplementedError("StatisticalProfiler.profile() — Phase 2")

    def fingerprint(self, data: pd.DataFrame) -> str:
        """Return a SHA-256 fingerprint of the dataset's structure.

        Same schema structure → same fingerprint → LLM cache hit.
        """
        raise NotImplementedError("StatisticalProfiler.fingerprint() — Phase 2")
