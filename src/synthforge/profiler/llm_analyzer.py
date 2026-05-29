"""LLM-based schema analysis — implemented in Phase 2, Week 8.

Two separate API calls (per plan.md):
  1. Schema analysis (GPT-4o): semantic descriptions, distribution hints, constraints.
  2. PII detection (GPT-4o-mini): focused, cheap PII classification.

Structured output parsed into Pydantic models via the OpenAI SDK.
Graceful degradation: if API is unavailable, returns the statistical profile unchanged.
"""

import warnings

from synthforge.core.exceptions import LLMUnavailableWarning
from synthforge.core.schema import SchemaProfile


class LLMAnalyzer:
    """Enrich a statistical SchemaProfile with LLM-generated semantics.

    Implemented in Phase 2, Week 8. See plan.md for prompt design and cost controls.
    """

    def analyze(self, profile: SchemaProfile) -> SchemaProfile:
        """Return an enriched copy of *profile* with LLM-populated fields.

        Falls back to the input profile unchanged if the LLM API is unavailable,
        emitting LLMUnavailableWarning.
        """
        warnings.warn(
            "LLMAnalyzer not yet implemented; returning statistical profile unchanged.",
            LLMUnavailableWarning,
            stacklevel=2,
        )
        return profile
