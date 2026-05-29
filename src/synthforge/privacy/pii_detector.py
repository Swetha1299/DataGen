"""LLM-based PII detection for schema columns — implemented in Phase 2, Week 8."""

from synthforge.core.schema import ColumnProfile, SchemaProfile


class PIIDetector:
    """Classifies columns as direct identifiers, quasi-identifiers, or neither.

    Uses gpt-4o-mini for pattern-based PII classification.
    Input: column names + dtypes + sanitised sample values (never real values).
    Output: PIIType annotation on each ColumnProfile.

    Implemented in Phase 2. See plan.md — Phase 2 Week 8.
    """

    def detect(self, schema: SchemaProfile) -> list[ColumnProfile]:
        """Return updated ColumnProfiles with is_pii and pii_type populated."""
        raise NotImplementedError("PIIDetector.detect() — Phase 2")
