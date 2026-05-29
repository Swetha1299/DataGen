"""Pydantic models for schema profiles produced by the profiler layer."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from synthforge.core.types import ColumnDtype, PIIType


class ColumnProfile(BaseModel):
    """Profile of a single column, populated in two passes.

    The statistical profiler fills structural fields (dtype, nullable,
    cardinality, null_rate). The LLM analyzer overwrites the semantic
    fields (is_pii, semantic_description, constraints, distribution_hint).
    Semantic fields have sensible defaults so the system runs without LLM.
    """

    # --- Structural fields (always populated by StatisticalProfiler) ---
    name: str
    dtype: ColumnDtype
    nullable: bool
    cardinality: int | None = None  # None for continuous columns
    null_rate: float = 0.0

    # --- Semantic fields (populated by LLMAnalyzer; defaults for graceful degradation) ---
    is_pii: bool = False
    pii_type: PIIType | None = None
    semantic_description: str = ""
    constraints: list[str] = Field(default_factory=list)
    distribution_hint: str | None = None  # e.g. "log_normal", "uniform", "multimodal"


class Relationship(BaseModel):
    """A cross-column constraint detected by the LLM or declared by the user."""

    columns: list[str]
    constraint_type: Literal[
        "ordering",           # e.g. signup_date < last_purchase_date
        "arithmetic",         # e.g. total = sum(items)
        "categorical_consistency",  # e.g. merchant_category constrains amount range
        "range",              # e.g. 0 <= probability <= 1
        "other",
    ]
    description: str
    formula: str | None = None  # machine-readable expression where applicable


class SchemaProfile(BaseModel):
    """Full schema profile for a dataset.

    Produced by the profiler layer and consumed by the generator,
    privacy layer, and quality scorer.
    """

    columns: list[ColumnProfile]
    row_count: int
    relationships: list[Relationship] = Field(default_factory=list)
    sensitive_fields: list[str] = Field(default_factory=list)  # column names flagged as PII
    generation_recommendations: dict[str, Any] = Field(default_factory=dict)

    def get_column(self, name: str) -> ColumnProfile:
        """Return the ColumnProfile for *name*; raise KeyError if not found."""
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(f"Column '{name}' not found in schema profile")

    @property
    def column_names(self) -> list[str]:
        """Ordered list of column names."""
        return [col.name for col in self.columns]

    @property
    def pii_columns(self) -> list[str]:
        """Column names flagged as PII."""
        return [col.name for col in self.columns if col.is_pii]
