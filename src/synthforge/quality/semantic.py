"""LLM-based semantic (plausibility) validator — Week 9.

Samples synthetic rows and asks the LLM to flag implausible combinations
(e.g., negative ages, impossible amounts for a given merchant category).

If the LLM is unavailable the result has status "skipped"; if the call or
its parsing fails, status "error". Neither counts as passing. Does NOT
auto-fix violations — they are logged
in the quality report for human review.
"""

from __future__ import annotations

import warnings

import pandas as pd
from pydantic import BaseModel, Field

from synthforge.core.exceptions import LLMUnavailableWarning
from synthforge.core.schema import SchemaProfile
from synthforge.core.types import SeverityLevel
from synthforge.quality.report import SemanticMetrics, SemanticViolation

# ---------------------------------------------------------------------------
# Internal model for LLM response parsing
# ---------------------------------------------------------------------------


class _ViolationItem(BaseModel):
    row_index: int
    affected_columns: list[str] = Field(default_factory=list)
    description: str = ""
    severity: SeverityLevel = "low"


class _ValidationOutput(BaseModel):
    violations: list[_ViolationItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

_SYSTEM = "You are a data quality analyst."


def _build_validation_prompt(
    sample: pd.DataFrame,
    schema: SchemaProfile,
) -> str:
    schema_lines = "\n".join(
        f"  {c.name} ({c.dtype})"
        + (f": {c.semantic_description}" if c.semantic_description else "")
        + (f" — constraints: {c.constraints}" if c.constraints else "")
        for c in schema.columns
    )

    table = sample.to_string(max_rows=None, max_cols=None)

    return (
        f"Dataset schema:\n{schema_lines}\n\n"
        f"Synthetic rows to validate (row_index is the column header index):\n{table}\n\n"
        "Identify rows with implausible or impossible combinations of values.\n"
        "Examples: negative ages, impossible amounts, dates out of range, "
        "logically inconsistent combinations.\n\n"
        "For each, give row_index, affected_columns, a description of why it is "
        "implausible, and severity (low, medium or high). "
        "If there are none, return an empty violations list."
    )


# ---------------------------------------------------------------------------
# SemanticValidator
# ---------------------------------------------------------------------------


class SemanticValidator:
    """Sample synthetic rows and ask the LLM to flag implausible combinations.

    Parameters
    ----------
    provider:  'anthropic', 'openai', or 'auto'.
    model:     LLM model to use (defaults to a cheaper/faster model).
    """

    def __init__(
        self,
        provider: str = "auto",
        model: str | None = None,
    ) -> None:
        from synthforge.profiler.llm_analyzer import (
            _ANTHROPIC_FAST_MODEL,
            _OPENAI_FAST_MODEL,
            _detect_provider,
        )

        self._provider = _detect_provider() if provider == "auto" else provider
        self._model = model or (
            _ANTHROPIC_FAST_MODEL if self._provider == "anthropic" else _OPENAI_FAST_MODEL
        )

    def validate(
        self,
        synthetic: pd.DataFrame,
        schema: SchemaProfile,
        sample_size: int = 100,
    ) -> SemanticMetrics:
        """Return semantic validation results for *synthetic* data.

        Returns status "skipped" if no LLM is available and "error" if the
        call fails, emitting LLMUnavailableWarning in both cases.
        """
        if self._provider is None:
            warnings.warn(
                "No API key found; skipping semantic validation.",
                LLMUnavailableWarning,
                stacklevel=2,
            )
            return SemanticMetrics(status="skipped", reason="no LLM API key found")

        n = min(sample_size, len(synthetic))
        sample = synthetic.sample(n, random_state=42).reset_index(drop=True)

        try:
            prompt = _build_validation_prompt(sample, schema)
            # Looked up at call time so tests can replace llm_analyzer._call_llm.
            from synthforge.profiler import llm_analyzer

            output = llm_analyzer._call_llm(
                prompt, _SYSTEM, self._model, self._provider,  # type: ignore[arg-type]
                _ValidationOutput, purpose="semantic_validation",
            ).parsed

            violations = [
                SemanticViolation(
                    row_index=v.row_index,
                    affected_columns=v.affected_columns,
                    description=v.description,
                    severity=v.severity,
                )
                for v in output.violations
            ]

            rate = len(violations) / n if n > 0 else 0.0

            return SemanticMetrics(
                status="passed" if rate < 0.05 else "failed",  # < 5% violations passes
                violations=violations,
                violation_rate=rate,
                sample_size=n,
            )

        except Exception as exc:
            warnings.warn(
                f"Semantic validation failed ({exc!r}); skipping.",
                LLMUnavailableWarning,
                stacklevel=2,
            )
            return SemanticMetrics(status="error", reason=repr(exc), sample_size=n)
