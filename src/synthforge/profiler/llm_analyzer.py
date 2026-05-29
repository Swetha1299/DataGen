"""LLM-based schema analysis — Week 8.

Two separate API calls (per plan.md):
  1. Schema analysis (claude-sonnet-4-6 or gpt-4o): semantic descriptions,
     distribution hints, constraints, relationships, generation recommendations.
  2. PII detection (claude-haiku or gpt-4o-mini): focused, cheap classification.

Structured output is extracted from JSON code blocks in the response and
validated with internal Pydantic models before updating the SchemaProfile.

Graceful degradation: any exception during the API call emits
LLMUnavailableWarning and returns the input profile unchanged.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import warnings
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from synthforge.core.exceptions import LLMUnavailableWarning
from synthforge.core.schema import ColumnProfile, Relationship, SchemaProfile
from synthforge.core.types import PIIType
from synthforge.profiler.cache import SchemaCache
from synthforge.profiler.statistical import StatisticalProfiler

# ---------------------------------------------------------------------------
# Internal Pydantic models for LLM response parsing
# ---------------------------------------------------------------------------


class _ColumnAnalysis(BaseModel):
    name: str
    semantic_description: str = ""
    distribution_hint: str | None = None
    constraints: list[str] = Field(default_factory=list)
    is_pii: bool = False
    pii_type: PIIType | None = None


class _RelationshipItem(BaseModel):
    columns: list[str]
    constraint_type: str = "other"
    description: str = ""
    formula: str | None = None


class _SchemaAnalysisOutput(BaseModel):
    columns: list[_ColumnAnalysis] = Field(default_factory=list)
    relationships: list[_RelationshipItem] = Field(default_factory=list)
    generation_recommendations: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Provider detection & API call helpers
# ---------------------------------------------------------------------------

_Provider = Literal["anthropic", "openai"]

_ANTHROPIC_SCHEMA_MODEL = "claude-sonnet-4-6"
_ANTHROPIC_PII_MODEL = "claude-haiku-4-5-20251001"
_OPENAI_SCHEMA_MODEL = "gpt-4o"
_OPENAI_PII_MODEL = "gpt-4o-mini"

# Approximate cost per 1M tokens (USD) — used for cache logging only
_COST_PER_1M: dict[str, dict[str, float]] = {
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
    "claude-haiku-4-5-20251001": {"input": 0.25, "output": 1.25},
    "gpt-4o": {"input": 5.0, "output": 15.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}


def _detect_provider() -> _Provider | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


def _extract_json(text: str) -> str:
    """Extract JSON content from a response that may contain markdown code fences."""
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    # Fallback: strip surrounding whitespace and hope it's raw JSON
    return text.strip()


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = _COST_PER_1M.get(model, {"input": 5.0, "output": 15.0})
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


def _call_anthropic(prompt: str, system: str, model: str) -> tuple[str, float]:
    """Return (response_text, cost_usd). Raises on any error."""
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    # Find the first TextBlock in the content list
    text = next(
        (block.text for block in msg.content if hasattr(block, "text")),
        "{}",
    )
    cost = _estimate_cost(model, msg.usage.input_tokens, msg.usage.output_tokens)
    return text, cost


def _call_openai(prompt: str, system: str, model: str) -> tuple[str, float]:
    """Return (response_text, cost_usd). Raises on any error."""
    import openai

    client = openai.OpenAI()
    resp = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    text = resp.choices[0].message.content or "{}"
    usage = resp.usage
    input_t = usage.prompt_tokens if usage else 0
    output_t = usage.completion_tokens if usage else 0
    cost = _estimate_cost(model, input_t, output_t)
    return text, cost


def _call_llm(
    prompt: str,
    system: str,
    model: str,
    provider: _Provider,
) -> tuple[str, float]:
    if provider == "anthropic":
        return _call_anthropic(prompt, system, model)
    return _call_openai(prompt, system, model)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

_SCHEMA_SYSTEM = (
    "You are a data analyst specialising in synthetic data generation. "
    "Respond ONLY with a valid JSON object — no markdown, no extra text."
)

_SCHEMA_RESPONSE_TEMPLATE = """{
  "columns": [
    {
      "name": "column_name",
      "semantic_description": "what this column represents",
      "distribution_hint": null,
      "constraints": [],
      "is_pii": false,
      "pii_type": null
    }
  ],
  "relationships": [],
  "generation_recommendations": {}
}"""


def _build_schema_prompt(profile: SchemaProfile, summaries: dict[str, str]) -> str:
    col_lines = "\n".join(
        f"- {c.name} ({c.dtype}): {summaries.get(c.name, '')}"
        for c in profile.columns
    )
    return (
        f"Dataset: {profile.row_count:,} rows, {len(profile.columns)} columns.\n\n"
        f"Columns:\n{col_lines}\n\n"
        "For each column provide:\n"
        "  semantic_description: what the column represents\n"
        "  distribution_hint: 'log_normal', 'uniform', 'bimodal', etc. (or null)\n"
        "  constraints: list of value constraints e.g. ['age >= 18', 'amount > 0']\n"
        "  is_pii: true if column contains personally identifiable information\n"
        "  pii_type: 'direct_identifier' | 'quasi_identifier' | 'sensitive_attribute' | null\n\n"
        "Also identify:\n"
        "  relationships: cross-column dependencies (ordering, arithmetic, etc.)\n"
        "  generation_recommendations: any special handling notes\n\n"
        f"Return a JSON object matching this structure:\n{_SCHEMA_RESPONSE_TEMPLATE}"
    )


# ---------------------------------------------------------------------------
# LLMAnalyzer
# ---------------------------------------------------------------------------


class LLMAnalyzer:
    """Enrich a statistical SchemaProfile with LLM-generated semantic fields.

    Parameters
    ----------
    provider:      'anthropic', 'openai', or 'auto' (detects from env vars).
    schema_model:  Model for the main schema analysis call.
    pii_model:     Cheaper model for PII detection (currently bundled into
                   the schema analysis call to save API round trips).
    cache:         Optional SchemaCache to avoid re-calling the LLM for
                   datasets with identical fingerprints.

    Graceful degradation
    --------------------
    Any exception during the API call — missing key, network error, parse
    failure — emits ``LLMUnavailableWarning`` and returns the input profile
    unchanged. The pipeline continues with statistical-only defaults.
    """

    def __init__(
        self,
        provider: Literal["anthropic", "openai", "auto"] = "auto",
        schema_model: str | None = None,
        pii_model: str | None = None,
        cache: SchemaCache | None = None,
    ) -> None:
        self._provider: _Provider | None = (
            _detect_provider() if provider == "auto" else provider
        )
        self._schema_model = schema_model or self._default_schema_model()
        self._pii_model = pii_model or self._default_pii_model()
        self._cache = cache
        self._stat = StatisticalProfiler()

    def analyze(
        self,
        profile: SchemaProfile,
        data: pd.DataFrame | None = None,
        fingerprint: str | None = None,
    ) -> SchemaProfile:
        """Return an enriched copy of *profile* with LLM-populated fields.

        Falls back to the input profile unchanged if:
        - No API key is available in the environment
        - The API call fails for any reason
        - JSON parsing of the response fails

        In all fallback cases a ``LLMUnavailableWarning`` is emitted.
        """
        # --- Cache check ---
        if self._cache is not None and fingerprint is not None:
            cached = self._cache.get(fingerprint)
            if cached is not None:
                return cached

        # --- Provider check ---
        if self._provider is None:
            warnings.warn(
                "No ANTHROPIC_API_KEY or OPENAI_API_KEY found in environment. "
                "Running with statistical-only schema profile.",
                LLMUnavailableWarning,
                stacklevel=2,
            )
            return profile

        # --- Build stats for prompt ---
        summaries: dict[str, str]
        if data is not None:
            summaries = self._stat.column_summaries(data)
        else:
            summaries = {c.name: f"({c.dtype})" for c in profile.columns}

        try:
            enriched, cost = self._run_schema_analysis(profile, summaries)

            # Store in cache
            if self._cache is not None and fingerprint is not None:
                self._cache.set(fingerprint, enriched, self._schema_model, cost)

            return enriched

        except Exception as exc:
            warnings.warn(
                f"LLM schema analysis failed ({exc!r}). "
                "Returning statistical profile unchanged.",
                LLMUnavailableWarning,
                stacklevel=2,
            )
            return profile

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_schema_analysis(
        self, profile: SchemaProfile, summaries: dict[str, str]
    ) -> tuple[SchemaProfile, float]:
        prompt = _build_schema_prompt(profile, summaries)
        assert self._provider is not None  # checked before calling this method
        raw, cost = _call_llm(prompt, _SCHEMA_SYSTEM, self._schema_model, self._provider)

        json_str = _extract_json(raw)
        output = _SchemaAnalysisOutput.model_validate(json.loads(json_str))

        enriched = self._merge(profile, output)
        return enriched, cost

    def _merge(
        self, base: SchemaProfile, output: _SchemaAnalysisOutput
    ) -> SchemaProfile:
        """Overlay LLM-generated fields onto a copy of *base*."""
        llm_by_name = {c.name: c for c in output.columns}

        new_columns: list[ColumnProfile] = []
        for col in base.columns:
            llm = llm_by_name.get(col.name)
            if llm is None:
                new_columns.append(col)
                continue
            new_columns.append(
                col.model_copy(
                    update={
                        "semantic_description": llm.semantic_description,
                        "distribution_hint": llm.distribution_hint or col.distribution_hint,
                        "constraints": llm.constraints or col.constraints,
                        "is_pii": llm.is_pii,
                        "pii_type": llm.pii_type,
                    }
                )
            )

        relationships: list[Relationship] = []
        for r in output.relationships:
            with contextlib.suppress(Exception):
                relationships.append(
                    Relationship(
                        columns=r.columns,
                        constraint_type=r.constraint_type,  # type: ignore[arg-type]
                        description=r.description,
                        formula=r.formula,
                    )
                )

        sensitive = [c.name for c in new_columns if c.is_pii]

        return base.model_copy(
            update={
                "columns": new_columns,
                "relationships": relationships,
                "sensitive_fields": sensitive,
                "generation_recommendations": output.generation_recommendations,
            }
        )

    def _default_schema_model(self) -> str:
        if self._provider == "anthropic":
            return _ANTHROPIC_SCHEMA_MODEL
        return _OPENAI_SCHEMA_MODEL

    def _default_pii_model(self) -> str:
        if self._provider == "anthropic":
            return _ANTHROPIC_PII_MODEL
        return _OPENAI_PII_MODEL
