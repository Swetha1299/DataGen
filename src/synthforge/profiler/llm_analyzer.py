"""LLM-based schema analysis — Week 8.

Two separate API calls (per plan.md):
  1. Schema analysis (claude-sonnet-4-6 or gpt-4o): semantic descriptions,
     distribution hints, constraints, relationships, generation recommendations.
  2. PII detection (claude-haiku or gpt-4o-mini): focused, cheap classification.

Replies use each SDK's native structured output (Anthropic ``messages.parse``
with ``output_format``, OpenAI ``chat.completions.parse`` with a JSON schema
``response_format``), so the API returns JSON that matches the internal
Pydantic models; nothing is scraped from free text. Every call has an explicit
timeout and retry count.

Graceful degradation: any exception during the API call emits
LLMUnavailableWarning and returns the input profile unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
import warnings
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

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
    constraint_type: Literal[
        "ordering", "arithmetic", "categorical_consistency", "range", "other"
    ] = "other"
    description: str = ""
    formula: str | None = None


class _SchemaAnalysisOutput(BaseModel):
    columns: list[_ColumnAnalysis] = Field(default_factory=list)
    relationships: list[_RelationshipItem] = Field(default_factory=list)
    # A list of short notes: structured-output JSON schemas cannot hold a
    # free-form object, so the notes are stored as {"notes": [...]}.
    generation_recommendations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Provider detection & API call helpers
# ---------------------------------------------------------------------------

_Provider = Literal["anthropic", "openai"]

_ANTHROPIC_SCHEMA_MODEL = "claude-sonnet-4-6"
_ANTHROPIC_PII_MODEL = "claude-haiku-4-5"
_OPENAI_SCHEMA_MODEL = "gpt-4o"
_OPENAI_PII_MODEL = "gpt-4o-mini"

# List price per 1M tokens (USD), standard tier, no caching or batch discount.
# Used for logging and the cache's cost column only; check the providers'
# pricing pages before relying on it. Dated model IDs (e.g.
# "claude-haiku-4-5-20251001", "gpt-4o-2024-08-06") match their base entry.
_COST_PER_1M: dict[str, dict[str, float]] = {
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0},
    "gpt-4o": {"input": 2.5, "output": 10.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

logger = logging.getLogger("synthforge.llm")


def _detect_provider() -> _Provider | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


def _rates(model: str) -> dict[str, float] | None:
    if model in _COST_PER_1M:
        return _COST_PER_1M[model]
    # Longest base ID the model starts with, so gpt-4o-mini-* is not priced as gpt-4o.
    bases = [k for k in _COST_PER_1M if model.startswith(k + "-")]
    return _COST_PER_1M[max(bases, key=len)] if bases else None


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD, or None for a model with no known price (never a guess)."""
    rates = _rates(model)
    if rates is None:
        return None
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


# Seconds per HTTP attempt, and SDK-level retries (connection errors, 408,
# 409, 429 and 5xx are retried with backoff). Worst case wall clock is about
# LLM_TIMEOUT_S * (LLM_MAX_RETRIES + 1).
LLM_TIMEOUT_S = 60.0
LLM_MAX_RETRIES = 3
_MAX_OUTPUT_TOKENS = 8192

_T = TypeVar("_T", bound=BaseModel)


class LLMResponseError(RuntimeError):
    """The API answered, but not with a usable structured reply."""


@dataclass(frozen=True)
class LLMResult(Generic[_T]):
    """A validated structured reply plus what the call used."""

    parsed: _T
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the model's price is unknown


def _call_anthropic(
    prompt: str, system: str, model: str, output_type: type[_T]
) -> LLMResult[_T]:
    """Call Claude with a JSON-schema output format. Raises on any error."""
    import anthropic

    client = anthropic.Anthropic(timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES)
    msg = client.messages.parse(
        model=model,
        max_tokens=_MAX_OUTPUT_TOKENS,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=output_type,
    )
    if msg.stop_reason == "refusal":
        raise LLMResponseError(f"{model} declined the request")
    if msg.stop_reason == "max_tokens":
        raise LLMResponseError(f"{model} reply was cut off at {_MAX_OUTPUT_TOKENS} tokens")
    parsed = msg.parsed_output
    if parsed is None:
        raise LLMResponseError(f"{model} returned no structured output")
    in_t, out_t = msg.usage.input_tokens, msg.usage.output_tokens
    return LLMResult(parsed, model, in_t, out_t, _estimate_cost(model, in_t, out_t))


def _call_openai(
    prompt: str, system: str, model: str, output_type: type[_T]
) -> LLMResult[_T]:
    """Call OpenAI with a strict JSON-schema response format. Raises on any error."""
    import openai

    client = openai.OpenAI(timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES)
    resp = client.chat.completions.parse(
        model=model,
        max_completion_tokens=_MAX_OUTPUT_TOKENS,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        response_format=output_type,
    )
    choice = resp.choices[0]
    if choice.message.refusal:
        raise LLMResponseError(f"{model} declined the request: {choice.message.refusal}")
    if choice.finish_reason == "length":
        raise LLMResponseError(f"{model} reply was cut off at {_MAX_OUTPUT_TOKENS} tokens")
    parsed = choice.message.parsed
    if parsed is None:
        raise LLMResponseError(f"{model} returned no structured output")
    in_t = resp.usage.prompt_tokens if resp.usage else 0
    out_t = resp.usage.completion_tokens if resp.usage else 0
    return LLMResult(parsed, model, in_t, out_t, _estimate_cost(model, in_t, out_t))


def _call_llm(
    prompt: str,
    system: str,
    model: str,
    provider: _Provider,
    output_type: type[_T],
    purpose: str = "",
) -> LLMResult[_T]:
    """Return the reply parsed as *output_type*. Raises on any failure.

    Every call, successful or not, is logged on the ``synthforge.llm`` logger
    with provider, model, purpose, tokens, latency, cost and any error. The
    same fields are attached to the record as ``record.llm_call`` for
    structured handlers. Prompts and replies are never logged.
    """
    start = time.perf_counter()
    fields: dict[str, object] = {"provider": provider, "model": model, "purpose": purpose}
    try:
        if provider == "anthropic":
            result = _call_anthropic(prompt, system, model, output_type)
        else:
            result = _call_openai(prompt, system, model, output_type)
    except Exception as exc:
        fields.update(status="error", latency_ms=round((time.perf_counter() - start) * 1000),
                      error=repr(exc))
        logger.warning(
            "llm_call status=error provider=%s model=%s purpose=%s latency_ms=%s error=%s",
            provider, model, purpose, fields["latency_ms"], fields["error"],
            extra={"llm_call": fields},
        )
        raise
    fields.update(
        status="ok", latency_ms=round((time.perf_counter() - start) * 1000),
        input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        cost_usd=result.cost_usd,
    )
    cost = "unknown" if result.cost_usd is None else f"{result.cost_usd:.6f}"
    logger.info(
        "llm_call status=ok provider=%s model=%s purpose=%s input_tokens=%d "
        "output_tokens=%d latency_ms=%s cost_usd=%s",
        provider, model, purpose, result.input_tokens, result.output_tokens,
        fields["latency_ms"], cost, extra={"llm_call": fields},
    )
    return result


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

_SCHEMA_SYSTEM = "You are a data analyst specialising in synthetic data generation."


# Bump when _build_schema_prompt changes its wording. Changes to the system
# prompt or to the output schema are picked up by the hash automatically.
SCHEMA_PROMPT_VERSION = "2"


def schema_prompt_version() -> str:
    """Identifier of the schema-analysis prompt, used in the cache key."""
    digest = hashlib.sha256(
        (_SCHEMA_SYSTEM + json.dumps(_SchemaAnalysisOutput.model_json_schema(),
                                     sort_keys=True)).encode()
    ).hexdigest()[:12]
    return f"{SCHEMA_PROMPT_VERSION}-{digest}"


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
        "  generation_recommendations: short notes on any special handling\n"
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
        # --- Cache check (keyed on data, model and prompt version) ---
        if self._cache is not None and fingerprint is not None:
            cached = self._cache.get(fingerprint, self._schema_model, schema_prompt_version())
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
                self._cache.set(
                    fingerprint, enriched, model=self._schema_model, cost_usd=cost,
                    prompt_version=schema_prompt_version(),
                )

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
    ) -> tuple[SchemaProfile, float | None]:
        prompt = _build_schema_prompt(profile, summaries)
        assert self._provider is not None  # checked before calling this method
        result = _call_llm(
            prompt, _SCHEMA_SYSTEM, self._schema_model, self._provider,
            _SchemaAnalysisOutput, purpose="schema_analysis",
        )
        enriched = self._merge(profile, result.parsed)
        return enriched, result.cost_usd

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
                        constraint_type=r.constraint_type,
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
                "generation_recommendations": (
                    {"notes": output.generation_recommendations}
                    if output.generation_recommendations else {}
                ),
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
