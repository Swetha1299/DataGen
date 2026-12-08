"""LLM calls use native structured output, timeouts and retries (review item 13).

The SDK clients are replaced with fakes, so no network call is made.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from synthforge.profiler import llm_analyzer
from synthforge.profiler.llm_analyzer import (
    LLMAnalyzer,
    LLMResponseError,
    _call_llm,
    _SchemaAnalysisOutput,
)
from synthforge.profiler.statistical import StatisticalProfiler

_DF = pd.DataFrame({"email": ["a@x.io", "b@y.io"], "age": [30, 40]})
_PARSED = _SchemaAnalysisOutput.model_validate({
    "columns": [
        {"name": "email", "semantic_description": "contact email", "is_pii": True,
         "pii_type": "direct_identifier"},
        {"name": "age", "semantic_description": "age in years", "constraints": ["age >= 0"]},
    ],
    "relationships": [{"columns": ["age"], "constraint_type": "range",
                       "description": "0 to 120"}],
    "generation_recommendations": ["keep ages integer"],
})


def _install_fake_anthropic(
    monkeypatch: pytest.MonkeyPatch, stop_reason: str = "end_turn",
    parsed: Any = _PARSED,
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    class FakeMessages:
        def parse(self, **kw: Any) -> Any:
            seen["parse"] = kw
            return SimpleNamespace(
                stop_reason=stop_reason, parsed_output=parsed,
                usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
            )

    class FakeAnthropic:
        def __init__(self, **kw: Any) -> None:
            seen["client"] = kw
            self.messages = FakeMessages()

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    return seen


def _install_fake_openai(
    monkeypatch: pytest.MonkeyPatch, refusal: str | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    class FakeCompletions:
        def parse(self, **kw: Any) -> Any:
            seen["parse"] = kw
            msg = SimpleNamespace(parsed=None if refusal else _PARSED, refusal=refusal)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
                usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200),
            )

    class FakeOpenAI:
        def __init__(self, **kw: Any) -> None:
            seen["client"] = kw
            self.chat = SimpleNamespace(completions=FakeCompletions())

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    return seen


def test_anthropic_call_uses_output_format_timeout_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _install_fake_anthropic(monkeypatch)
    result = _call_llm("p", "s", "claude-sonnet-4-6", "anthropic", _SchemaAnalysisOutput)

    assert seen["client"] == {"timeout": llm_analyzer.LLM_TIMEOUT_S,
                              "max_retries": llm_analyzer.LLM_MAX_RETRIES}
    assert seen["parse"]["output_format"] is _SchemaAnalysisOutput
    assert seen["parse"]["system"] == "s"
    assert result.parsed is _PARSED
    assert (result.input_tokens, result.output_tokens) == (1000, 200)


def test_openai_call_uses_json_schema_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install_fake_openai(monkeypatch)
    result = _call_llm("p", "s", "gpt-4o", "openai", _SchemaAnalysisOutput)

    assert seen["client"] == {"timeout": llm_analyzer.LLM_TIMEOUT_S,
                              "max_retries": llm_analyzer.LLM_MAX_RETRIES}
    assert seen["parse"]["response_format"] is _SchemaAnalysisOutput
    assert result.parsed is _PARSED


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_anthropic_unusable_stop_reasons_raise(
    monkeypatch: pytest.MonkeyPatch, stop_reason: str
) -> None:
    _install_fake_anthropic(monkeypatch, stop_reason=stop_reason)
    with pytest.raises(LLMResponseError):
        _call_llm("p", "s", "claude-sonnet-4-6", "anthropic", _SchemaAnalysisOutput)


def test_anthropic_missing_parsed_output_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_anthropic(monkeypatch, parsed=None)
    with pytest.raises(LLMResponseError):
        _call_llm("p", "s", "claude-sonnet-4-6", "anthropic", _SchemaAnalysisOutput)


def test_openai_refusal_and_truncation_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_openai(monkeypatch, refusal="no")
    with pytest.raises(LLMResponseError, match="declined"):
        _call_llm("p", "s", "gpt-4o", "openai", _SchemaAnalysisOutput)
    _install_fake_openai(monkeypatch, finish_reason="length")
    with pytest.raises(LLMResponseError, match="cut off"):
        _call_llm("p", "s", "gpt-4o", "openai", _SchemaAnalysisOutput)


def test_analyzer_merges_structured_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key_for_test")
    _install_fake_anthropic(monkeypatch)
    profile = StatisticalProfiler().profile(_DF)

    out = LLMAnalyzer().analyze(profile, data=_DF)

    email = next(c for c in out.columns if c.name == "email")
    assert email.is_pii and email.pii_type == "direct_identifier"
    assert out.sensitive_fields == ["email"]
    assert out.relationships[0].constraint_type == "range"
    assert out.generation_recommendations == {"notes": ["keep ages integer"]}


# ---------------------------------------------------------------------------
# Per-call logging and cost (review item 15)
# ---------------------------------------------------------------------------


def test_successful_call_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _install_fake_anthropic(monkeypatch)
    with caplog.at_level("INFO", logger="synthforge.llm"):
        _call_llm("secret prompt", "s", "claude-sonnet-4-6", "anthropic",
                  _SchemaAnalysisOutput, purpose="schema_analysis")

    (rec,) = caplog.records
    fields = rec.llm_call  # type: ignore[attr-defined]
    assert fields["status"] == "ok" and fields["purpose"] == "schema_analysis"
    assert fields["model"] == "claude-sonnet-4-6"
    assert (fields["input_tokens"], fields["output_tokens"]) == (1000, 200)
    assert fields["cost_usd"] == pytest.approx(1000 * 3e-6 + 200 * 15e-6)
    assert isinstance(fields["latency_ms"], int)
    assert "secret prompt" not in rec.getMessage()


def test_failed_call_is_logged_and_reraised(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _install_fake_anthropic(monkeypatch, stop_reason="refusal")
    with caplog.at_level("INFO", logger="synthforge.llm"), \
            pytest.raises(LLMResponseError):
        _call_llm("p", "s", "claude-sonnet-4-6", "anthropic", _SchemaAnalysisOutput)

    (rec,) = caplog.records
    assert rec.levelname == "WARNING"
    assert rec.llm_call["status"] == "error"  # type: ignore[attr-defined]
    assert "declined" in rec.llm_call["error"]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("model", "per_mtok_in", "per_mtok_out"),
    [
        ("claude-sonnet-4-6", 3.0, 15.0),
        ("claude-haiku-4-5", 1.0, 5.0),
        ("claude-haiku-4-5-20251001", 1.0, 5.0),
        ("gpt-4o", 2.5, 10.0),
        ("gpt-4o-2024-08-06", 2.5, 10.0),
        ("gpt-4o-mini", 0.15, 0.60),
        ("gpt-4o-mini-2024-07-18", 0.15, 0.60),
    ],
)
def test_prices(model: str, per_mtok_in: float, per_mtok_out: float) -> None:
    from synthforge.profiler.llm_analyzer import _estimate_cost

    assert _estimate_cost(model, 1_000_000, 0) == pytest.approx(per_mtok_in)
    assert _estimate_cost(model, 0, 1_000_000) == pytest.approx(per_mtok_out)


def test_unknown_model_has_no_cost_rather_than_a_guess() -> None:
    from synthforge.profiler.llm_analyzer import _estimate_cost

    assert _estimate_cost("some-new-model", 1000, 1000) is None
