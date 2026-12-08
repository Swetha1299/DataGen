"""The semantic check must say when it did not run (review item 11)."""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd
import pytest

from synthforge.profiler.statistical import StatisticalProfiler
from synthforge.quality.report import SemanticMetrics

_DF = pd.DataFrame({"age": [30, 41, 52, 63], "city": ["a", "b", "a", "c"]})
_SCHEMA = StatisticalProfiler().profile(_DF)


def _validate_with(monkeypatch: pytest.MonkeyPatch, fake_llm: Any) -> SemanticMetrics:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key_for_test")
    from synthforge.profiler import llm_analyzer
    from synthforge.quality.semantic import SemanticValidator

    monkeypatch.setattr(llm_analyzer, "_call_llm", fake_llm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SemanticValidator().validate(_DF, _SCHEMA)


def test_no_api_key_is_skipped_not_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from synthforge.quality.semantic import SemanticValidator

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SemanticValidator().validate(_DF, _SCHEMA)
    assert m.status == "skipped" and m.passed is False
    assert "API key" in m.reason


def test_llm_failure_is_error_not_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise TimeoutError("LLM timed out")

    m = _validate_with(monkeypatch, boom)
    assert m.status == "error" and m.passed is False
    assert "timed out" in m.reason


def _reply(payload: dict[str, Any]) -> Any:
    def fake(prompt: str, system: str, model: str, provider: str, output_type: Any,
             **kw: object) -> Any:
        from synthforge.profiler.llm_analyzer import LLMResult
        return LLMResult(output_type.model_validate(payload), model, 0, 0, 0.0)
    return fake


def test_unusable_reply_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from synthforge.profiler.llm_analyzer import LLMResponseError

    def refused(*a: Any, **k: Any) -> Any:
        raise LLMResponseError("model declined the request")

    m = _validate_with(monkeypatch, refused)
    assert m.status == "error" and m.passed is False


def test_clean_reply_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    m = _validate_with(monkeypatch, _reply({"violations": []}))
    assert m.status == "passed" and m.passed is True and m.sample_size == 4


def test_many_violations_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = {"violations": [
        {"row_index": i, "affected_columns": ["age"], "description": "x", "severity": "high"}
        for i in range(2)
    ]}
    m = _validate_with(monkeypatch, _reply(reply))
    assert m.status == "failed" and m.passed is False
    assert m.violation_rate == pytest.approx(0.5)


def test_legacy_passed_argument_maps_to_status() -> None:
    assert SemanticMetrics(passed=True, sample_size=0).status == "passed"
    assert SemanticMetrics(passed=False).status == "failed"
    assert SemanticMetrics().status == "skipped" and SemanticMetrics().passed is False


# ---------------------------------------------------------------------------
# pass_fail includes the semantic result (review item 12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [("passed", True), ("skipped", True), ("failed", False), ("error", False)],
)
def test_pass_fail_includes_semantic(
    monkeypatch: pytest.MonkeyPatch, status: str, expected: bool
) -> None:
    from types import SimpleNamespace

    from synthforge.quality import semantic
    from synthforge.quality.report import (
        FidelityMetrics,
        PrivacyMetrics,
        QualityScorer,
    )

    fid = FidelityMetrics(per_column=[], correlation_delta_mean=0.0, overall_score=0.9,
                          passed=True)
    priv = PrivacyMetrics(dcr_p5=0.2, dcr_mean=0.5, dcr_passed=True, detection_auc=0.5,
                          detection_passed=True, sample_size_used=4, overall_score=0.9,
                          passed=True)
    monkeypatch.setattr(semantic.SemanticValidator, "__init__", lambda self: None)
    monkeypatch.setattr(semantic.SemanticValidator, "validate",
                        lambda self, synth, schema: SemanticMetrics(status=status))
    scorer = QualityScorer(
        fidelity_scorer=SimpleNamespace(score=lambda *a, **k: fid),  # type: ignore[arg-type]
        privacy_scorer=SimpleNamespace(score=lambda *a, **k: priv),  # type: ignore[arg-type]
    )
    report = scorer.score(_DF, _DF, schema=_SCHEMA)
    assert report.semantic.status == status
    assert report.pass_fail is expected
