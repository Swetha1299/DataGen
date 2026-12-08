"""The PII eval harness scores correctly (review item 16). No API calls."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_RUN = Path(__file__).parents[2] / "evals" / "schema_pii" / "run.py"


@pytest.fixture(scope="module")
def ev() -> ModuleType:
    spec = importlib.util.spec_from_file_location("schema_pii_run", _RUN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up while it loads
    spec.loader.exec_module(mod)
    return mod


def test_dataset_is_well_formed(ev: ModuleType) -> None:
    tables = ev.load_dataset()
    cols = [c for t in tables for c in t["columns"]]
    assert 20 <= len(cols) <= 30
    labels = {"none", "direct_identifier", "quasi_identifier", "sensitive_attribute"}
    assert all(c["label"] in labels for c in cols)
    assert {c["label"] for c in cols} == labels
    for t in tables:
        names = [c["name"] for c in t["columns"]]
        assert len(names) == len(set(names))


def test_perfect_predictions_score_one(ev: ModuleType) -> None:
    score = ev.Score(model="oracle")
    for t in ev.load_dataset():
        preds = {c["name"]: ev.Prediction(c["label"] != "none",
                                          None if c["label"] == "none" else c["label"])
                 for c in t["columns"]}
        ev.score_table(score, t, preds)
    assert (score.precision, score.recall, score.direct_recall, score.type_accuracy) == (1, 1, 1, 1)
    assert score.mistakes == []


def test_scoring_counts_each_kind_of_mistake(ev: ModuleType) -> None:
    table = {"name": "t", "columns": [
        {"name": "email", "label": "direct_identifier"},
        {"name": "zip", "label": "quasi_identifier"},
        {"name": "eth", "label": "sensitive_attribute", "also_accept": ["quasi_identifier"]},
        {"name": "amount", "label": "none"},
        {"name": "ssn", "label": "direct_identifier"},
    ]}
    preds = {
        "email": ev.Prediction(True, "quasi_identifier"),   # PII, wrong type
        "eth": ev.Prediction(True, "quasi_identifier"),     # accepted alternative
        "amount": ev.Prediction(True, "sensitive_attribute"),  # false positive
        "ssn": ev.Prediction(True, "direct_identifier"),
        # zip omitted -> miss
    }
    s = ev.Score(model="m")
    ev.score_table(s, table, preds)
    assert (s.tp, s.fp, s.fn) == (3, 1, 1)
    assert s.precision == pytest.approx(0.75) and s.recall == pytest.approx(0.75)
    assert s.direct_recall == pytest.approx(0.5)
    assert s.type_accuracy == pytest.approx(2 / 3)
    assert len(s.mistakes) == 3


def test_harness_uses_analyzer_prompt_and_skips_missing_keys(
    ev: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from synthforge.profiler import llm_analyzer

    prompts: list[str] = []

    def fake(prompt: str, system: str, model: str, provider: str, output_type: Any,
             **kw: Any) -> Any:
        prompts.append(prompt)
        assert kw["purpose"] == "pii_eval" and provider == "anthropic"
        cols = [{"name": n, "is_pii": True, "pii_type": "direct_identifier"}
                for n in ("customer_id", "email", "ssn")]
        return llm_analyzer.LLMResult(output_type.model_validate({"columns": cols}),
                                      model, 10, 5, 0.001)

    monkeypatch.setattr(llm_analyzer, "_call_llm", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key_for_test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert ev.main(["--models", "claude-haiku-4-5,gpt-4o"]) == 0
    out, err = capsys.readouterr()
    assert "skip gpt-4o" in err
    assert "| claude-haiku-4-5 |" in out
    assert len(prompts) == len(ev.load_dataset())
    assert "unique=5000" in prompts[0] and "customer_id" in prompts[0]
