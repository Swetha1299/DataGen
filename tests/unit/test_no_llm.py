"""--no-llm / use_llm=False must make no LLM calls anywhere in the pipeline.

These tests set a fake API key (so the code would normally try the LLM) and
replace every LLM entry point with a function that fails the test if called.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from synthforge.profiler.statistical import StatisticalProfiler


def _llm_forbidden(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("An LLM call was made although LLM use was disabled")


@pytest.fixture
def no_llm_allowed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Fake API key, forbid every LLM call, and run inside an empty directory."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key_for_test")
    from synthforge.profiler import llm_analyzer
    from synthforge.quality import semantic

    monkeypatch.setattr(llm_analyzer, "_call_llm", _llm_forbidden)
    monkeypatch.setattr(llm_analyzer.LLMAnalyzer, "analyze", _llm_forbidden)
    monkeypatch.setattr(semantic.SemanticValidator, "validate", _llm_forbidden)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def fake_output_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-in for synthforge.output.package so the runner can be imported.

    Only the runner's use of the LLM is under test here, not packaging.
    """

    class _FakePackage:
        @classmethod
        def build(cls, **kw: Any) -> types.SimpleNamespace:
            return types.SimpleNamespace(
                run_id=kw["run_id"],
                synthetic_data=kw["synthetic_data"],
                quality_report=kw["quality_report"],
                metadata={"epsilon_spent": kw["epsilon_spent"]},
            )

    pkg = types.ModuleType("synthforge.output")
    mod = types.ModuleType("synthforge.output.package")
    mod.SyntheticDataPackage = _FakePackage  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "synthforge.output", pkg)
    monkeypatch.setitem(sys.modules, "synthforge.output.package", mod)
    monkeypatch.delitem(sys.modules, "synthforge.pipeline.runner", raising=False)


def _tiny_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age": rng.integers(18, 80, n),
        "income": rng.normal(50_000, 10_000, n),
        "city": rng.choice(["a", "b", "c"], n),
    })


def test_quality_scorer_skips_semantic_when_disabled(no_llm_allowed: Path) -> None:
    from synthforge.quality.report import QualityScorer

    real = _tiny_df()
    synth = _tiny_df().sample(frac=1, random_state=1).reset_index(drop=True)
    schema = StatisticalProfiler().profile(real)

    report = QualityScorer(run_semantic=False).score(real, synth, schema=schema)

    assert report.semantic.sample_size == 0
    assert report.semantic.status == "skipped"


def test_pipeline_runner_use_llm_false_makes_no_llm_calls(
    no_llm_allowed: Path, fake_output_package: None
) -> None:
    from synthforge.core.config import GenerationConfig, PrivacyConfig
    from synthforge.pipeline.runner import PipelineRunner

    cfg = GenerationConfig(
        generator="tvae",
        n_samples=50,
        epochs=1,
        batch_size=40,
        privacy=PrivacyConfig(mechanism="none"),
    )
    package = PipelineRunner(use_llm=False).run(
        data=_tiny_df(), config=cfg, output_dir=no_llm_allowed / "out"
    )

    assert len(package.synthetic_data) == 50
    assert package.quality_report.semantic.sample_size == 0
    assert not (no_llm_allowed / ".synthforge_cache.db").exists()


def test_pipeline_runner_passes_config_seed_to_generator(
    no_llm_allowed: Path, fake_output_package: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synthforge.core.config import GenerationConfig, PrivacyConfig
    from synthforge.generators.tvae import TVAEGenerator
    from synthforge.pipeline import runner as runner_mod

    seen: dict[str, Any] = {}

    class Recording(TVAEGenerator):
        def __init__(self, **kw: Any) -> None:
            seen.update(kw)
            super().__init__(**kw)

    monkeypatch.setattr(runner_mod, "get_generator", lambda name: Recording)
    cfg = GenerationConfig(n_samples=20, epochs=1, batch_size=40, seed=1234,
                           privacy=PrivacyConfig(mechanism="none"))
    runner_mod.PipelineRunner(use_llm=False).run(
        data=_tiny_df(), config=cfg, output_dir=no_llm_allowed / "out"
    )
    assert seen["seed"] == 1234


def test_cli_generate_no_llm_makes_no_llm_calls(
    no_llm_allowed: Path, fake_output_package: None
) -> None:
    from typer.testing import CliRunner

    from synthforge.cli import app

    data_path = no_llm_allowed / "data.parquet"
    _tiny_df().to_parquet(data_path)
    cfg_path = no_llm_allowed / "cfg.yaml"
    cfg_path.write_text(
        "generator: tvae\nn_samples: 50\nepochs: 1\nbatch_size: 40\n"
        "privacy:\n  mechanism: none\n"
    )

    result = CliRunner().invoke(
        app,
        ["generate", str(cfg_path), "--data", str(data_path),
         "--output-dir", str(no_llm_allowed / "out"), "--no-llm"],
    )

    assert result.exit_code == 0, result.output + repr(result.exception)
    assert "Rows generated:    50" in result.output
    assert not (no_llm_allowed / ".synthforge_cache.db").exists()
