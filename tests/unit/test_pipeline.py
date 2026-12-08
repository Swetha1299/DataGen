"""Tests for Phase 4: output package, guarantee enforcement, pipeline runner, CLI."""

from __future__ import annotations

from datetime import UTC
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from synthforge.cli import app
from synthforge.core.config import GenerationConfig, PrivacyConfig
from synthforge.core.exceptions import MemorizationDetected, SchemaComplianceError
from synthforge.core.schema import ColumnProfile, SchemaProfile
from synthforge.output.package import SyntheticDataPackage, enforce_output_guarantees

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _real_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "age": rng.integers(18, 70, n).astype(float),
        "income": rng.lognormal(10, 1, n),
        "region": rng.choice(["north", "south", "east"], n),
        "label": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
    })


def _schema(df: pd.DataFrame) -> SchemaProfile:
    type_map = {"age": "continuous", "income": "continuous",
                "region": "categorical", "label": "categorical"}
    return SchemaProfile(
        columns=[
            ColumnProfile(name=c, dtype=type_map[c], nullable=False)  # type: ignore[arg-type]
            for c in df.columns
        ],
        row_count=len(df),
    )


def _config(n: int = 50) -> GenerationConfig:
    return GenerationConfig(
        n_samples=n,
        privacy=PrivacyConfig(mechanism="none"),
    )


# ---------------------------------------------------------------------------
# enforce_output_guarantees
# ---------------------------------------------------------------------------


def test_guarantee_passes_for_valid_output() -> None:
    real = _real_df()
    synth = _real_df(50)
    cfg = _config(50)
    schema = _schema(real)
    enforce_output_guarantees(real, synth, schema, cfg, epsilon_spent=0.0)


def test_guarantee_fails_wrong_row_count() -> None:
    real = _real_df()
    synth = _real_df(30)  # 30 rows but config wants 50
    cfg = _config(50)
    schema = _schema(real)
    with pytest.raises(SchemaComplianceError, match="Row count mismatch"):
        enforce_output_guarantees(real, synth, schema, cfg, epsilon_spent=0.0)


def test_guarantee_fails_missing_column() -> None:
    real = _real_df()
    synth = _real_df(50).drop(columns=["label"])
    cfg = _config(50)
    schema = _schema(real)
    with pytest.raises(SchemaComplianceError, match="Column mismatch"):
        enforce_output_guarantees(real, synth, schema, cfg, epsilon_spent=0.0)


def test_guarantee_fails_budget_exceeded() -> None:
    real = _real_df()
    cfg = GenerationConfig(
        n_samples=50,
        privacy=PrivacyConfig(mechanism="dp_sgd", epsilon=1.0),
    )
    schema = _schema(real)
    synth = _real_df(50)
    with pytest.raises(SchemaComplianceError, match="Privacy budget exceeded"):
        enforce_output_guarantees(real, synth, schema, cfg, epsilon_spent=5.0)


def test_guarantee_fails_memorisation() -> None:
    real = _real_df(200)
    cfg = _config(200)
    schema = _schema(real)
    # Synthetic == real → memorisation
    with pytest.raises(MemorizationDetected):
        enforce_output_guarantees(real, real.copy(), schema, cfg, epsilon_spent=0.0)


# ---------------------------------------------------------------------------
# SyntheticDataPackage.build
# ---------------------------------------------------------------------------


def test_package_writes_expected_files(tmp_path: Path) -> None:
    from datetime import datetime

    from synthforge.quality.report import (
        ColumnFidelityScore,
        FidelityMetrics,
        PrivacyMetrics,
        QualityReport,
        SemanticMetrics,
    )

    real = _real_df()
    synth = _real_df(50)
    cfg = _config(50)
    schema = _schema(real)

    fidelity = FidelityMetrics(
        per_column=[ColumnFidelityScore(column="age", dtype="float64", score=0.9)],
        correlation_delta_mean=0.05,
        overall_score=0.9,
        passed=True,
    )
    privacy = PrivacyMetrics(
        dcr_p5=0.2, dcr_mean=0.5, dcr_passed=True,
        detection_auc=0.52, detection_passed=True,
        sample_size_used=50, overall_score=0.8, passed=True,
    )
    qr = QualityReport(
        run_id="test-run",
        timestamp=datetime.now(UTC),
        fidelity=fidelity,
        privacy_risk=privacy,
        semantic=SemanticMetrics(passed=True, sample_size=0),
        overall_score=0.85,
        pass_fail=True,
    )

    pkg = SyntheticDataPackage.build(
        run_id="test-run",
        output_dir=tmp_path,
        synthetic_data=synth,
        real_data=real,
        schema_profile=schema,
        config=cfg,
        quality_report=qr,
        epsilon_spent=0.0,
        source_fingerprint="abc123",
    )

    assert (tmp_path / "data" / "synthetic_output.parquet").exists()
    assert (tmp_path / "metadata" / "schema_profile.json").exists()
    assert (tmp_path / "metadata" / "generation_config.json").exists()
    assert (tmp_path / "quality" / "fidelity_report.json").exists()
    assert (tmp_path / "quality" / "privacy_risk_report.json").exists()
    assert (tmp_path / "quality" / "quality_report.json").exists()
    assert (tmp_path / "lineage" / "run_id.txt").exists()
    assert (tmp_path / "lineage" / "source_fingerprint.txt").read_text() == "abc123"
    assert pkg.run_id == "test-run"


def test_package_load_roundtrip(tmp_path: Path) -> None:
    from datetime import datetime

    from synthforge.quality.report import (
        ColumnFidelityScore,
        FidelityMetrics,
        PrivacyMetrics,
        QualityReport,
        SemanticMetrics,
    )

    real = _real_df()
    synth = _real_df(50)
    cfg = _config(50)
    schema = _schema(real)
    fidelity = FidelityMetrics(
        per_column=[ColumnFidelityScore(column="age", dtype="float64", score=0.9)],
        correlation_delta_mean=0.0, overall_score=0.9, passed=True,
    )
    privacy = PrivacyMetrics(
        dcr_p5=0.2, dcr_mean=0.5, dcr_passed=True,
        detection_auc=0.52, detection_passed=True,
        sample_size_used=50, overall_score=0.8, passed=True,
    )
    qr = QualityReport(
        run_id="r1", timestamp=datetime.now(UTC),
        fidelity=fidelity, privacy_risk=privacy,
        semantic=SemanticMetrics(passed=True, sample_size=0),
        overall_score=0.85, pass_fail=True,
    )
    SyntheticDataPackage.build(
        run_id="r1", output_dir=tmp_path,
        synthetic_data=synth, real_data=real,
        schema_profile=schema, config=cfg, quality_report=qr,
        epsilon_spent=0.0, source_fingerprint="fp1",
    )
    loaded = SyntheticDataPackage.load(tmp_path)
    assert loaded.run_id == "r1"
    assert len(loaded.synthetic_data) == 50


# ---------------------------------------------------------------------------
# PipelineRunner (smoke test with no-DP, small data)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_pipeline_runner_end_to_end(tmp_path: Path) -> None:
    from synthforge.pipeline.runner import PipelineRunner

    real = _real_df(100)
    cfg = GenerationConfig(
        n_samples=20,
        privacy=PrivacyConfig(mechanism="none"),
        generator="tvae",
        epochs=5,
        batch_size=25,
    )
    runner = PipelineRunner()
    pkg = runner.run(
        data=real,
        config=cfg,
        output_dir=tmp_path / "run",
    )
    assert len(pkg.synthetic_data) == 20
    assert set(pkg.synthetic_data.columns) == set(real.columns)
    assert (tmp_path / "run" / "data" / "synthetic_output.parquet").exists()


# ---------------------------------------------------------------------------
# CLI tests (fast — no actual model training)
# ---------------------------------------------------------------------------


cli = CliRunner()


def test_cli_profile_command(tmp_path: Path) -> None:
    real = _real_df(100)
    data_path = tmp_path / "data.parquet"
    real.to_parquet(data_path)
    out = tmp_path / "profile.json"

    result = cli.invoke(app, [
        "profile", str(data_path),
        "--output", str(out),
        "--no-llm",
    ])
    assert result.exit_code == 0, result.output
    assert out.exists()

    import json
    profile = json.loads(out.read_text())
    assert "columns" in profile
    assert len(profile["columns"]) == 4


def test_cli_evaluate_command(tmp_path: Path) -> None:
    real = _real_df(100)
    synth = _real_df(50)
    real_path = tmp_path / "real.parquet"
    synth_path = tmp_path / "synth.parquet"
    real.to_parquet(real_path)
    synth.to_parquet(synth_path)
    out_dir = tmp_path / "quality"

    result = cli.invoke(app, [
        "evaluate",
        "--real", str(real_path),
        "--synthetic", str(synth_path),
        "--output-dir", str(out_dir),
    ])
    assert result.exit_code == 0, result.output
    assert (out_dir / "quality_report.json").exists()


def test_cli_generate_command(tmp_path: Path) -> None:
    real = _real_df(100)
    data_path = tmp_path / "data.parquet"
    real.to_parquet(data_path)

    cfg = GenerationConfig(
        n_samples=20,
        privacy=PrivacyConfig(mechanism="none"),
        generator="tvae",
        epochs=5,
        batch_size=25,
    )
    cfg_path = tmp_path / "config.yaml"
    cfg.to_yaml(cfg_path)

    out_dir = tmp_path / "output"
    result = cli.invoke(app, [
        "generate", str(cfg_path),
        "--data", str(data_path),
        "--output-dir", str(out_dir),
        "--no-llm",
    ])
    assert result.exit_code == 0, result.output
    assert (out_dir / "data" / "synthetic_output.parquet").exists()
