"""End-to-end CLI test on a tiny dataset (review item 22).

Runs the real `profile`, `generate` and `evaluate` commands in a subprocess,
with DP-SGD on, no LLM and nothing faked, and checks what lands on disk.
Needs the synthforge.output package; skipped until it is in the repository.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip(
    "synthforge.output.package", reason="synthforge.output is not in the repository yet"
)

from synthforge.core.schema import SchemaProfile  # noqa: E402
from synthforge.quality.report import QualityReport  # noqa: E402

EPSILON = 5.0


def _cli(*args: str, cwd: Path) -> str:
    env = {k: v for k, v in os.environ.items()
           if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
    proc = subprocess.run(
        [sys.executable, "-m", "synthforge.cli", *args],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, f"synthforge {args[0]} failed:\n{proc.stdout}\n{proc.stderr}"
    return proc.stdout


@pytest.fixture
def tiny_data(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "age": rng.integers(18, 80, n).astype("int64"),
        "income": rng.lognormal(10.5, 0.4, n),
        "region": rng.choice(["north", "south", "east", "west"], n),
        "is_member": rng.random(n) < 0.3,
        "signup": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), "D"),
    })
    path = tmp_path / "data.parquet"
    df.to_parquet(path)
    return path


def test_profile_generate_evaluate(tmp_path: Path, tiny_data: Path) -> None:
    real = pd.read_parquet(tiny_data)

    # profile
    schema_path = tmp_path / "schema.json"
    _cli("profile", str(tiny_data), "--output", str(schema_path), "--no-llm", cwd=tmp_path)
    schema = SchemaProfile.model_validate_json(schema_path.read_text())
    assert [c.name for c in schema.columns] == list(real.columns)

    # generate, with DP-SGD
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "generator: tvae\nn_samples: 150\nseed: 7\nepochs: 2\nbatch_size: 50\n"
        f"privacy:\n  mechanism: dp_sgd\n  epsilon: {EPSILON}\n"
    )
    out_dir = tmp_path / "out"
    stdout = _cli("generate", str(cfg), "--data", str(tiny_data),
                  "--output-dir", str(out_dir), "--no-llm", cwd=tmp_path)
    assert "Rows generated:    150" in stdout
    assert "Semantic check:    skipped (LLM use disabled)" in stdout
    m = re.search(r"Epsilon spent:\s+([0-9.]+)", stdout)
    assert m and 0.0 < float(m.group(1)) <= EPSILON

    synth_path = out_dir / "data" / "synthetic_output.parquet"
    synth = pd.read_parquet(synth_path)
    assert len(synth) == 150
    assert list(synth.columns) == list(real.columns)
    assert not (tmp_path / ".synthforge_cache.db").exists()  # --no-llm: no cache either

    # evaluate the generated file against the real one
    q_dir = tmp_path / "quality"
    _cli("evaluate", "--real", str(tiny_data), "--synthetic", str(synth_path),
         "--output-dir", str(q_dir), cwd=tmp_path)
    report = QualityReport.model_validate_json((q_dir / "quality_report.json").read_text())
    assert 0.0 <= report.overall_score <= 1.0
    assert report.privacy_risk.sample_size_used > 0
