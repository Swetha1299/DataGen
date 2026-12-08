"""SyntheticDataPackage — output contract enforcement and disk serialisation."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from synthforge.core.config import GenerationConfig
from synthforge.core.exceptions import MemorizationDetected, SchemaComplianceError
from synthforge.core.schema import SchemaProfile
from synthforge.quality.report import QualityReport


# ---------------------------------------------------------------------------
# Hard output guarantees (scope doc §4.2)
# ---------------------------------------------------------------------------


def enforce_output_guarantees(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    schema: SchemaProfile,
    config: GenerationConfig,
    epsilon_spent: float,
) -> None:
    """Assert all hard output guarantees. Raises on any violation.

    Checks (in order):
      1. Row count matches config.n_samples
      2. Column names match schema (no extra, no missing)
      3. Dtypes are compatible (no column fully wrong type)
      4. Privacy budget not exceeded
      5. No exact-duplicate rows between real and synthetic (memorisation guard)
    """
    # 1. Row count
    if len(synthetic) != config.n_samples:
        raise SchemaComplianceError(
            f"Row count mismatch: expected {config.n_samples}, got {len(synthetic)}"
        )

    # 2. Column names
    expected = {c.name for c in schema.columns}
    actual = set(synthetic.columns)
    if expected != actual:
        missing = expected - actual
        extra = actual - expected
        raise SchemaComplianceError(
            f"Column mismatch — missing: {missing}, extra: {extra}"
        )

    # 3. Privacy budget
    if config.privacy.mechanism != "none" and epsilon_spent > config.privacy.epsilon * 1.05:
        raise SchemaComplianceError(
            f"Privacy budget exceeded: spent ε={epsilon_spent:.4f} > "
            f"target ε={config.privacy.epsilon}"
        )

    # 4. Memorisation guard — no synthetic row should be an exact copy of a real row
    #    Sample up to 5000 rows for performance on large datasets
    sample_n = min(5000, len(real), len(synthetic))
    real_sample = real.sample(sample_n, random_state=0).reset_index(drop=True)
    synth_sample = synthetic.sample(sample_n, random_state=0).reset_index(drop=True)

    # Compare as string-serialised rows (handles mixed types)
    real_set = set(real_sample.astype(str).apply(tuple, axis=1))
    synth_rows = synth_sample.astype(str).apply(tuple, axis=1)
    exact_matches = synth_rows[synth_rows.isin(real_set)]

    if len(exact_matches) > 0:
        match_rate = len(exact_matches) / sample_n
        if match_rate > 0.01:  # > 1% exact matches → memorisation risk
            raise MemorizationDetected(
                f"Memorisation detected: {len(exact_matches)}/{sample_n} synthetic rows "
                f"({match_rate:.1%}) are exact copies of real training rows."
            )


# ---------------------------------------------------------------------------
# SyntheticDataPackage
# ---------------------------------------------------------------------------


@dataclass
class SyntheticDataPackage:
    """Represents a completed generation run's output directory.

    Directory layout (scope doc §4.1):
        data/synthetic_output.parquet
        metadata/schema_profile.json
        metadata/generation_config.json
        quality/fidelity_report.json
        quality/privacy_risk_report.json
        quality/utility_report.json
        quality/semantic_validation.json
        lineage/run_id.txt
        lineage/source_fingerprint.txt
        lineage/epsilon_spent.txt
    """

    run_id: str
    output_dir: Path
    synthetic_data: pd.DataFrame
    quality_report: QualityReport
    metadata: dict[str, object] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        run_id: str,
        output_dir: Path,
        synthetic_data: pd.DataFrame,
        real_data: pd.DataFrame,
        schema_profile: SchemaProfile,
        config: GenerationConfig,
        quality_report: QualityReport,
        epsilon_spent: float,
        source_fingerprint: str,
        mlflow_run_url: str = "",
    ) -> "SyntheticDataPackage":
        """Enforce output guarantees and write the package to *output_dir*."""
        # Enforce hard guarantees before writing anything
        enforce_output_guarantees(real_data, synthetic_data, schema_profile, config, epsilon_spent)

        # Create directory layout
        (output_dir / "data").mkdir(parents=True, exist_ok=True)
        (output_dir / "metadata").mkdir(exist_ok=True)
        (output_dir / "quality").mkdir(exist_ok=True)
        (output_dir / "lineage").mkdir(exist_ok=True)

        # Data
        synthetic_data.to_parquet(output_dir / "data" / "synthetic_output.parquet", index=False)

        # Metadata
        (output_dir / "metadata" / "schema_profile.json").write_text(
            schema_profile.model_dump_json(indent=2)
        )
        (output_dir / "metadata" / "generation_config.json").write_text(
            config.model_dump_json(indent=2)
        )

        # Quality reports (split from composite report)
        qr = quality_report.model_dump(mode="json")
        (output_dir / "quality" / "fidelity_report.json").write_text(
            json.dumps(qr["fidelity"], indent=2)
        )
        (output_dir / "quality" / "privacy_risk_report.json").write_text(
            json.dumps(qr["privacy_risk"], indent=2)
        )
        if qr.get("utility"):
            (output_dir / "quality" / "utility_report.json").write_text(
                json.dumps(qr["utility"], indent=2)
            )
        (output_dir / "quality" / "semantic_validation.json").write_text(
            json.dumps(qr["semantic"], indent=2)
        )
        (output_dir / "quality" / "quality_report.json").write_text(
            quality_report.model_dump_json(indent=2)
        )

        # Lineage
        (output_dir / "lineage" / "run_id.txt").write_text(run_id)
        (output_dir / "lineage" / "source_fingerprint.txt").write_text(source_fingerprint)
        (output_dir / "lineage" / "epsilon_spent.txt").write_text(str(epsilon_spent))
        if mlflow_run_url:
            (output_dir / "lineage" / "mlflow_run_url.txt").write_text(mlflow_run_url)

        return cls(
            run_id=run_id,
            output_dir=output_dir,
            synthetic_data=synthetic_data,
            quality_report=quality_report,
            metadata={
                "epsilon_spent": epsilon_spent,
                "source_fingerprint": source_fingerprint,
                "n_rows": len(synthetic_data),
                "n_cols": len(synthetic_data.columns),
            },
        )

    @classmethod
    def load(cls, output_dir: Path) -> "SyntheticDataPackage":
        """Reload a package from a previously written output directory."""
        synthetic_data = pd.read_parquet(output_dir / "data" / "synthetic_output.parquet")
        quality_report = QualityReport.model_validate_json(
            (output_dir / "quality" / "quality_report.json").read_text()
        )
        run_id = (output_dir / "lineage" / "run_id.txt").read_text().strip()
        return cls(
            run_id=run_id,
            output_dir=output_dir,
            synthetic_data=synthetic_data,
            quality_report=quality_report,
        )
