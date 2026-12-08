"""CLI entry point — three commands: profile, generate, evaluate."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from synthforge.quality.report import SemanticMetrics

app = typer.Typer(
    name="synthforge",
    help="SynthForge: synthetic tabular data with differential privacy.",
    add_completion=False,
)


@app.command()
def profile(
    data: Path = typer.Argument(..., help="Path to input parquet file"),
    output: Path = typer.Option(
        Path("schema_profile.json"), "--output", "-o", help="Output path for schema profile"
    ),
    no_llm: bool = typer.Option(False, "--no-llm", help="Skip LLM enrichment (stats only)"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Skip LLM cache lookup"),
    llm_provider: str = typer.Option("auto", "--provider", help="LLM provider: anthropic|openai|auto"),  # noqa: E501
) -> None:
    """Run schema analysis (statistical + LLM) and save the profile."""
    import pandas as pd

    from synthforge.profiler.cache import SchemaCache
    from synthforge.profiler.llm_analyzer import LLMAnalyzer
    from synthforge.profiler.statistical import StatisticalProfiler

    typer.echo(f"Loading data from {data}...")
    df = pd.read_parquet(data)
    typer.echo(f"  {len(df):,} rows, {len(df.columns)} columns")

    profiler = StatisticalProfiler()
    fingerprint = profiler.fingerprint(df)
    schema = profiler.profile(df)
    typer.echo(f"  Fingerprint: {fingerprint[:16]}...")

    if not no_llm:
        cache = None if no_cache else SchemaCache()
        analyzer = LLMAnalyzer(provider=llm_provider, cache=cache)  # type: ignore[arg-type]
        typer.echo("  Running LLM schema analysis...")
        schema = analyzer.analyze(schema, data=df, fingerprint=fingerprint)

    output.write_text(schema.model_dump_json(indent=2))
    typer.echo(f"Schema profile saved to {output}")


@app.command()
def generate(
    config_path: Path = typer.Argument(..., metavar="CONFIG", help="Path to GenerationConfig YAML"),
    data: Path = typer.Option(..., "--data", "-d", help="Path to real data parquet file"),
    output_dir: Path = typer.Option(
        Path("./output"), "--output-dir", "-o", help="Output directory for the package"
    ),
    real_test: Path | None = typer.Option(None, "--test", help="Held-out real test parquet"),
    target_column: str | None = typer.Option(None, "--target", help="Target column for TSTR"),
    log_mlflow: bool = typer.Option(False, "--mlflow", help="Log to MLflow"),
    no_llm: bool = typer.Option(
        False, "--no-llm", help="Make no LLM calls (no schema enrichment, no semantic check)"
    ),
    llm_provider: str = typer.Option("auto", "--provider", help="anthropic|openai|auto"),
) -> None:
    """Run the full pipeline: profile → generate → quality score → package."""
    import pandas as pd

    from synthforge.core.config import GenerationConfig
    from synthforge.pipeline.runner import PipelineRunner

    typer.echo(f"Loading config from {config_path}...")
    cfg = GenerationConfig.from_yaml(config_path)

    typer.echo(f"Loading data from {data}...")
    df = pd.read_parquet(data)
    typer.echo(f"  {len(df):,} rows, {len(df.columns)} columns")

    test_df: pd.DataFrame | None = None
    if real_test is not None:
        test_df = pd.read_parquet(real_test)
        typer.echo(f"  Test set: {len(test_df):,} rows")

    runner = PipelineRunner(
        log_to_mlflow=log_mlflow, llm_provider=llm_provider, use_llm=not no_llm
    )

    typer.echo("Running pipeline...")
    package = runner.run(
        data=df,
        config=cfg,
        output_dir=output_dir,
        real_test=test_df,
        target_column=target_column,
    )

    qr = package.quality_report
    typer.echo(f"\nDone — run_id: {package.run_id[:8]}...")
    typer.echo(f"  Output dir:        {output_dir}")
    typer.echo(f"  Rows generated:    {len(package.synthetic_data):,}")
    status = "PASS" if qr.pass_fail else "FAIL"
    typer.echo(f"  Overall quality:   {qr.overall_score:.3f} ({status})")
    typer.echo(f"  Fidelity:          {qr.fidelity.overall_score:.3f}")
    det = qr.privacy_risk.detection_auc
    typer.echo(
        f"  Privacy:           {qr.privacy_risk.overall_score:.3f} (detection AUC {det:.3f})"
    )
    if qr.utility:
        typer.echo(f"  Utility ratio:     {qr.utility.ratio:.3f}")
    typer.echo(f"  Semantic check:    {_semantic_line(qr.semantic)}")
    meta = package.metadata
    typer.echo(f"  Epsilon spent:     {meta.get('epsilon_spent', 'N/A')}")


@app.command()
def evaluate(
    real: Path = typer.Option(..., "--real", "-r", help="Path to real data parquet"),
    synthetic: Path = typer.Option(..., "--synthetic", "-s", help="Path to synthetic parquet"),
    output_dir: Path = typer.Option(Path("./quality"), "--output-dir", "-o", help="Output dir"),
    target_column: str | None = typer.Option(None, "--target", help="Target column for TSTR"),
    real_test: Path | None = typer.Option(None, "--test", help="Held-out real test parquet"),
) -> None:
    """Run quality scoring on existing real and synthetic data."""
    import pandas as pd

    from synthforge.quality.report import QualityScorer

    typer.echo(f"Loading real data from {real}...")
    real_df = pd.read_parquet(real)
    typer.echo(f"Loading synthetic data from {synthetic}...")
    synth_df = pd.read_parquet(synthetic)

    test_df: pd.DataFrame | None = None
    if real_test is not None:
        test_df = pd.read_parquet(real_test)

    output_dir.mkdir(parents=True, exist_ok=True)

    typer.echo("Running quality scoring...")
    scorer = QualityScorer()
    report = scorer.score(
        real_train=real_df,
        synthetic=synth_df,
        real_test=test_df,
        target_column=target_column,
        output_dir=output_dir / "artifacts",
    )

    report_path = output_dir / "quality_report.json"
    report_path.write_text(report.model_dump_json(indent=2))

    typer.echo(f"\nQuality report saved to {report_path}")
    status = "PASS" if report.pass_fail else "FAIL"
    typer.echo(f"  Overall:   {report.overall_score:.3f} ({status})")
    typer.echo(f"  Fidelity:  {report.fidelity.overall_score:.3f}")
    typer.echo(f"  Privacy:   {report.privacy_risk.overall_score:.3f}")
    if report.utility:
        typer.echo(f"  Utility:   {report.utility.ratio:.3f}")
    typer.echo(f"  Semantic:  {_semantic_line(report.semantic)}")


def _semantic_line(sem: SemanticMetrics) -> str:
    if sem.status in ("passed", "failed"):
        return f"{sem.status} ({sem.violation_rate:.1%} of {sem.sample_size} rows flagged)"
    return f"{sem.status} ({sem.reason})" if sem.reason else sem.status


if __name__ == "__main__":
    app()
