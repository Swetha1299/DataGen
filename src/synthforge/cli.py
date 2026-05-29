"""CLI entry point — three commands: profile, generate, evaluate.

Full implementation in Phase 4. Commands are registered now so the
package is importable and the entry point is wired up.
"""

from pathlib import Path

import typer

app = typer.Typer(
    name="synthforge",
    help="SynthForge: synthetic tabular data with differential privacy.",
    add_completion=False,
)


@app.command()
def profile(
    data: Path = typer.Argument(..., help="Path to input parquet file"),
    output: Path = typer.Option(Path("schema_profile.json"), help="Output path for schema profile"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Skip LLM cache lookup"),
) -> None:
    """Run schema analysis (statistical + LLM) and save the profile."""
    raise NotImplementedError("profile command — Phase 4")


@app.command()
def generate(
    config: Path = typer.Argument(..., help="Path to GenerationConfig YAML"),
    data: Path = typer.Option(..., help="Path to real data parquet file"),
    output_dir: Path = typer.Option(Path("./output"), help="Output directory for the package"),
    real_test: Path | None = typer.Option(None, help="Optional held-out real test set for TSTR"),
    target_column: str | None = typer.Option(None, help="Target column name for TSTR scoring"),
) -> None:
    """Run the full generation pipeline: profile → generate → quality score → package."""
    raise NotImplementedError("generate command — Phase 4")


@app.command()
def evaluate(
    real: Path = typer.Option(..., help="Path to real data parquet file"),
    synthetic: Path = typer.Option(..., help="Path to synthetic data parquet file"),
    schema_profile: Path | None = typer.Option(None, help="Optional pre-computed schema profile"),
    output_dir: Path = typer.Option(Path("./quality"), help="Output directory for quality reports"),
) -> None:
    """Run quality scoring on existing real and synthetic data."""
    raise NotImplementedError("evaluate command — Phase 4")


if __name__ == "__main__":
    app()
