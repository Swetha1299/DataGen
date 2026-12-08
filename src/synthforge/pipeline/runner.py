"""End-to-end pipeline orchestrator."""

from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd

from synthforge.core.config import GenerationConfig
from synthforge.generators.registry import get_generator
from synthforge.output.package import SyntheticDataPackage
from synthforge.profiler.cache import SchemaCache
from synthforge.profiler.llm_analyzer import LLMAnalyzer
from synthforge.profiler.statistical import StatisticalProfiler
from synthforge.quality.report import QualityScorer


class PipelineRunner:
    """Orchestrates the full generation pipeline.

    Stage order:
      1. Assign run_id, optionally start MLflow run
      2. StatisticalProfiler.profile(data)   → base SchemaProfile
      3. LLMAnalyzer.analyze(profile, data)  → enriched SchemaProfile (cached)
      4. Generator.fit(data, schema, privacy)  [includes DP budget validation]
      5. Generator.sample(n_samples, seed)
      6. QualityScorer.score(real, synthetic)
      7. SyntheticDataPackage.build(...)      [enforces output guarantees]
      8. Log artefacts to MLflow (if enabled)

    Parameters
    ----------
    schema_cache_path:  Path for the SQLite LLM-result cache (default: .synthforge_cache.db).
    log_to_mlflow:      Whether to log metrics to MLflow.
    llm_provider:       'anthropic', 'openai', or 'auto'.
    use_llm:            If False, make no LLM calls at all: skip LLM schema
                        enrichment and the semantic validator, and do not
                        create the schema cache.
    """

    def __init__(
        self,
        schema_cache_path: Path | None = None,
        log_to_mlflow: bool = False,
        llm_provider: str = "auto",
        use_llm: bool = True,
    ) -> None:
        self._profiler = StatisticalProfiler()
        self._use_llm = use_llm
        self._analyzer: LLMAnalyzer | None = None
        if use_llm:
            cache = SchemaCache(schema_cache_path)
            self._analyzer = LLMAnalyzer(provider=llm_provider, cache=cache)  # type: ignore[arg-type]
        self._log_mlflow = log_to_mlflow

    def run(
        self,
        data: pd.DataFrame,
        config: GenerationConfig,
        output_dir: Path,
        real_test: pd.DataFrame | None = None,
        target_column: str | None = None,
    ) -> SyntheticDataPackage:
        """Execute the full pipeline and return the output package."""
        run_id = str(uuid.uuid4())
        mlflow_run_url = ""

        mlflow_run = self._start_mlflow(run_id, config) if self._log_mlflow else None

        try:
            # --- Schema profiling ---
            fingerprint = self._profiler.fingerprint(data)
            schema = self._profiler.profile(data)

            if config.schema_profile is not None:
                schema = config.schema_profile
            elif self._analyzer is not None:
                schema = self._analyzer.analyze(schema, data=data, fingerprint=fingerprint)

            # --- Fit + sample ---
            generator_cls = get_generator(config.generator)
            generator = generator_cls(  # type: ignore[call-arg]
                epochs=config.epochs,
                batch_size=config.batch_size,
                seed=config.seed,
            )
            generator.fit(data, schema, config.privacy)

            epsilon_spent = float(getattr(generator, "epsilon_spent", None) or 0.0)
            synthetic = generator.sample(config.n_samples, seed=config.seed)

            # --- Quality scoring ---
            scorer = QualityScorer(
                log_to_mlflow=self._log_mlflow, run_semantic=self._use_llm
            )
            quality_report = scorer.score(
                real_train=data,
                synthetic=synthetic,
                real_test=real_test,
                target_column=target_column,
                schema=schema,
                output_dir=output_dir / "quality_artifacts",
            )

            # --- Package (enforces hard guarantees before writing) ---
            if mlflow_run is not None:
                try:
                    import mlflow
                    run_info = getattr(mlflow_run, "info", None)
                    run_id_str = getattr(run_info, "run_id", "") if run_info else ""
                    mlflow_run_url = mlflow.get_tracking_uri() + f"/#/runs/{run_id_str}"
                except Exception:
                    pass

            package = SyntheticDataPackage.build(
                run_id=run_id,
                output_dir=output_dir,
                synthetic_data=synthetic,
                real_data=data,
                schema_profile=schema,
                config=config,
                quality_report=quality_report,
                epsilon_spent=epsilon_spent,
                source_fingerprint=fingerprint,
                mlflow_run_url=mlflow_run_url,
            )

            if mlflow_run is not None:
                self._log_mlflow_artifacts(output_dir)

            return package

        finally:
            if mlflow_run is not None:
                try:
                    import mlflow
                    mlflow.end_run()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # MLflow helpers
    # ------------------------------------------------------------------

    def _start_mlflow(self, run_id: str, config: GenerationConfig) -> object | None:
        try:
            import mlflow
            # Typed as object: mlflow is untyped (Any) when the tracking extra is absent.
            run: object = mlflow.start_run(run_name=f"synthforge-{run_id[:8]}")
            mlflow.log_params({
                "generator": config.generator,
                "n_samples": config.n_samples,
                "privacy_mechanism": config.privacy.mechanism,
                "epsilon": config.privacy.epsilon,
                "seed": config.seed,
            })
            return run
        except Exception:
            return None

    def _log_mlflow_artifacts(self, output_dir: Path) -> None:
        try:
            import mlflow
            for subdir in ("data", "metadata", "quality", "lineage"):
                d = output_dir / subdir
                if d.exists():
                    mlflow.log_artifacts(str(d), artifact_path=subdir)
        except Exception:
            pass
