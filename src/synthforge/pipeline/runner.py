"""End-to-end pipeline orchestrator — implemented in Phase 4."""

from pathlib import Path

import pandas as pd

from synthforge.core.config import GenerationConfig
from synthforge.output.package import SyntheticDataPackage


class PipelineRunner:
    """Orchestrates the full generation pipeline.

    Stage order (Phase 4):
      1. Assign run_id, start MLflow run
      2. Compute schema fingerprint
      3. StatisticalProfiler.profile(data)
      4. LLMAnalyzer.analyze(profile)        [cache check first]
      5. DPAccountant.validate_budget(config) [raises before touching data]
      6. Preprocessor.fit(data, schema)
      7. Generator.fit(encoded_data, schema, privacy_config)
      8. Serialise generator to disk          [resumability checkpoint]
      9. Generator.sample(n_samples, seed)
     10. Preprocessor.inverse_transform(samples)
     11. enforce_output_guarantees(...)        [hard assertions]
     12. QualityScorer.score(real, synthetic)
     13. SyntheticDataPackage.build(...)
     14. Log artefacts to MLflow, close run
    """

    def run(
        self,
        data: pd.DataFrame,
        config: GenerationConfig,
        output_dir: Path,
        real_test: pd.DataFrame | None = None,
        target_column: str | None = None,
    ) -> SyntheticDataPackage:
        """Execute the full pipeline and return the output package."""
        raise NotImplementedError("PipelineRunner.run() — Phase 4")
