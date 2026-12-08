# SynthForge

> Production-quality synthetic tabular data generation with formal differential privacy guarantees.

SynthForge trains a Tabular VAE (TVAE) on your real data and generates statistically faithful synthetic rows — with DP-SGD baked in from day one. Every generation run produces a `SyntheticDataPackage`: parquet data plus fidelity, privacy, and utility quality reports.

---

## Features

- **DP-SGD model training** — Opacus with Rényi DP accounting; configurable ε / δ budget, checked before training starts. Covers model training only, not preprocessing: see [Privacy scope](#privacy-scope)
- **LLM-assisted schema analysis** — Anthropic or OpenAI auto-detected from env; the prompt carries only column names, types and counts (no data values); SQLite cache avoids repeat calls
- **Multi-dimensional quality scoring** — Jensen-Shannon fidelity, DCR and a real-vs-synthetic detection AUC for privacy risk, TSTR/TRTR utility, optional LLM semantic validator
- **Hard output guarantees** — row count, column schema, DP budget, and memorisation guard enforced before any bytes are written
- **Single CLI** — `synthforge profile / generate / evaluate`; `--no-llm` makes no LLM calls
- **Strict typing** — mypy strict mode, ruff lint, pytest + hypothesis

---

## Privacy scope

Read this before relying on the reported ε.

- **ε covers model training only.** DP-SGD adds noise to the gradients that train the TVAE. The `epsilon_spent` figure is for that step alone.
- **Preprocessing is not differentially private.** Before training, the preprocessor learns from the raw data without noise:
  - every category of a column with 50 or fewer categories, including one held by a single person;
  - the exact minimum and maximum of integer and date columns;
  - quantile landmarks of numeric columns. With 1,000 rows or fewer, every real value is a landmark.

  These are stored with the model and can appear in the output. A rare category, or one person's exact extreme value, can be reproduced. **The synthetic output as a whole is therefore not (ε, δ)-differentially private.**
- **Only `mechanism: dp_sgd` adds noise.** `pate` is accepted by the config but not implemented: training runs without DP. With `mechanism: none`, `epsilon_spent` is reported as 0.0, which means "no DP", not "no privacy loss".
- **`mia_auc` is not a membership inference attack.** It measures how well a classifier tells real rows from synthetic rows (a detection test). It does not test whether specific training records can be identified.

### Not built yet

- **CTGAN** — `generator: ctgan` is accepted but raises `NotImplementedError`.
- **PII detection** — the LLM schema analysis flags columns as PII, but nothing acts on the flags: flagged columns are generated like any other. The standalone `PIIDetector` is a stub.

---

## Quick install

```bash
# Core + ML stack (PyTorch, Opacus, scikit-learn)
pip install -e ".[ml]"

# Add LLM schema analysis
pip install -e ".[ml,llm]"

# Everything
pip install -e ".[all]"
```

Requires Python ≥ 3.12.

---

## 5-minute quickstart

### 1. Profile your dataset

```bash
synthforge profile data/my_data.parquet --output schema.json
```

Runs statistical analysis + LLM enrichment (set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`). Pass `--no-llm` to skip LLM and use statistical defaults only.

### 2. Generate synthetic data

```bash
synthforge generate config.yaml \
    --data data/my_data.parquet \
    --output-dir ./output
```

`config.yaml` example:

```yaml
generator: tvae
n_samples: 10000
seed: 42
privacy:
  mechanism: dp_sgd
  epsilon: 10.0
  max_grad_norm: 1.0
```

### 3. Evaluate quality

```bash
synthforge evaluate \
    --real data/my_data.parquet \
    --synthetic output/data/synthetic_output.parquet
```

---

## Python API

```python
import pandas as pd
from synthforge.core.config import GenerationConfig, PrivacyConfig
from synthforge.pipeline.runner import PipelineRunner

df = pd.read_parquet("data/my_data.parquet")

config = GenerationConfig(
    generator="tvae",
    n_samples=5000,
    privacy=PrivacyConfig(mechanism="dp_sgd", epsilon=10.0),
)

runner = PipelineRunner()
package = runner.run(data=df, config=config, output_dir="./output")

print(f"Fidelity:  {package.quality_report.fidelity.overall_score:.3f}")
print(f"Detect AUC: {package.quality_report.privacy_risk.mia_auc:.3f}")
print(f"ε spent:   {package.metadata['epsilon_spent']:.4f}")
```

---

## Output package layout

```
output/
├── data/
│   └── synthetic_output.parquet
├── metadata/
│   ├── schema_profile.json
│   └── generation_config.json
├── quality/
│   ├── fidelity_report.json
│   ├── privacy_risk_report.json
│   ├── utility_report.json      # only if --test provided
│   ├── semantic_validation.json
│   └── quality_report.json      # composite
└── lineage/
    ├── run_id.txt
    ├── source_fingerprint.txt
    └── epsilon_spent.txt
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    PipelineRunner                        │
│                                                         │
│  DataFrame ──► StatisticalProfiler ──► LLMAnalyzer      │
│                      │                     │            │
│               SchemaProfile (base)   SchemaProfile      │
│                                      (enriched, cached) │
│                          │                              │
│                    TVAEGenerator                        │
│               (fit with Opacus DP-SGD)                  │
│                          │                              │
│                  synthetic DataFrame                    │
│                          │                              │
│  ┌────────────────────────────────────────────────┐    │
│  │              QualityScorer                      │    │
│  │  FidelityScorer │ PrivacyRiskScorer │ TSTR     │    │
│  └────────────────────────────────────────────────┘    │
│                          │                              │
│              SyntheticDataPackage.build()               │
│         (enforce guarantees → write to disk)            │
└─────────────────────────────────────────────────────────┘
```

---

## Benchmark — UCI Adult Income (48,842 rows, 15 columns)

One measured run: 30 epochs, a pipeline smoke test (May 2026, CPU). No full 300-epoch run has been measured yet.

| Metric | DP-SGD ε=10, 30 epochs |
|--------|------------------------|
| Fidelity score | 0.692 |
| Detection AUC (`mia_auc`) | ~1.0 |
| DCR p5 | 0.067 |
| ε spent (training only) | 9.995 |
| Pipeline runtime | ~7.5 min (CPU) |

*A detection AUC near 1.0 means a classifier easily tells the synthetic rows from real ones: at 30 epochs the synthetic data is still far from the real distribution.*

### Quality gates (pass thresholds)

| Gate | Metric | Threshold | Status |
|------|--------|-----------|--------|
| Fidelity | Overall score | ≥ 0.60 | Target |
| Privacy | Detection AUC (`mia_auc`) | ≤ 0.55 | Target |
| Privacy | DCR p5 | > 0.05 | Target |
| Utility | TSTR/TRTR ratio | ≥ 0.85 | Goal G1 |

---

## Configuration reference

```yaml
# GenerationConfig fields
generator: tvae          # tvae | auto (ctgan is not built yet)
n_samples: 10000         # rows to generate
seed: 42
schema_profile: null     # null → run profiler; or an inline schema profile (not a file path)

privacy:
  mechanism: dp_sgd      # dp_sgd | none (pate is accepted but adds no noise)
  epsilon: 10.0          # DP epsilon budget
  delta: null            # null → auto = 1/n²
  max_grad_norm: 1.0     # gradient clipping norm
  noise_multiplier: null # null → auto-tuned by Opacus
```

---

## Development

```bash
# Install dev dependencies
pip install -e ".[all]"

# Run fast tests (excludes benchmark + slow TVAE training)
pytest -m "not benchmark and not slow"

# Run with coverage
pytest --cov=synthforge --cov-report=term-missing

# Type checking
mypy src

# Lint
ruff check src tests
```

---

## Project status

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Skeleton, CI/CD, core contracts | ✅ Complete |
| 1 | TVAE generator, DP accountant, preprocessor | ✅ Complete |
| 2 | Statistical profiler, LLM analyzer, schema cache | ✅ Complete |
| 3 | Fidelity, privacy risk, utility quality scorers | ✅ Complete |
| 4 | Pipeline runner, output package, CLI | ✅ Complete |
| 5 | Docs, benchmarks, examples | ✅ Complete |

174 tests · mypy strict · ruff. The fast suite (`-m "not llm and not benchmark"`) covers 87% of `src/synthforge`, measured locally in December 2026; CI does not enforce a minimum. Of the 174, the 11 in `tests/unit/test_pipeline.py` need the `synthforge.output` package, which is not in the repository yet.

CTGAN and PII handling are not built: see [Not built yet](#not-built-yet).

---

## License

MIT
