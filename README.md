# SynthForge

> Production-quality synthetic tabular data generation with formal differential privacy guarantees.

SynthForge trains a Tabular VAE (TVAE) on your real data and generates statistically faithful synthetic rows — with DP-SGD baked in from day one. Every generation run produces a `SyntheticDataPackage`: parquet data plus fidelity, privacy, and utility quality reports.

---

## Features

- **Differentially private generation** — DP preprocessing statistics plus DP-SGD training (Opacus, Rényi DP accounting); configurable ε / δ budget, checked before training starts. The synthetic rows are (ε, δ)-DP; reports and metadata are not: see [Privacy scope](#privacy-scope)
- **LLM-assisted schema analysis** — Anthropic or OpenAI auto-detected from env; the prompt carries only column names, types and counts (no data values); SQLite cache, keyed on the data fingerprint, model and prompt version, avoids repeat calls; every call is logged on the `synthforge.llm` logger with model, tokens, latency, cost and errors (never the prompt)
- **Multi-dimensional quality scoring** — Jensen-Shannon fidelity, DCR and a real-vs-synthetic detection AUC for privacy risk, TSTR/TRTR utility, optional LLM semantic validator
- **Hard output guarantees** — row count, column schema, DP budget, and memorisation guard enforced before any bytes are written
- **Single CLI** — `synthforge profile / generate / evaluate`; `--no-llm` makes no LLM calls
- **Strict typing** — mypy strict mode, ruff lint, pytest + hypothesis

---

## Privacy scope

Read this before relying on the reported ε.

With `mechanism: dp_sgd`, everything the generator learns from the data is differentially private, so the **synthetic rows** are (ε, δ)-DP. The budget is split in two and added up (basic composition):

- **Preprocessing** gets `preprocessing_epsilon_fraction` of ε (default 10%) and half of δ, shared evenly across the columns that need it:
  - categories come from a noisy, thresholded count, so a category held by one or a few people is dropped (it becomes `other`);
  - numeric ranges come from a noisy histogram over fixed power-of-two bins, and date ranges from noisy per-year counts, so a lone outlier does not set the range. Values are scaled linearly within the range; the ranges are loose by up to a factor of 2;
  - every column gets a missing-value indicator, so whether a column has nulls is not revealed.
- **DP-SGD training** gets the rest of ε and the other half of δ.

`epsilon_spent` is the total of both. To spend less budget and get tighter ranges, give known values in the config: `privacy.public_bounds: {salary: [0, 250000]}` and `privacy.public_categories: {department: [Sales, Ops, R&D]}`. Columns listed there cost nothing. Real `bool` columns are always treated as public.

**Not covered by ε:** anything else computed from the real data and written next to the synthetic rows. That includes the schema profile (row count, null rates, distinct-value counts), the quality reports (fidelity, DCR, detection AUC, utility), and the counts sent to the LLM. Share those only with people who may see aggregate facts about the real data. The noise uses NumPy's floating-point Laplace sampler, which is fine for this use but not hardened against floating-point side channels.
- **Only `mechanism: dp_sgd` adds noise.** With `mechanism: none`, `epsilon_spent` is reported as 0.0, which means "no DP", not "no privacy loss".
- **`detection_auc` (formerly `mia_auc`) is not a membership inference attack.** It measures how well a classifier tells real rows from synthetic rows (a detection test). It does not test whether specific training records can be identified.

### PII handling

Columns flagged as **direct identifiers** (`pii_type: direct_identifier`, such as names, emails and account numbers) are left out of training. The output keeps the column, filled with placeholders: `1, 2, 3, …` for integer columns, `"<email>_000001"`-style strings otherwise. Quasi-identifiers and sensitive attributes are trained on and protected by DP. Set `privacy.pii_handling: keep` to train on direct identifiers too.

Because these flags come from the LLM, how well it finds identifiers matters. `evals/schema_pii/` holds 27 labelled columns across three tables and a script that scores precision, recall, direct-identifier recall and type accuracy per model. It calls the APIs, so run it yourself; no results are published here yet:

```bash
python evals/schema_pii/run.py --models claude-sonnet-4-6,claude-haiku-4-5,gpt-4o
```

### Not built yet

- **CTGAN** — not implemented; `generator: ctgan` is rejected when the config is loaded.
- **PATE** — not implemented; `mechanism: pate` is rejected when the config is loaded.
- **PII detection without an LLM** — PII flags come only from the LLM schema analysis (or a `schema_profile` you supply). With `--no-llm` or no API key, nothing is flagged.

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

Requires Python 3.11 or later. CI, the Docker image and the pinned requirements files use 3.11.

`examples/demo_pipeline.py` downloads its dataset with `ucimlrepo`: `pip install -e ".[examples]"` (included in `all`).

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
print(f"Detect AUC: {package.quality_report.privacy_risk.detection_auc:.3f}")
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
| Detection AUC | ~1.0 |
| DCR p5 | 0.067 |
| ε spent (training only) | 9.995 |
| Pipeline runtime | ~7.5 min (CPU) |

*A detection AUC near 1.0 means a classifier easily tells the synthetic rows from real ones: at 30 epochs the synthetic data is still far from the real distribution.*

### Quality gates (pass thresholds)

| Gate | Metric | Threshold | Status |
|------|--------|-----------|--------|
| Fidelity | Overall score | ≥ 0.60 | Target |
| Privacy | Detection AUC | ≤ 0.55 | Target |
| Privacy | DCR p5 | > 0.05 | Target |
| Utility | TSTR/TRTR ratio | ≥ 0.85 | Goal G1 |
| Semantic | LLM violation rate | < 5% | `failed` or `error` fails the report; `skipped` does not |

---

## Configuration reference

```yaml
# GenerationConfig fields
generator: tvae          # tvae | auto
n_samples: 10000         # rows to generate
seed: 42
schema_profile: null     # null → run profiler; or an inline schema profile (not a file path)

privacy:
  mechanism: dp_sgd      # dp_sgd | none
  epsilon: 10.0          # DP epsilon budget
  delta: null            # null → auto = 1/n²
  max_grad_norm: 1.0     # gradient clipping norm
  noise_multiplier: null # null → auto-tuned by Opacus
  preprocessing_epsilon_fraction: 0.1  # share of ε for DP preprocessing statistics
  public_bounds: {}      # {column: [low, high]} known numeric ranges (no budget)
  public_categories: {}  # {column: [values]} known categories (no budget)
  pii_handling: surrogate # surrogate | keep — what to do with direct identifiers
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
ruff check src tests evals
```

---

## Project status

| Component | Status |
|-----------|--------|
| TVAE generator, DP-SGD accountant, DP preprocessing, PII surrogates | Built |
| Statistical profiler, LLM analyzer, schema cache | Built |
| Fidelity, privacy risk, utility and semantic quality scorers | Built |
| Pipeline runner and CLI | Built; the output package is not in the repository yet |
| CTGAN, PATE | Not built |

229 tests · mypy strict · ruff. The fast suite (`-m "not llm and not benchmark"`) covers 92% of `src/synthforge`, measured locally on 2026-12-08; CI does not enforce a minimum. Of the 229, the 11 in `tests/unit/test_pipeline.py` and the end-to-end CLI test need the `synthforge.output` package, which is not in the repository yet.

CTGAN and PATE are not built: see [Not built yet](#not-built-yet).

---

## License

MIT
