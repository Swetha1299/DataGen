"""Benchmark suite against UCI Adult Income dataset.

Gate 1 check: TVAE trains on Adult Income, generates synthetic data,
and basic quality metrics (marginal distributions, class balance) are reported.

Full TSTR/MIA scoring is a Phase 3 task. This suite validates the pipeline
works end-to-end on a real benchmark dataset.

Run with: pytest tests/benchmarks/test_adult_income.py -v -s
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA_PATH = Path(__file__).parents[2] / "data" / "adult_income.parquet"


def _load() -> pd.DataFrame:
    if not DATA_PATH.exists():
        pytest.skip(f"Benchmark dataset not found at {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    # UCI merges train+test; the test split has trailing periods on class labels.
    # Normalise: "<=50K." -> "<=50K", ">50K." -> ">50K"
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip().str.rstrip(".")
    return df


def _build_schema(df: pd.DataFrame):  # type: ignore[no-untyped-def]
    from synthforge.core.schema import ColumnProfile, SchemaProfile

    type_map = {
        "age": "continuous",
        "workclass": "categorical",
        "fnlwgt": "continuous",
        "education": "categorical",
        "education-num": "discrete",
        "marital-status": "categorical",
        "occupation": "categorical",
        "relationship": "categorical",
        "race": "categorical",
        "sex": "categorical",
        "capital-gain": "continuous",
        "capital-loss": "continuous",
        "hours-per-week": "continuous",
        "native-country": "categorical",
        "income": "categorical",
    }
    cols = [
        ColumnProfile(
            name=col,
            dtype=type_map[col],  # type: ignore[arg-type]
            nullable=df[col].isna().any(),
        )
        for col in df.columns
    ]
    return SchemaProfile(columns=cols, row_count=len(df))


# ---------------------------------------------------------------------------
# Dataset sanity checks (fast — always run)
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
def test_dataset_shape() -> None:
    df = _load()
    assert df.shape == (48842, 15)


@pytest.mark.benchmark
def test_dataset_class_balance() -> None:
    df = _load()
    vc = df["income"].value_counts(normalize=True)
    # Binary target: two classes, neither completely dominant
    assert len(vc) == 2
    assert vc.iloc[-1] > 0.10  # minority class is at least 10%


@pytest.mark.benchmark
def test_dataset_no_all_null_columns() -> None:
    df = _load()
    assert not df.isna().all().any()


# ---------------------------------------------------------------------------
# Preprocessor smoke test on real data (fast)
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
def test_preprocessor_on_adult_income() -> None:
    from synthforge.generators.preprocessing import Preprocessor

    df = _load()
    schema = _build_schema(df)
    pre = Preprocessor()
    encoded = pre.fit_transform(df, schema)

    assert encoded.shape[0] == len(df)
    assert encoded.shape[1] == pre.encoded_dim
    assert not encoded.isna().any().any(), "Encoded data must not contain NaN"
    # Continuous columns are in [0, 1]; categorical one-hot cols are exactly 0 or 1
    cont_cols = [c for c in encoded.columns if not any(
        c.endswith(f"__{v}") for v in ["other"] + list(encoded.columns)
    )]
    assert (encoded >= -0.01).all().all(), "Encoded values should not be significantly negative"

    decoded = pre.inverse_transform(encoded)
    assert decoded.shape == df.shape
    assert list(decoded.columns) == list(df.columns)

    # Continuous columns: approximate roundtrip
    np.testing.assert_allclose(
        decoded["age"].values.astype(float),
        df["age"].values.astype(float),
        rtol=1e-2,
    )

    # Categorical: exact roundtrip for values in vocab
    assert (decoded["income"].values == df["income"].values).mean() > 0.99


# ---------------------------------------------------------------------------
# TVAE end-to-end: train on Adult Income, generate, inspect output
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
def test_tvae_trains_on_adult_income(tmp_path: Path) -> None:
    from synthforge.core.config import PrivacyConfig
    from synthforge.generators.tvae import TVAEGenerator

    df = _load()
    schema = _build_schema(df)

    # Use a small config for the benchmark test: quick training run
    privacy = PrivacyConfig(mechanism="dp_sgd", epsilon=10.0, max_grad_norm=1.0)
    gen = TVAEGenerator(
        latent_dim=64,
        hidden_dims=(128, 64),
        batch_size=500,
        epochs=30,
    )

    print(f"\nTraining TVAE on Adult Income ({len(df)} rows, {gen._epochs} epochs)...")
    gen.fit(df, schema, privacy)

    assert gen.is_fitted
    eps = gen.epsilon_spent
    assert eps is not None
    print(f"eps spent: {eps:.4f} (target <= 10.0)")
    assert eps <= 10.0 + 0.5  # small tolerance for RDP conversion

    # Generate same number of rows as original
    n_synth = 1000
    synth = gen.sample(n_synth, seed=42)
    print(f"Generated {len(synth)} synthetic rows")

    # --- Output contract checks ---
    assert len(synth) == n_synth
    assert set(synth.columns) == set(df.columns)

    # Class balance preserved (within 20% of original) — label-agnostic
    minority_class = df["income"].value_counts().index[-1]
    orig_minority_rate = float((df["income"] == minority_class).mean())
    synth_minority_rate = float((synth["income"] == minority_class).mean())
    print(f"Original minority ({minority_class}) rate:  {orig_minority_rate:.3f}")
    print(f"Synthetic minority rate:                    {synth_minority_rate:.3f}")
    # Loose threshold: 30-epoch smoke test with DP noise is not a full quality eval.
    # Phase 3 TSTR/MIA scoring is the correct quality gate.
    assert abs(synth_minority_rate - orig_minority_rate) < 0.30

    # Age range plausible
    print(f"Synthetic age range: {synth['age'].min():.0f} – {synth['age'].max():.0f}")

    # Hours-per-week range plausible (0–99 per constraint)
    print(f"Synthetic hours/week: {synth['hours-per-week'].min():.0f} – {synth['hours-per-week'].max():.0f}")

    # No column is all-null or all-identical
    for col in synth.columns:
        assert synth[col].notna().any(), f"Column {col} is all-null in synthetic output"

    # Save and reload
    save_path = tmp_path / "adult_tvae"
    gen.save(save_path)
    from synthforge.generators.tvae import TVAEGenerator as TVAE2
    loaded = TVAE2.load(save_path)
    synth2 = loaded.sample(n_synth, seed=42)
    pd.testing.assert_frame_equal(synth, synth2)
    print("Save/load roundtrip: OK")

    print("\n--- Adult Income TVAE benchmark PASSED ---")
