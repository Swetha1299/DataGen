"""Tests for generator registry and TVAE smoke tests."""

import numpy as np
import pandas as pd
import pytest

from synthforge.core.config import PrivacyConfig
from synthforge.core.exceptions import GeneratorNotFittedError, UnknownGeneratorError
from synthforge.core.schema import ColumnProfile, SchemaProfile
from synthforge.generators.registry import available, get_generator
from synthforge.generators.tvae import TVAEGenerator

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_returns_tvae() -> None:
    assert get_generator("tvae") is TVAEGenerator


def test_registry_auto_resolves_to_tvae() -> None:
    assert get_generator("auto") is TVAEGenerator


def test_registry_unknown_raises() -> None:
    with pytest.raises(UnknownGeneratorError):
        get_generator("flux_capacitor")


def test_registry_available_sorted() -> None:
    names = available()
    assert names == sorted(names)
    assert "tvae" in names
    assert "ctgan" not in names


def test_tvae_not_fitted_on_init() -> None:
    gen = TVAEGenerator()
    assert gen.is_fitted is False


# ---------------------------------------------------------------------------
# TVAE: sample before fit raises
# ---------------------------------------------------------------------------


def test_tvae_sample_before_fit_raises() -> None:
    gen = TVAEGenerator()
    with pytest.raises(GeneratorNotFittedError):
        gen.sample(10, seed=0)


def test_tvae_save_before_fit_raises(tmp_path: str) -> None:
    import pathlib

    gen = TVAEGenerator()
    with pytest.raises(GeneratorNotFittedError):
        gen.save(pathlib.Path(tmp_path) / "model")


# ---------------------------------------------------------------------------
# TVAE: smoke test — fit on small synthetic data, sample, check schema
# ---------------------------------------------------------------------------


def _small_schema() -> tuple[pd.DataFrame, SchemaProfile]:
    """50-row, 3-column dataset: one continuous, one discrete, one categorical."""
    rng = np.random.default_rng(99)
    n = 50
    df = pd.DataFrame(
        {
            "amount": rng.lognormal(3, 1, n),
            "quantity": rng.integers(1, 10, n).astype("int64"),
            "category": rng.choice(["a", "b", "c"], n),
        }
    )
    schema = SchemaProfile(
        columns=[
            ColumnProfile(name="amount", dtype="continuous", nullable=False),
            ColumnProfile(name="quantity", dtype="discrete", nullable=False),
            ColumnProfile(name="category", dtype="categorical", nullable=False),
        ],
        row_count=n,
    )
    return df, schema


@pytest.mark.slow
def test_tvae_fit_and_sample_no_dp() -> None:
    """TVAE trains and generates correct-shaped output with DP disabled."""
    df, schema = _small_schema()
    privacy = PrivacyConfig(mechanism="none")
    gen = TVAEGenerator(latent_dim=8, hidden_dims=(16,), batch_size=25, epochs=5)
    gen.fit(df, schema, privacy)

    assert gen.is_fitted
    synth = gen.sample(20, seed=42)

    assert synth.shape == (20, 3)
    assert list(synth.columns) == ["amount", "category", "quantity"] or set(synth.columns) == {
        "amount",
        "quantity",
        "category",
    }


@pytest.mark.slow
def test_tvae_output_matches_column_names() -> None:
    df, schema = _small_schema()
    gen = TVAEGenerator(latent_dim=8, hidden_dims=(16,), batch_size=25, epochs=3)
    gen.fit(df, schema, PrivacyConfig(mechanism="none"))
    synth = gen.sample(10, seed=0)

    assert set(synth.columns) == {"amount", "quantity", "category"}


@pytest.mark.slow
def test_tvae_deterministic_with_same_seed() -> None:
    df, schema = _small_schema()
    gen = TVAEGenerator(latent_dim=8, hidden_dims=(16,), batch_size=25, epochs=3)
    gen.fit(df, schema, PrivacyConfig(mechanism="none"))

    s1 = gen.sample(10, seed=123)
    s2 = gen.sample(10, seed=123)
    pd.testing.assert_frame_equal(s1, s2)


def _fit_sample(seed: int) -> pd.DataFrame:
    df, schema = _small_schema()
    gen = TVAEGenerator(latent_dim=8, hidden_dims=(16,), batch_size=25, epochs=3, seed=seed)
    gen.fit(df, schema, PrivacyConfig(mechanism="none"))
    return gen.sample(10, seed=0)


@pytest.mark.slow
def test_tvae_fit_seed_controls_training() -> None:
    """The training seed is the configured one, not a hardcoded 42 (review item 19)."""
    pd.testing.assert_frame_equal(_fit_sample(7), _fit_sample(7))
    assert not _fit_sample(7).equals(_fit_sample(8))


@pytest.mark.slow
def test_tvae_fit_with_dp_sgd() -> None:
    """TVAE trains with Opacus DP-SGD and tracks epsilon."""
    df, schema = _small_schema()
    privacy = PrivacyConfig(mechanism="dp_sgd", epsilon=10.0, max_grad_norm=1.0)
    gen = TVAEGenerator(latent_dim=8, hidden_dims=(16,), batch_size=25, epochs=3)
    gen.fit(df, schema, privacy)

    assert gen.is_fitted
    assert gen.epsilon_spent is not None
    assert gen.epsilon_spent > 0.0


@pytest.mark.slow
def test_tvae_save_load_roundtrip(tmp_path: str) -> None:
    import pathlib

    df, schema = _small_schema()
    gen = TVAEGenerator(latent_dim=8, hidden_dims=(16,), batch_size=25, epochs=3)
    gen.fit(df, schema, PrivacyConfig(mechanism="none"))

    path = pathlib.Path(tmp_path) / "tvae_model"
    gen.save(path)

    loaded = TVAEGenerator.load(path)
    assert loaded.is_fitted

    synth_orig = gen.sample(20, seed=7)
    synth_load = loaded.sample(20, seed=7)
    pd.testing.assert_frame_equal(synth_orig, synth_load)
