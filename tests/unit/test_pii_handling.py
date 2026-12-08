"""PII flags must change what is generated (review item 10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from synthforge.core.config import PrivacyConfig
from synthforge.core.schema import SchemaProfile
from synthforge.generators.tvae import TVAEGenerator
from synthforge.privacy.pii import SurrogateColumn, surrogate_values
from synthforge.profiler.statistical import StatisticalProfiler


def _customers(n: int = 200) -> tuple[pd.DataFrame, SchemaProfile]:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "customer_id": np.arange(10_001, 10_001 + n, dtype="int64"),
        "email": [f"person{i}@example.com" for i in range(n)],
        "zip": rng.choice(["10001", "94105", "60601"], n),
        "spend": rng.gamma(2.0, 50.0, n),
    })
    schema = StatisticalProfiler().profile(df)
    flags = {
        "customer_id": "direct_identifier",
        "email": "direct_identifier",
        "zip": "quasi_identifier",
    }
    schema = schema.model_copy(update={"columns": [
        c.model_copy(update={"is_pii": True, "pii_type": flags[c.name]})
        if c.name in flags else c
        for c in schema.columns
    ]})
    return df, schema


def _fit(privacy: PrivacyConfig) -> tuple[pd.DataFrame, TVAEGenerator]:
    df, schema = _customers()
    gen = TVAEGenerator(latent_dim=4, hidden_dims=(16,), batch_size=50, epochs=2)
    gen.fit(df, schema, privacy)
    return df, gen


def test_direct_identifiers_are_not_trained_on_or_output() -> None:
    df, gen = _fit(PrivacyConfig(mechanism="none"))
    out = gen.sample(300, seed=0)

    assert list(out.columns) == list(df.columns)
    assert gen._preprocessor is not None
    trained = {s.source for s in gen._preprocessor._states}
    assert trained == {"zip", "spend"}  # quasi-identifier stays in training
    assert not set(out["email"]) & set(df["email"])
    assert out["email"].iloc[0] == "<email>_000001"
    assert out["customer_id"].dtype == df["customer_id"].dtype
    assert not set(out["customer_id"]) & set(df["customer_id"])


def test_keep_trains_on_flagged_columns() -> None:
    _, gen = _fit(PrivacyConfig(mechanism="none", pii_handling="keep"))
    assert gen._preprocessor is not None
    assert "customer_id" in {s.source for s in gen._preprocessor._states}


def test_surrogates_survive_save_and_load(tmp_path: Path) -> None:
    df, gen = _fit(PrivacyConfig(mechanism="none"))
    gen.save(tmp_path / "model")
    loaded = TVAEGenerator.load(tmp_path / "model")
    out = loaded.sample(20, seed=1)
    assert list(out.columns) == list(df.columns)
    assert out["email"].str.startswith("<email>_").all()


def test_surrogate_values_nullable_int() -> None:
    s = surrogate_values(SurrogateColumn("id", "Int64"), 3)
    assert list(s) == [1, 2, 3] and str(s.dtype) == "Int64"
