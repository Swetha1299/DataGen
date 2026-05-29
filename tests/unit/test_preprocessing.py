"""Tests for the Preprocessor encode/decode pipeline.

Key invariant under test:
    preprocessor.fit(df, schema)
    decoded = preprocessor.inverse_transform(preprocessor.transform(df))
    assert decoded ≈ df

Hypothesis property-based tests cover continuous, discrete, categorical, and boolean.
Standard pytest covers datetime, nullable, mixed, and edge cases.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from synthforge.core.schema import ColumnProfile, SchemaProfile
from synthforge.generators.preprocessing import _OTHER, Preprocessor

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_schema(*profiles: ColumnProfile) -> SchemaProfile:
    return SchemaProfile(columns=list(profiles), row_count=100)


def _profile(name: str, dtype: str, nullable: bool = False) -> ColumnProfile:
    return ColumnProfile(name=name, dtype=dtype, nullable=nullable)  # type: ignore[arg-type]


def _roundtrip(df: pd.DataFrame, schema: SchemaProfile) -> pd.DataFrame:
    pre = Preprocessor()
    return pre.inverse_transform(pre.fit_transform(df, schema))


# ---------------------------------------------------------------------------
# Continuous
# ---------------------------------------------------------------------------


@given(
    values=st.lists(
        st.floats(
            min_value=-1e6,
            max_value=1e6,
            allow_nan=False,
            allow_infinity=False,
            allow_subnormal=False,  # subnormals break QT interpolation with nearby duplicates
        ),
        min_size=20,
        max_size=200,
    )
)
@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
def test_continuous_roundtrip(values: list[float]) -> None:
    df = pd.DataFrame({"x": values})
    schema = _make_schema(_profile("x", "continuous"))
    decoded = _roundtrip(df, schema)
    np.testing.assert_allclose(decoded["x"].values, df["x"].values, rtol=1e-3, atol=1e-6)


def test_continuous_encoded_in_unit_interval() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"v": rng.lognormal(3, 1, 500)})  # heavy-tailed
    schema = _make_schema(_profile("v", "continuous"))
    pre = Preprocessor()
    encoded = pre.fit_transform(df, schema)
    assert encoded["v"].between(0.0, 1.0).all()


def test_continuous_constant_column() -> None:
    df = pd.DataFrame({"x": [5.0] * 50})
    schema = _make_schema(_profile("x", "continuous"))
    decoded = _roundtrip(df, schema)
    np.testing.assert_allclose(decoded["x"].values, 5.0, atol=1e-3)


# ---------------------------------------------------------------------------
# Discrete
# ---------------------------------------------------------------------------


@given(
    values=st.lists(
        st.integers(min_value=0, max_value=100),
        min_size=20,
        max_size=200,
    )
)
@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
def test_discrete_roundtrip(values: list[int]) -> None:
    df = pd.DataFrame({"n": values}, dtype="int64")
    schema = _make_schema(_profile("n", "discrete"))
    decoded = _roundtrip(df, schema)
    np.testing.assert_array_equal(decoded["n"].values, df["n"].values)


def test_discrete_preserves_dtype() -> None:
    df = pd.DataFrame({"qty": np.array([1, 5, 3, 7, 2], dtype="int32")})
    schema = _make_schema(_profile("qty", "discrete"))
    decoded = _roundtrip(df, schema)
    assert decoded["qty"].dtype == np.dtype("int32")


def test_discrete_clamps_to_training_range() -> None:
    """Generator may produce values outside [0, 1] — must clamp to [min, max]."""
    df = pd.DataFrame({"n": [1, 2, 3, 4, 5] * 20}, dtype="int64")
    schema = _make_schema(_profile("n", "discrete"))
    pre = Preprocessor()
    pre.fit(df, schema)

    # Simulate generator producing out-of-range encoded values
    encoded = pre.transform(df)
    encoded["n"] = encoded["n"] * 2.0 - 0.5   # push outside [0, 1]
    decoded = pre.inverse_transform(encoded)

    assert decoded["n"].between(1, 5).all()


# ---------------------------------------------------------------------------
# Categorical
# ---------------------------------------------------------------------------


@given(
    values=st.lists(
        st.sampled_from(["alpha", "beta", "gamma", "delta"]),
        min_size=20,
        max_size=200,
    )
)
@settings(max_examples=60)
def test_categorical_roundtrip(values: list[str]) -> None:
    df = pd.DataFrame({"cat": values})
    schema = _make_schema(_profile("cat", "categorical"))
    decoded = _roundtrip(df, schema)
    pd.testing.assert_series_equal(decoded["cat"], df["cat"], check_names=False)


def test_categorical_one_hot_columns() -> None:
    df = pd.DataFrame({"region": ["north", "south", "east", "west"] * 25})
    schema = _make_schema(_profile("region", "categorical"))
    pre = Preprocessor()
    encoded = pre.fit_transform(df, schema)

    expected = {"region__north", "region__south", "region__east", "region__west", "region__other"}
    assert set(encoded.columns) == expected


def test_categorical_high_cardinality_bucketing() -> None:
    """Values outside top-N vocab must be encoded as 'other' and decoded as 'other'."""
    rng = np.random.default_rng(42)
    # 200 unique values, max_onehot=10
    values = [f"cat_{i}" for i in rng.integers(0, 200, 500)]
    df = pd.DataFrame({"sku": values})
    schema = _make_schema(_profile("sku", "categorical"))

    pre = Preprocessor(max_onehot=10)
    encoded = pre.fit_transform(df, schema)
    decoded = pre.inverse_transform(encoded)

    # All decoded values should be either in top-10 vocab or "other"
    state = pre._states[0]
    vocab_set = set(state.vocab)
    assert set(decoded["sku"].unique()).issubset(vocab_set)


def test_categorical_unseen_value_at_transform_time() -> None:
    """Values not seen during fit must map to 'other' at transform time."""
    train = pd.DataFrame({"x": ["a", "b", "c"] * 20})
    test = pd.DataFrame({"x": ["a", "b", "c", "UNSEEN"]})
    schema = _make_schema(_profile("x", "categorical"))

    pre = Preprocessor()
    pre.fit(train, schema)
    encoded = pre.transform(test)
    decoded = pre.inverse_transform(encoded)

    assert decoded["x"].iloc[3] == _OTHER


# ---------------------------------------------------------------------------
# Boolean
# ---------------------------------------------------------------------------


@given(values=st.lists(st.booleans(), min_size=20, max_size=200))
@settings(max_examples=60)
def test_boolean_roundtrip(values: list[bool]) -> None:
    df = pd.DataFrame({"flag": values})
    schema = _make_schema(_profile("flag", "boolean"))
    decoded = _roundtrip(df, schema)
    pd.testing.assert_series_equal(decoded["flag"], df["flag"], check_names=False)


def test_boolean_int_encoded() -> None:
    """Boolean columns stored as int64 (e.g. Class=0/1 in fraud datasets)."""
    df = pd.DataFrame({"label": np.array([0, 1, 0, 0, 1, 1] * 10, dtype="int64")})
    schema = _make_schema(_profile("label", "boolean"))
    decoded = _roundtrip(df, schema)
    np.testing.assert_array_equal(decoded["label"].values, df["label"].values)


# ---------------------------------------------------------------------------
# Datetime
# ---------------------------------------------------------------------------


def test_datetime_roundtrip_daily() -> None:
    dates = pd.date_range("2020-01-01", periods=365, freq="D")
    df = pd.DataFrame({"dt": dates})
    schema = _make_schema(_profile("dt", "datetime"))
    decoded = _roundtrip(df, schema)

    delta = (decoded["dt"] - df["dt"]).abs()
    assert (delta < pd.Timedelta(seconds=60)).all()


def test_datetime_roundtrip_with_time() -> None:
    rng = np.random.default_rng(42)
    base = pd.Timestamp("2023-01-01")
    offsets = pd.to_timedelta(rng.integers(0, 365 * 24 * 3600, 200), unit="s")
    df = pd.DataFrame({"ts": base + offsets})
    schema = _make_schema(_profile("ts", "datetime"))
    decoded = _roundtrip(df, schema)

    delta = (decoded["ts"] - df["ts"]).abs()
    assert (delta < pd.Timedelta(minutes=5)).all()


def test_datetime_cyclical_columns_present() -> None:
    df = pd.DataFrame({"dt": pd.date_range("2023-01-01", periods=100, freq="h")})
    schema = _make_schema(_profile("dt", "datetime"))
    pre = Preprocessor()
    encoded = pre.fit_transform(df, schema)

    # With sub-day timestamps, hour cyclicals should be present
    assert "dt__hour_sin" in encoded.columns
    assert "dt__dow_sin" in encoded.columns
    assert "dt__month_sin" in encoded.columns


def test_datetime_no_hour_cols_for_date_only() -> None:
    df = pd.DataFrame({"d": pd.date_range("2022-01-01", periods=100, freq="D")})
    schema = _make_schema(_profile("d", "datetime"))
    pre = Preprocessor()
    encoded = pre.fit_transform(df, schema)

    assert "d__hour_sin" not in encoded.columns
    assert "d__dow_sin" in encoded.columns


# ---------------------------------------------------------------------------
# Nullable / missing handling
# ---------------------------------------------------------------------------


def test_nullable_nan_positions_preserved() -> None:
    rng = np.random.default_rng(42)
    vals = rng.normal(0, 1, 100).astype(float)
    null_idx = rng.choice(100, 20, replace=False)
    vals[null_idx] = np.nan

    df = pd.DataFrame({"amount": vals})
    schema = _make_schema(_profile("amount", "continuous", nullable=True))
    decoded = _roundtrip(df, schema)

    original_nulls = set(np.where(np.isnan(df["amount"].values))[0])
    decoded_nulls = set(np.where(decoded["amount"].isna().values)[0])
    assert original_nulls == decoded_nulls


def test_nullable_missing_indicator_column_present() -> None:
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0, np.nan, 5.0]})
    schema = _make_schema(_profile("x", "continuous", nullable=True))
    pre = Preprocessor()
    encoded = pre.fit_transform(df, schema)
    assert "x__missing" in encoded.columns
    np.testing.assert_array_equal(encoded["x__missing"].values, [0, 1, 0, 1, 0])


def test_nullable_categorical_nan_preserved() -> None:
    df = pd.DataFrame({"cat": ["a", None, "b", None, "a"]})
    schema = _make_schema(_profile("cat", "categorical", nullable=True))
    decoded = _roundtrip(df, schema)
    assert pd.isna(decoded["cat"].iloc[1])
    assert pd.isna(decoded["cat"].iloc[3])


# ---------------------------------------------------------------------------
# Mixed-type roundtrip (uses conftest fixture)
# ---------------------------------------------------------------------------


def test_mixed_type_roundtrip(mixed_type_df: pd.DataFrame) -> None:
    schema = _make_schema(
        _profile("age", "continuous"),
        _profile("quantity", "discrete"),
        _profile("region", "categorical"),
        _profile("is_fraud", "boolean"),
        _profile("transaction_date", "datetime"),
        _profile("amount", "continuous", nullable=True),
        _profile("merchant_id", "categorical"),
    )
    pre = Preprocessor()
    encoded = pre.fit_transform(mixed_type_df, schema)
    decoded = pre.inverse_transform(encoded)

    # Shape
    assert decoded.shape == mixed_type_df.shape
    assert list(decoded.columns) == list(mixed_type_df.columns)

    # Continuous: approximate
    np.testing.assert_allclose(
        decoded["age"].values, mixed_type_df["age"].values, rtol=1e-2
    )

    # Discrete: exact
    np.testing.assert_array_equal(decoded["quantity"].values, mixed_type_df["quantity"].values)

    # Categorical: exact values (dtype may differ — preprocessor always returns object)
    np.testing.assert_array_equal(
        decoded["region"].values,
        mixed_type_df["region"].astype(str).values,
    )

    # Nullable: null positions preserved
    original_nulls = mixed_type_df["amount"].isna()
    assert (decoded["amount"].isna() == original_nulls).all()


# ---------------------------------------------------------------------------
# Preprocessor state and API
# ---------------------------------------------------------------------------


def test_encoded_dim_matches_column_count() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0] * 10, "b": ["x", "y", "z"] * 10})
    schema = _make_schema(_profile("a", "continuous"), _profile("b", "categorical"))
    pre = Preprocessor()
    pre.fit(df, schema)
    assert pre.encoded_dim == len(pre.encoded_columns)


def test_transform_raises_before_fit() -> None:
    pre = Preprocessor()
    with pytest.raises(RuntimeError):
        pre.transform(pd.DataFrame({"x": [1.0]}))


def test_inverse_raises_before_fit() -> None:
    pre = Preprocessor()
    with pytest.raises(RuntimeError):
        pre.inverse_transform(pd.DataFrame({"x": [0.5]}))


def test_save_load_roundtrip(tmp_path: str) -> None:
    import pathlib
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 5.0] * 20})
    schema = _make_schema(_profile("v", "continuous"))
    pre = Preprocessor()
    encoded_before = pre.fit_transform(df, schema)

    path = pathlib.Path(tmp_path) / "preprocessor.pkl"
    pre.save(path)
    loaded = Preprocessor.load(path)

    encoded_after = loaded.transform(df)
    pd.testing.assert_frame_equal(encoded_before, encoded_after)


def test_text_column_excluded_with_warning() -> None:
    df = pd.DataFrame({"name": ["Alice", "Bob", "Carol"] * 10, "age": [25.0, 30.0, 35.0] * 10})
    schema = _make_schema(_profile("name", "text"), _profile("age", "continuous"))
    pre = Preprocessor()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pre.fit(df, schema)
        assert any("text" in str(warning.message).lower() for warning in w)

    encoded = pre.transform(df)
    assert "name" not in encoded.columns
    assert "age" in encoded.columns
