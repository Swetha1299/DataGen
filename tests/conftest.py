"""Shared pytest fixtures.

All fixtures use a fixed seed and session scope so they are created once per
test run. Tests must NOT mutate these DataFrames — treat them as read-only.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def mixed_type_df() -> pd.DataFrame:
    """100-row DataFrame covering all 7 column types from scope Section 2.1.

    Columns:
        age             — continuous (normal distribution, clipped 18–90)
        quantity        — discrete integer (1–19)
        region          — low-cardinality categorical (5 values)
        is_fraud        — boolean (5% positive rate)
        transaction_date — datetime (daily, 2023)
        amount          — continuous, nullable (5% NaN, lognormal)
        merchant_id     — high-cardinality categorical (~50 unique values)
    """
    rng = np.random.default_rng(42)
    n = 100

    ages = rng.normal(45, 15, n).clip(18, 90)
    quantities = rng.integers(1, 20, n)
    regions = rng.choice(["north", "south", "east", "west", "central"], n)
    is_fraud = rng.choice([True, False], n, p=[0.05, 0.95])
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    amounts = rng.lognormal(3.0, 1.0, n)
    null_mask = rng.random(n) < 0.05
    amount_series = pd.Series(amounts, dtype="float64")
    amount_series.iloc[null_mask] = float("nan")
    merchant_ids = pd.Series(
        [f"MERCH_{rng.integers(1, 51):04d}" for _ in range(n)], dtype="object"
    )

    return pd.DataFrame(
        {
            "age": ages,
            "quantity": quantities.astype("int64"),
            "region": pd.Series(regions, dtype="object"),
            "is_fraud": is_fraud,
            "transaction_date": dates,
            "amount": amount_series,
            "merchant_id": merchant_ids,
        }
    )


@pytest.fixture(scope="session")
def imbalanced_df() -> pd.DataFrame:
    """2000-row fraud-like DataFrame with ~1% positive (fraud) rate.

    Models the extreme class imbalance in real fraud datasets (scope Section 3.1).
    """
    rng = np.random.default_rng(42)
    n = 2000

    labels = rng.choice([0, 1], n, p=[0.99, 0.01])
    amounts = rng.lognormal(3.5, 1.2, n)
    hours = rng.integers(0, 24, n)
    v1 = rng.normal(0, 1, n)
    v2 = rng.normal(0, 1, n)

    return pd.DataFrame(
        {
            "amount": amounts,
            "hour": hours.astype("int64"),
            "v1": v1,
            "v2": v2,
            "label": labels.astype("int64"),
        }
    )


@pytest.fixture(scope="session")
def missing_df() -> pd.DataFrame:
    """200-row DataFrame with ~30% missingness in two columns.

    Used to test the nullable column handling in the preprocessing pipeline.
    """
    rng = np.random.default_rng(42)
    n = 200

    values = rng.normal(0, 1, n)
    categories = rng.choice(["A", "B", "C"], n)

    value_series = pd.Series(values, dtype="float64")
    cat_series = pd.Series(categories, dtype="object")

    null_mask_v = rng.random(n) < 0.30
    null_mask_c = rng.random(n) < 0.30
    value_series.iloc[null_mask_v] = float("nan")
    cat_series.iloc[null_mask_c] = None  # type: ignore[call-overload]

    return pd.DataFrame(
        {
            "id": np.arange(n, dtype="int64"),
            "value": value_series,
            "category": cat_series,
        }
    )


@pytest.fixture(scope="session")
def high_cardinality_df() -> pd.DataFrame:
    """500-row DataFrame with a high-cardinality categorical column (200 unique values).

    Used to test the top-N vocabulary bucketing in the preprocessing pipeline.
    """
    rng = np.random.default_rng(42)
    n = 500

    return pd.DataFrame(
        {
            "id": np.arange(n, dtype="int64"),
            "value": rng.normal(0, 1, n),
            "sku": pd.Series(
                [f"SKU_{rng.integers(0, 200):04d}" for _ in range(n)], dtype="object"
            ),
        }
    )
