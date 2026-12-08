"""Differentially private preprocessing (review item 6).

The scenario from the review: one person holds a unique category and an
outlier salary. Without DP both reach the fitted preprocessor and can come
out of the generator. With DP neither may.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthforge.core.config import PrivacyConfig
from synthforge.generators.preprocessing import DPPreprocessing, Preprocessor
from synthforge.privacy.dp_stats import dp_categories, dp_datetime_bounds, dp_numeric_bounds
from synthforge.profiler.statistical import StatisticalProfiler

RARE_TITLE = "Astronaut"
OUTLIER_SALARY = 987_654.32


def _people(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "title": rng.choice(["Engineer", "Analyst", "Manager"], n),
        "salary": rng.normal(60_000, 8_000, n).round(2),
        "years": rng.integers(0, 40, n).astype("int64"),
        "hired": pd.Timestamp("2020-01-01")
        + pd.to_timedelta(rng.integers(0, 3 * 365, n), unit="D"),
    })
    df.loc[0, "title"] = RARE_TITLE
    df.loc[0, "salary"] = OUTLIER_SALARY
    return df


# ---------------------------------------------------------------------------
# dp_stats helpers
# ---------------------------------------------------------------------------


def test_dp_categories_drops_singleton_keeps_common() -> None:
    s = pd.Series(["a"] * 500 + ["b"] * 300 + [RARE_TITLE])
    for _ in range(50):
        cats = dp_categories(s, epsilon=1.0, delta=1e-6, max_categories=50)
        assert cats == ["a", "b"]


def test_dp_categories_respects_max() -> None:
    s = pd.Series([f"c{i}" for i in range(10) for _ in range(200)])
    assert len(dp_categories(s, epsilon=1.0, delta=1e-6, max_categories=4)) == 4


def test_dp_numeric_bounds_exclude_outlier() -> None:
    vals = pd.Series(np.r_[np.random.default_rng(1).normal(60_000, 8_000, 1000), OUTLIER_SALARY])
    for _ in range(20):
        lo, hi = dp_numeric_bounds(vals, epsilon=0.5)
        assert lo == 32_768.0  # 2**15
        assert hi == 131_072.0  # 2**17
        assert hi < OUTLIER_SALARY


def test_dp_numeric_bounds_negative_and_zero() -> None:
    vals = pd.Series([-3.0] * 300 + [0.0] * 300 + [5.0] * 300)
    lo, hi = dp_numeric_bounds(vals, epsilon=1.0)
    assert lo == -4.0
    assert hi == 8.0


def test_dp_datetime_bounds_exclude_outlier_year() -> None:
    dates = pd.Series(
        list(pd.date_range("2020-01-01", "2022-12-31", freq="D")) + [pd.Timestamp("1850-06-01")]
    )
    start, end = dp_datetime_bounds(dates, epsilon=1.0)
    assert start == pd.Timestamp("2020-01-01")
    assert end == pd.Timestamp("2023-01-01")


# ---------------------------------------------------------------------------
# Preprocessor with DP
# ---------------------------------------------------------------------------


def test_preprocessor_dp_state_holds_no_individual_values() -> None:
    df = _people()
    schema = StatisticalProfiler().profile(df)
    pre = Preprocessor()
    pre.fit(df, schema, dp=DPPreprocessing(epsilon=1.0, delta=1e-7))

    states = {s.source: s for s in pre._states}
    assert RARE_TITLE not in states["title"].vocab
    assert set(states["title"].vocab) == {"Engineer", "Analyst", "Manager", "other"}
    assert states["salary"].lin_hi < OUTLIER_SALARY
    assert states["salary"].qt is None  # no quantile landmarks of raw values
    assert all(s.is_nullable for s in pre._states)  # null presence not revealed
    assert pre.dp_epsilon_spent == pytest.approx(1.0)


def test_preprocessor_dp_roundtrip_shape_and_range() -> None:
    df = _people()
    schema = StatisticalProfiler().profile(df)
    pre = Preprocessor()
    enc = pre.fit_transform(df, schema, dp=DPPreprocessing(epsilon=1.0, delta=1e-7))
    assert enc.to_numpy().min() >= -1.0 and enc.to_numpy().max() <= 1.0
    dec = pre.inverse_transform(enc)
    assert list(dec.columns) == list(df.columns)
    assert dec["salary"].max() < OUTLIER_SALARY
    assert dec["years"].dtype == df["years"].dtype


def test_preprocessor_public_metadata_costs_no_budget() -> None:
    df = _people()[["title", "salary", "years"]]
    schema = StatisticalProfiler().profile(df)
    dp = DPPreprocessing(
        epsilon=1.0,
        delta=1e-7,
        public_bounds={"salary": (0.0, 200_000.0), "years": (0.0, 50.0)},
        public_categories={"title": ["Engineer", "Analyst", "Manager", "Director"]},
    )
    pre = Preprocessor()
    pre.fit(df, schema, dp=dp)
    states = {s.source: s for s in pre._states}
    assert pre.dp_epsilon_spent == 0.0
    assert states["title"].vocab == ["Analyst", "Director", "Engineer", "Manager", "other"]
    assert (states["salary"].lin_lo, states["salary"].lin_hi) == (0.0, 200_000.0)


# ---------------------------------------------------------------------------
# End to end through the generator
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_tvae_dp_output_cannot_contain_rare_category_or_outlier() -> None:
    from synthforge.generators.tvae import TVAEGenerator

    df = _people()
    schema = StatisticalProfiler().profile(df)
    privacy = PrivacyConfig(mechanism="dp_sgd", epsilon=10.0)
    gen = TVAEGenerator(latent_dim=8, hidden_dims=(32,), batch_size=100, epochs=2)
    gen.fit(df, schema, privacy)
    out = gen.sample(3000, seed=0)

    assert RARE_TITLE not in set(out["title"].dropna())
    assert out["salary"].max() < OUTLIER_SALARY
    eps = gen.epsilon_spent
    assert eps is not None
    # preprocessing share (10% of ε) plus training, never more than ε
    assert 1.0 <= eps <= 10.0 + 1e-6
