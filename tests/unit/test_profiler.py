"""Tests for the statistical profiler, schema cache, and LLM analyzer degradation."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthforge.core.schema import ColumnProfile, SchemaProfile
from synthforge.profiler.cache import SchemaCache
from synthforge.profiler.llm_analyzer import schema_prompt_version
from synthforge.profiler.statistical import (
    StatisticalProfiler,
    column_summary,
    distribution_hint,
    infer_dtype,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_df(**cols: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# infer_dtype
# ---------------------------------------------------------------------------


def test_infer_dtype_continuous() -> None:
    assert infer_dtype(pd.Series([1.0, 2.5, 3.1])) == "continuous"


def test_infer_dtype_discrete_int64() -> None:
    assert infer_dtype(pd.Series([1, 2, 3], dtype="int64")) == "discrete"


def test_infer_dtype_discrete_int32() -> None:
    assert infer_dtype(pd.Series([1, 2, 3], dtype="int32")) == "discrete"


def test_infer_dtype_boolean() -> None:
    assert infer_dtype(pd.Series([True, False, True])) == "boolean"


def test_infer_dtype_datetime() -> None:
    assert infer_dtype(pd.Series(pd.date_range("2020-01-01", periods=5))) == "datetime"


def test_infer_dtype_categorical_low_cardinality() -> None:
    s = pd.Series(["a", "b", "c", "a", "b"] * 20)
    assert infer_dtype(s) == "categorical"


def test_infer_dtype_text_high_cardinality() -> None:
    # 200 unique values out of 200 total → "text"
    s = pd.Series([f"row_{i}_unique_description" for i in range(200)])
    assert infer_dtype(s) == "text"


def test_infer_dtype_categorical_pandas_categorical() -> None:
    s = pd.Categorical(["x", "y", "z", "x"])
    assert infer_dtype(pd.Series(s)) == "categorical"


# ---------------------------------------------------------------------------
# distribution_hint
# ---------------------------------------------------------------------------


def test_distribution_hint_log_normal() -> None:
    rng = np.random.default_rng(42)
    s = pd.Series(rng.lognormal(3, 2, 500))  # high positive skew
    assert distribution_hint(s, "continuous") == "log_normal"


def test_distribution_hint_none_for_normal() -> None:
    rng = np.random.default_rng(42)
    s = pd.Series(rng.normal(0, 1, 500))
    assert distribution_hint(s, "continuous") is None


def test_distribution_hint_constant() -> None:
    s = pd.Series([5.0] * 100)
    assert distribution_hint(s, "continuous") == "constant"


def test_distribution_hint_none_for_categorical() -> None:
    s = pd.Series(["a", "b", "c"] * 50)
    assert distribution_hint(s, "categorical") is None


def test_distribution_hint_none_for_small_series() -> None:
    s = pd.Series([1.0, 2.0, 3.0])  # n < 10
    assert distribution_hint(s, "continuous") is None


# ---------------------------------------------------------------------------
# StatisticalProfiler.profile
# ---------------------------------------------------------------------------


def test_profile_column_count(mixed_type_df: pd.DataFrame) -> None:
    prof = StatisticalProfiler()
    schema = prof.profile(mixed_type_df)
    assert len(schema.columns) == len(mixed_type_df.columns)


def test_profile_row_count(mixed_type_df: pd.DataFrame) -> None:
    prof = StatisticalProfiler()
    schema = prof.profile(mixed_type_df)
    assert schema.row_count == len(mixed_type_df)


def test_profile_null_rate_zero_for_non_null() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    schema = StatisticalProfiler().profile(df)
    assert schema.columns[0].null_rate == 0.0


def test_profile_null_rate_correct() -> None:
    s = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])
    df = pd.DataFrame({"v": s})
    schema = StatisticalProfiler().profile(df)
    assert schema.columns[0].null_rate == pytest.approx(0.4)


def test_profile_nullable_flag(missing_df: pd.DataFrame) -> None:
    schema = StatisticalProfiler().profile(missing_df)
    value_col = schema.get_column("value")
    assert value_col.nullable is True


def test_profile_non_nullable_flag() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    schema = StatisticalProfiler().profile(df)
    assert schema.columns[0].nullable is False


def test_profile_cardinality_for_categorical() -> None:
    df = pd.DataFrame({"cat": ["a", "b", "c", "a", "b"] * 10})
    schema = StatisticalProfiler().profile(df)
    assert schema.columns[0].cardinality == 3


def test_profile_cardinality_none_for_continuous() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    schema = StatisticalProfiler().profile(df)
    assert schema.columns[0].cardinality is None


def test_profile_dtypes_correct(mixed_type_df: pd.DataFrame) -> None:
    schema = StatisticalProfiler().profile(mixed_type_df)
    by_name = {c.name: c.dtype for c in schema.columns}
    assert by_name["age"] == "continuous"
    assert by_name["quantity"] == "discrete"
    assert by_name["region"] == "categorical"
    assert by_name["is_fraud"] == "boolean"
    assert by_name["transaction_date"] == "datetime"


def test_profile_log_normal_hint() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"amount": rng.lognormal(3, 2, 500)})
    schema = StatisticalProfiler().profile(df)
    assert schema.columns[0].distribution_hint == "log_normal"


# ---------------------------------------------------------------------------
# StatisticalProfiler.fingerprint
# ---------------------------------------------------------------------------


def test_fingerprint_stable(mixed_type_df: pd.DataFrame) -> None:
    prof = StatisticalProfiler()
    fp1 = prof.fingerprint(mixed_type_df)
    fp2 = prof.fingerprint(mixed_type_df)
    assert fp1 == fp2


def test_fingerprint_is_hex_string(mixed_type_df: pd.DataFrame) -> None:
    fp = StatisticalProfiler().fingerprint(mixed_type_df)
    assert len(fp) == 64
    assert all(c in "0123456789abcdef" for c in fp)


def test_fingerprint_changes_with_new_column(mixed_type_df: pd.DataFrame) -> None:
    prof = StatisticalProfiler()
    fp_original = prof.fingerprint(mixed_type_df)
    df2 = mixed_type_df.copy()
    df2["new_col"] = 1.0
    fp_new = prof.fingerprint(df2)
    assert fp_original != fp_new


def test_fingerprint_ignores_row_order(mixed_type_df: pd.DataFrame) -> None:
    prof = StatisticalProfiler()
    fp1 = prof.fingerprint(mixed_type_df)
    fp2 = prof.fingerprint(mixed_type_df.sample(frac=1, random_state=99))
    assert fp1 == fp2


# ---------------------------------------------------------------------------
# column_summary — must never contain data values (it is sent to an LLM)
# ---------------------------------------------------------------------------


def test_column_summary_numeric_has_only_type_and_counts() -> None:
    s = pd.Series([31_337.5, 42_424.25, None, 98_765.125])
    summary = column_summary("salary", s)
    assert summary == "type=continuous; n=4; null=1; unique=3"


def test_column_summary_categorical_has_no_values() -> None:
    s = pd.Series(["Zanzibar", "Oslo", "Oslo", "Lima"])
    summary = column_summary("city", s)
    assert summary == "type=categorical; n=4; null=0; unique=3"
    for value in ("Zanzibar", "Oslo", "Lima"):
        assert value not in summary


def test_llm_schema_prompt_contains_no_data_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prompt actually sent to the LLM holds no cell values or min/max/mean."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key_for_test")

    from synthforge.profiler import llm_analyzer
    from synthforge.profiler.llm_analyzer import LLMAnalyzer

    df = pd.DataFrame({
        "salary": [31_337.5, 42_424.25, 98_765.125],
        "city": ["Zanzibar", "Oslo", "Lima"],
    })
    profile = StatisticalProfiler().profile(df)

    sent: list[str] = []

    def fake_call(prompt: str, system: str, model: str, provider: str,
                  output_type: type, **kw: object) -> llm_analyzer.LLMResult:  # type: ignore[type-arg]
        sent.append(prompt)
        return llm_analyzer.LLMResult(output_type(), model, 0, 0, 0.0)

    monkeypatch.setattr(llm_analyzer, "_call_llm", fake_call)
    LLMAnalyzer().analyze(profile, data=df)

    assert len(sent) == 1
    for leaked in ("31337", "31,337", "3.134e+04", "98765", "9.877e+04",
                   "57508", "Zanzibar", "Oslo", "Lima"):
        assert leaked not in sent[0], f"{leaked!r} leaked into the LLM prompt"


# ---------------------------------------------------------------------------
# SchemaCache
# ---------------------------------------------------------------------------


@pytest.fixture
def cache(tmp_path: Path) -> SchemaCache:
    return SchemaCache(db_path=tmp_path / "test_cache.db")


def test_cache_miss_returns_none(cache: SchemaCache) -> None:
    assert cache.get("nonexistent_fingerprint") is None


def test_cache_set_and_get(cache: SchemaCache) -> None:
    col = ColumnProfile(name="age", dtype="continuous", nullable=False)
    profile = SchemaProfile(columns=[col], row_count=100)
    cache.set("fp_001", profile)
    result = cache.get("fp_001")
    assert result is not None
    assert result.columns[0].name == "age"
    assert result.row_count == 100


def test_cache_contains(cache: SchemaCache) -> None:
    col = ColumnProfile(name="x", dtype="continuous", nullable=False)
    profile = SchemaProfile(columns=[col], row_count=50)
    assert not cache.contains("fp_002")
    cache.set("fp_002", profile)
    assert cache.contains("fp_002")


def test_cache_size(cache: SchemaCache) -> None:
    assert cache.size() == 0
    col = ColumnProfile(name="x", dtype="continuous", nullable=False)
    profile = SchemaProfile(columns=[col], row_count=10)
    cache.set("fp_a", profile)
    cache.set("fp_b", profile)
    assert cache.size() == 2


def test_cache_clear(cache: SchemaCache) -> None:
    col = ColumnProfile(name="x", dtype="continuous", nullable=False)
    profile = SchemaProfile(columns=[col], row_count=10)
    cache.set("fp_x", profile)
    cache.clear()
    assert cache.size() == 0


def test_cache_overwrite(cache: SchemaCache) -> None:
    col_v1 = ColumnProfile(name="age", dtype="continuous", nullable=False)
    col_v2 = ColumnProfile(name="income", dtype="categorical", nullable=False)
    p1 = SchemaProfile(columns=[col_v1], row_count=10)
    p2 = SchemaProfile(columns=[col_v2], row_count=20)
    cache.set("fp_same", p1)
    cache.set("fp_same", p2)
    result = cache.get("fp_same")
    assert result is not None
    assert result.columns[0].name == "income"


def test_cache_persists_across_instances(tmp_path: Path) -> None:
    db = tmp_path / "shared.db"
    col = ColumnProfile(name="val", dtype="discrete", nullable=True)
    profile = SchemaProfile(columns=[col], row_count=500)

    c1 = SchemaCache(db_path=db)
    c1.set("fp_shared", profile)

    c2 = SchemaCache(db_path=db)
    result = c2.get("fp_shared")
    assert result is not None
    assert result.columns[0].name == "val"


# ---------------------------------------------------------------------------
# LLMAnalyzer graceful degradation (no API key required)
# ---------------------------------------------------------------------------


def test_llm_analyzer_degradation_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLMAnalyzer emits LLMUnavailableWarning and returns profile unchanged."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    from synthforge.core.exceptions import LLMUnavailableWarning
    from synthforge.profiler.llm_analyzer import LLMAnalyzer

    df = pd.DataFrame({"age": [25, 30, 35], "income": ["low", "high", "medium"]})
    profile = StatisticalProfiler().profile(df)

    analyzer = LLMAnalyzer()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = analyzer.analyze(profile, df)

    assert any(issubclass(w.category, LLMUnavailableWarning) for w in caught)
    assert result == profile


def test_llm_analyzer_cache_hit_skips_api_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cache hit returns cached profile without touching the API."""
    # Provide a fake key so we don't hit the "no key" early exit
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key_for_test")

    from synthforge.profiler.llm_analyzer import LLMAnalyzer

    df = pd.DataFrame({"val": [1.0, 2.0, 3.0]})
    profile = StatisticalProfiler().profile(df)

    # Pre-populate cache with an "enriched" profile
    cached_col = ColumnProfile(
        name="val",
        dtype="continuous",
        nullable=False,
        semantic_description="A cached description",
    )
    cached_profile = SchemaProfile(columns=[cached_col], row_count=3)
    cache = SchemaCache(db_path=tmp_path / "cache.db")
    fp = StatisticalProfiler().fingerprint(df)
    analyzer = LLMAnalyzer(cache=cache)
    cache.set(fp, cached_profile, model=analyzer._schema_model,
              prompt_version=schema_prompt_version())

    from synthforge.profiler import llm_analyzer
    monkeypatch.setattr(llm_analyzer, "_call_llm", _no_call)
    result = analyzer.analyze(profile, df, fingerprint=fp)

    # Should return the cached version without making any API call
    assert result.columns[0].semantic_description == "A cached description"


def _no_call(*a: object, **k: object) -> object:
    raise AssertionError("LLM called despite a cache hit")


@pytest.mark.parametrize("stale", ["other_model", "other_prompt"])
def test_llm_analyzer_cache_misses_on_model_or_prompt_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stale: str
) -> None:
    """An entry from another model or prompt version is not served."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake_key_for_test")
    from synthforge.profiler import llm_analyzer
    from synthforge.profiler.llm_analyzer import LLMAnalyzer, LLMResult

    df = pd.DataFrame({"val": [1.0, 2.0, 3.0]})
    profile = StatisticalProfiler().profile(df)
    fp = StatisticalProfiler().fingerprint(df)
    cache = SchemaCache(db_path=tmp_path / "cache.db")
    analyzer = LLMAnalyzer(cache=cache)
    old = profile.model_copy(update={"columns": [
        profile.columns[0].model_copy(update={"semantic_description": "stale"})
    ]})
    model = "claude-old-model" if stale == "other_model" else analyzer._schema_model
    version = "1-old" if stale == "other_prompt" else schema_prompt_version()
    cache.set(fp, old, model=model, prompt_version=version)

    calls: list[str] = []

    def fake(prompt: str, system: str, model: str, provider: str, output_type: type,
             **kw: object) -> object:
        calls.append(model)
        return LLMResult(output_type(), model, 0, 0, 0.0)

    monkeypatch.setattr(llm_analyzer, "_call_llm", fake)
    result = analyzer.analyze(profile, df, fingerprint=fp)

    assert calls == [analyzer._schema_model]
    assert result.columns[0].semantic_description != "stale"
    assert cache.contains(fp, analyzer._schema_model, schema_prompt_version())


def test_schema_prompt_version_tracks_system_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from synthforge.profiler import llm_analyzer

    before = schema_prompt_version()
    monkeypatch.setattr(llm_analyzer, "_SCHEMA_SYSTEM", "a different system prompt")
    assert schema_prompt_version() != before


def test_cache_opens_a_database_from_the_old_layout(tmp_path: Path) -> None:
    """A cache file written before the key change opens; its old rows are unused."""
    import sqlite3

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE schema_cache (fingerprint TEXT PRIMARY KEY, "
                     "profile_json TEXT NOT NULL)")
        conn.execute("INSERT INTO schema_cache VALUES ('fp', '{}')")
    cache = SchemaCache(db_path=db)
    assert cache.get("fp") is None and cache.size() == 0
