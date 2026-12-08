"""Statistical profiler: infers column types, distributions, and fingerprints.

No LLM dependency. Fills all ColumnProfile structural fields.
The LLMAnalyzer overwrites the semantic fields (semantic_description,
is_pii, pii_type, constraints) on top of what this produces.
"""

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from synthforge.core.schema import ColumnProfile, SchemaProfile
from synthforge.core.types import ColumnDtype

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# If unique_count / non_null_count > this AND non_null_count > _TEXT_MIN_N
# the column is inferred as free-text / identifier, not categorical.
_TEXT_CARDINALITY_RATIO: float = 0.9
_TEXT_MIN_N: int = 100

# Skewness above this with non-negative values → "log_normal" distribution hint.
_HIGH_SKEW_THRESHOLD: float = 3.0


# ---------------------------------------------------------------------------
# Module-level helpers (used by LLMAnalyzer for prompt construction)
# ---------------------------------------------------------------------------


def infer_dtype(series: pd.Series) -> ColumnDtype:
    """Infer ColumnDtype from pandas dtype + cardinality heuristics."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "discrete"
    if pd.api.types.is_float_dtype(series):
        return "continuous"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"
    # Object / string: use cardinality heuristic
    non_null = series.dropna()
    n = len(non_null)
    n_unique = non_null.nunique()
    if n > _TEXT_MIN_N and n_unique / max(n, 1) > _TEXT_CARDINALITY_RATIO:
        return "text"
    return "categorical"


def distribution_hint(series: pd.Series, dtype: ColumnDtype) -> str | None:
    """Return a distribution hint from statistical properties."""
    if dtype not in ("continuous", "discrete"):
        return None
    arr = np.asarray(series.dropna().to_numpy(), dtype=float)
    if len(arr) < 10:
        return None
    if float(np.std(arr)) == 0.0:
        return "constant"
    skew = float(np.mean((arr - arr.mean()) ** 3) / (np.std(arr) ** 3 + 1e-15))
    if abs(skew) > _HIGH_SKEW_THRESHOLD and float(arr.min()) >= 0:
        return "log_normal"
    return None


def column_summary(col: str, series: pd.Series) -> str:
    """Stats string for LLM prompt construction.

    Contains only the inferred type and counts (rows, nulls, distinct values).
    No data values or value-derived statistics (min, max, mean, top
    categories) are included, because a single row can determine those and
    this string is sent to an external API.
    """
    n = len(series)
    n_null = int(series.isna().sum())
    n_unique = int(series.nunique())
    dtype = infer_dtype(series)
    return f"type={dtype}; n={n}; null={n_null}; unique={n_unique}"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class StatisticalProfiler:
    """Compute structural and statistical properties from a DataFrame.

    Call profile() to get a SchemaProfile with all structural fields filled.
    Call fingerprint() to get a stable cache key for LLM analysis results.
    Call column_summaries() to get per-column stats strings for LLM prompts.
    """

    def profile(self, data: pd.DataFrame) -> SchemaProfile:
        """Return a SchemaProfile populated from statistical analysis of *data*."""
        columns = [self._profile_column(col, data[col]) for col in data.columns]
        return SchemaProfile(columns=columns, row_count=len(data))

    def column_summaries(self, data: pd.DataFrame) -> dict[str, str]:
        """Return per-column stats strings for LLM prompt construction."""
        return {col: column_summary(col, data[col]) for col in data.columns}

    def fingerprint(self, data: pd.DataFrame) -> str:
        """Return a SHA-256 fingerprint of the dataset's structure.

        Stable across row reorderings and value changes that don't affect the
        column schema. Identical column names + dtypes + cardinalities + rounded
        statistics → identical fingerprint → LLM cache hit.
        """
        col_info: dict[str, dict[str, Any]] = {}
        for col in sorted(data.columns):
            s = data[col]
            entry: dict[str, Any] = {
                "dtype": str(s.dtype),
                "n_unique": int(s.nunique()),
                "null_rate": round(float(s.isna().mean()), 3),
            }
            if pd.api.types.is_numeric_dtype(s):
                non_null = s.dropna()
                if len(non_null) > 0:
                    mean_val = float(non_null.mean())
                    if not np.isnan(mean_val):
                        entry["mean_rounded"] = round(mean_val, 1)
            col_info[col] = entry

        return hashlib.sha256(
            json.dumps(col_info, sort_keys=True).encode()
        ).hexdigest()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _profile_column(self, col: str, series: pd.Series) -> ColumnProfile:
        dtype = infer_dtype(series)
        nullable = bool(series.isna().any())
        null_rate = float(series.isna().mean())

        cardinality: int | None
        if dtype in ("categorical", "boolean", "discrete", "text"):
            cardinality = int(series.nunique())
        else:
            cardinality = None

        hint = distribution_hint(series, dtype)

        return ColumnProfile(
            name=col,
            dtype=dtype,
            nullable=nullable,
            cardinality=cardinality,
            null_rate=null_rate,
            distribution_hint=hint,
        )
