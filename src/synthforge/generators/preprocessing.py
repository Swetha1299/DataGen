"""Encode/decode pipeline for all 7 tabular column types.

Contract (property-tested in tests/unit/test_preprocessing.py):
    preprocessor.fit(df, schema)
    decoded = preprocessor.inverse_transform(preprocessor.transform(df))
    # decoded ≈ df
    #   exact   — categorical, boolean, discrete (after rounding)
    #   ~exact  — continuous, datetime (quantile discretization error ≈ 1e-4)
    #   exact   — null positions always restored

Differential privacy (fit with ``dp=DPPreprocessing(...)``):
    Fitting learns categories and value ranges from the data. Without DP this
    is exact, so a category held by one person or one person's extreme value
    can reach the output. With DP:
      - categories come from a noisy, thresholded histogram (rare ones dropped)
        or from ``public_categories``;
      - numeric and date ranges come from noisy log-scale / calendar-year
        histograms or from ``public_bounds``, and values are scaled linearly
        within them instead of by a quantile transform fitted on raw values;
      - every column gets a missing-value indicator, so whether a column has
        nulls is not revealed;
      - null fill values use the range midpoint, not the data median.
    Round-trips are then approximate: values outside the range are clipped.
"""

import math
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from synthforge.core.schema import SchemaProfile
from synthforge.core.types import ColumnDtype
from synthforge.privacy.dp_stats import dp_categories, dp_datetime_bounds, dp_numeric_bounds

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAX_ONEHOT: int = 50       # columns above this use top-N + "other" bucketing
_N_QUANTILES: int = 1000    # max landmark count for QuantileTransformer
_OTHER: str = "other"       # catch-all bucket for rare / unseen category values
_MISSING_SUFFIX: str = "__missing"


# ---------------------------------------------------------------------------
# Internal state (one per source column)
# ---------------------------------------------------------------------------


@dataclass
class _ColState:
    """Fitted encoding state for one source column."""

    source: str
    dtype: ColumnDtype
    is_nullable: bool
    encoded_cols: list[str] = field(default_factory=list)

    # continuous / discrete
    qt: QuantileTransformer | None = None
    pd_dtype: str = "float64"
    disc_min: int | None = None
    disc_max: int | None = None

    # categorical / boolean
    vocab: list[str] = field(default_factory=list)

    # datetime
    dt_ref: float = 0.0       # Unix timestamp (float seconds) of reference point
    dt_scale: float = 1.0     # total time range in seconds
    dt_has_time: bool = False  # True → include hour cyclical features

    # null fill
    null_fill_num: float = 0.0   # fill for numeric/datetime nulls
    null_fill_cat: str = _OTHER  # fill for categorical/boolean nulls

    # DP mode: linear scaling between bounds instead of a quantile transform
    linear: bool = False
    lin_lo: float = 0.0
    lin_hi: float = 1.0


@dataclass(frozen=True)
class DPPreprocessing:
    """Privacy budget and public metadata for fitting the preprocessor.

    epsilon, delta:      Total budget for all preprocessing statistics. It is
                         split evenly across the columns that need one.
    public_bounds:       {column: (low, high)} for numeric columns. Known
                         ranges cost no budget and give tighter scaling.
    public_categories:   {column: [values]} for categorical/boolean columns.
    """

    epsilon: float
    delta: float
    public_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    public_categories: dict[str, list[str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _infer_dtype(series: pd.Series) -> ColumnDtype:
    """Infer ColumnDtype from pandas dtype when SchemaProfile is absent."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "discrete"
    if pd.api.types.is_float_dtype(series):
        return "continuous"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


def _cyclical_encode(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (sin, cos) pair encoding *values* with the given *period*."""
    angle = 2.0 * math.pi * values / period
    return np.sin(angle), np.cos(angle)


def _linear_encode(state: "_ColState", values: np.ndarray) -> np.ndarray:
    span = state.lin_hi - state.lin_lo
    return ((values - state.lin_lo) / span).clip(0.0, 1.0)


def _linear_decode(state: "_ColState", encoded: np.ndarray) -> np.ndarray:
    return state.lin_lo + encoded * (state.lin_hi - state.lin_lo)


def _make_qt(n_samples: int) -> QuantileTransformer:
    return QuantileTransformer(
        output_distribution="uniform",
        n_quantiles=min(n_samples, _N_QUANTILES),
        random_state=0,
    )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class Preprocessor:
    """Fit-transform-inverse_transform pipeline for mixed-type tabular data.

    Handles all column types from scope Section 2.1:
        continuous   — QuantileTransformer → [0, 1]
        discrete     — same; round + clip on inverse
        categorical  — top-N vocab + "other" catch-all → one-hot
        boolean      — 0/1 binary (treated as 2-category categorical)
        datetime     — normalised epoch + sin/cos cyclical features
        nullable     — adds a {col}__missing binary indicator column
        text         — excluded with a UserWarning

    The fitted state is fully serialisable via save()/load() (pickle-based)
    so generators can persist the preprocessor alongside their model weights.
    """

    def __init__(self, max_onehot: int = _MAX_ONEHOT) -> None:
        self._max_onehot = max_onehot
        self._states: list[_ColState] = []
        self._input_cols: list[str] = []
        self._fitted: bool = False
        self._dp: DPPreprocessing | None = None
        self._dp_eps_col: float = 0.0
        self._dp_delta_col: float = 0.0
        self.dp_epsilon_spent: float = 0.0
        self.dp_delta_spent: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        schema: SchemaProfile,
        dp: DPPreprocessing | None = None,
    ) -> None:
        """Learn encoding state from *data* guided by *schema*.

        With *dp*, every statistic taken from *data* is differentially
        private; ``dp_epsilon_spent`` / ``dp_delta_spent`` report the budget used.
        """
        self._states = []
        self._input_cols = list(data.columns)
        self._dp = dp
        self.dp_epsilon_spent = 0.0
        self.dp_delta_spent = 0.0

        dtypes: dict[str, ColumnDtype] = {}
        nullable: dict[str, bool] = {}
        for col in data.columns:
            try:
                profile = schema.get_column(col)
                dtypes[col] = profile.dtype
                nullable[col] = profile.nullable
            except KeyError:
                dtypes[col] = _infer_dtype(data[col])
                nullable[col] = bool(data[col].isna().any())
            # If data has nulls but schema says non-nullable, promote silently.
            if dp is not None or data[col].isna().any():
                nullable[col] = True

        if dp is not None:
            needs = [c for c in data.columns if self._needs_dp_stat(c, dtypes[c], data[c], dp)]
            n_cat = sum(1 for c in needs if dtypes[c] in ("categorical", "boolean"))
            if needs:
                self._dp_eps_col = dp.epsilon / len(needs)
                self.dp_epsilon_spent = dp.epsilon
            if n_cat:
                self._dp_delta_col = dp.delta / n_cat
                self.dp_delta_spent = dp.delta

        for col in data.columns:
            self._states.append(self._fit_column(col, data[col], dtypes[col], nullable[col]))

        self._fitted = True

    @staticmethod
    def _needs_dp_stat(
        col: str, dtype: ColumnDtype, series: pd.Series, dp: DPPreprocessing
    ) -> bool:
        """True if fitting *col* reads the data (and so spends privacy budget)."""
        if dtype == "text":
            return False
        if dtype in ("continuous", "discrete"):
            return col not in dp.public_bounds
        if dtype == "boolean" and pd.api.types.is_bool_dtype(series):
            return False  # domain {False, True} is public
        if dtype in ("categorical", "boolean"):
            return col not in dp.public_categories
        return True  # datetime

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Encode *data* into the numeric representation used by generators."""
        self._assert_fitted()
        parts = [self._transform_column(s, data[s.source]) for s in self._states]
        # Filter out empty frames (text columns)
        parts = [p for p in parts if not p.empty]
        if not parts:
            return pd.DataFrame(index=data.index)
        return pd.concat(parts, axis=1).reset_index(drop=True)

    def fit_transform(
        self,
        data: pd.DataFrame,
        schema: SchemaProfile,
        dp: DPPreprocessing | None = None,
    ) -> pd.DataFrame:
        self.fit(data, schema, dp=dp)
        return self.transform(data)

    def inverse_transform(self, encoded: pd.DataFrame) -> pd.DataFrame:
        """Decode generator output back to the original column space."""
        self._assert_fitted()
        result: dict[str, pd.Series] = {}
        for state in self._states:
            result[state.source] = self._inverse_column(state, encoded)
        return pd.DataFrame(result)[self._input_cols]

    @property
    def encoded_dim(self) -> int:
        """Total number of columns in the encoded representation."""
        return sum(len(s.encoded_cols) for s in self._states)

    @property
    def encoded_columns(self) -> list[str]:
        """Ordered list of all encoded column names."""
        return [c for s in self._states for c in s.encoded_cols]

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: Path) -> "Preprocessor":
        obj: Any = pickle.loads(path.read_bytes())
        if not isinstance(obj, cls):
            raise TypeError(f"Expected Preprocessor, got {type(obj)}")
        return obj

    # ------------------------------------------------------------------
    # Fit helpers
    # ------------------------------------------------------------------

    def _fit_column(
        self,
        col: str,
        series: pd.Series,
        dtype: ColumnDtype,
        is_nullable: bool,
    ) -> _ColState:
        state = _ColState(source=col, dtype=dtype, is_nullable=is_nullable)

        if dtype == "text":
            warnings.warn(
                f"Column '{col}' has dtype 'text' and will be excluded from generation.",
                UserWarning,
                stacklevel=4,
            )
            return state  # encoded_cols stays empty → skipped in transform

        # Nullable: prepend the missing indicator column.
        if is_nullable:
            state.encoded_cols.append(f"{col}{_MISSING_SUFFIX}")

        non_null = series.dropna()

        if dtype == "continuous":
            self._fit_continuous(col, non_null.astype(float), state)
        elif dtype == "discrete":
            self._fit_discrete(col, non_null, state)
        elif dtype == "boolean":
            self._fit_boolean(col, series, state)
        elif dtype == "categorical":
            self._fit_categorical(col, series, state)
        elif dtype == "datetime":
            self._fit_datetime(col, pd.to_datetime(non_null), state)

        return state

    def _dp_bounds(self, col: str, non_null: pd.Series) -> tuple[float, float]:
        assert self._dp is not None
        if col in self._dp.public_bounds:
            lo, hi = self._dp.public_bounds[col]
            return float(lo), float(hi)
        return dp_numeric_bounds(non_null, self._dp_eps_col)

    def _fit_linear(self, col: str, non_null: pd.Series, state: _ColState) -> None:
        """DP mode for continuous/discrete: linear scaling within DP bounds."""
        lo, hi = self._dp_bounds(col, non_null)
        if hi <= lo:
            hi = lo + 1.0
        state.linear = True
        state.lin_lo, state.lin_hi = lo, hi
        state.null_fill_num = (lo + hi) / 2.0
        state.qt = None

    def _fit_continuous(self, col: str, non_null: pd.Series, state: _ColState) -> None:
        state.pd_dtype = str(non_null.dtype)
        if self._dp is not None:
            self._fit_linear(col, non_null, state)
            state.encoded_cols.append(col)
            return
        state.null_fill_num = float(non_null.median()) if len(non_null) else 0.0

        if non_null.nunique() <= 1:
            # Degenerate column — constant value; encode as 0.5 always.
            state.qt = None
        else:
            qt = _make_qt(len(non_null))
            qt.fit(non_null.to_numpy(dtype=float).reshape(-1, 1))
            state.qt = qt

        state.encoded_cols.append(col)

    def _fit_discrete(self, col: str, non_null: pd.Series, state: _ColState) -> None:
        as_float = non_null.astype(float)
        state.pd_dtype = str(non_null.dtype)
        if self._dp is not None:
            self._fit_linear(col, as_float, state)
            state.disc_min = math.ceil(state.lin_lo)
            state.disc_max = max(math.floor(state.lin_hi), state.disc_min)
            state.null_fill_num = float(round(state.null_fill_num))
            state.encoded_cols.append(col)
            return
        state.disc_min = int(non_null.min()) if len(non_null) else 0
        state.disc_max = int(non_null.max()) if len(non_null) else 0
        state.null_fill_num = float(int(non_null.median())) if len(non_null) else 0.0

        if non_null.nunique() <= 1:
            state.qt = None
        else:
            qt = _make_qt(len(non_null))
            qt.fit(as_float.to_numpy(dtype=float).reshape(-1, 1))
            state.qt = qt

        state.encoded_cols.append(col)

    def _fit_categorical(self, col: str, series: pd.Series, state: _ColState) -> None:
        state.pd_dtype = str(series.dtype)
        non_null_str = series.dropna().astype(str)

        if self._dp is not None:
            top = self._dp_vocab(col, non_null_str)
        else:
            vc = non_null_str.value_counts()
            if len(vc) <= self._max_onehot:
                top = sorted(vc.index.tolist())
            else:
                top = vc.head(self._max_onehot).index.tolist()

        vocab = top + [_OTHER]
        state.vocab = vocab
        state.null_fill_cat = _OTHER

        for v in vocab:
            state.encoded_cols.append(f"{col}__{v}")

    def _fit_boolean(self, col: str, series: pd.Series, state: _ColState) -> None:
        state.pd_dtype = str(series.dtype)
        # Represent as 2-category categorical with string labels.
        # This handles both bool (True/False) and int-encoded booleans (0/1).
        non_null_str = series.dropna().astype(str)
        if self._dp is not None and pd.api.types.is_bool_dtype(series):
            unique = ["False", "True"]  # public domain, no budget needed
        elif self._dp is not None:
            unique = self._dp_vocab(col, non_null_str)
        else:
            unique = sorted(non_null_str.unique().tolist())
        vocab = unique + [_OTHER]
        state.vocab = vocab
        state.null_fill_cat = _OTHER

        for v in vocab:
            state.encoded_cols.append(f"{col}__{v}")

    def _dp_vocab(self, col: str, non_null_str: pd.Series) -> list[str]:
        assert self._dp is not None
        if col in self._dp.public_categories:
            return sorted({str(v) for v in self._dp.public_categories[col]} - {_OTHER})
        cats = dp_categories(
            non_null_str, self._dp_eps_col, self._dp_delta_col, self._max_onehot
        )
        return [c for c in cats if c != _OTHER]

    def _fit_datetime(self, col: str, non_null: pd.Series, state: _ColState) -> None:
        # Strip timezone if present.
        if hasattr(non_null.dt, "tz") and non_null.dt.tz is not None:
            non_null = non_null.dt.tz_localize(None)

        if self._dp is not None:
            start, end = dp_datetime_bounds(non_null, self._dp_eps_col)
            state.dt_ref = start.timestamp()
            state.dt_scale = max((end - start).total_seconds(), 1.0)
            state.dt_has_time = True  # deciding from data would reveal a bit
            state.linear = True
            state.qt = None
            state.null_fill_num = 0.0  # same as non-DP: nulls map to the epoch, then clip
            state.encoded_cols.extend([
                f"{col}__epoch",
                f"{col}__dow_sin", f"{col}__dow_cos",
                f"{col}__month_sin", f"{col}__month_cos",
                f"{col}__hour_sin", f"{col}__hour_cos",
            ])
            return

        ref = non_null.min()
        state.dt_ref = ref.timestamp()
        total_seconds = (non_null.max() - ref).total_seconds()
        state.dt_scale = max(total_seconds, 1.0)
        state.dt_has_time = (
            non_null.dt.hour.nunique() > 1 or non_null.dt.minute.nunique() > 1
        )

        # Fit QuantileTransformer on normalised seconds in [0, 1].
        seconds_norm = (
            (non_null - ref).dt.total_seconds() / state.dt_scale
        ).values.reshape(-1, 1)

        if len(seconds_norm) > 1 and non_null.nunique() > 1:
            qt = _make_qt(len(seconds_norm))
            qt.fit(seconds_norm)
            state.qt = qt
        else:
            state.qt = None

        state.null_fill_num = 0.0  # map nulls to reference point

        state.encoded_cols.extend([
            f"{col}__epoch",
            f"{col}__dow_sin", f"{col}__dow_cos",
            f"{col}__month_sin", f"{col}__month_cos",
        ])
        if state.dt_has_time:
            state.encoded_cols.extend([f"{col}__hour_sin", f"{col}__hour_cos"])

    # ------------------------------------------------------------------
    # Transform helpers
    # ------------------------------------------------------------------

    def _transform_column(self, state: _ColState, series: pd.Series) -> pd.DataFrame:
        if not state.encoded_cols:   # text column
            return pd.DataFrame()

        buf: dict[str, np.ndarray] = {}

        # --- Nullable: emit missing indicator and fill NaN ---
        if state.is_nullable:
            buf[f"{state.source}{_MISSING_SUFFIX}"] = series.isna().to_numpy(dtype=float)
            if state.dtype in ("continuous", "discrete", "datetime"):
                series = series.fillna(state.null_fill_num)
            else:
                series = series.fillna(state.null_fill_cat)

        if state.dtype == "continuous":
            self._transform_continuous(state, series, buf)
        elif state.dtype == "discrete":
            self._transform_discrete(state, series, buf)
        elif state.dtype in ("categorical", "boolean"):
            self._transform_categorical(state, series, buf)
        elif state.dtype == "datetime":
            self._transform_datetime(state, series, buf)

        return pd.DataFrame(buf)

    def _transform_continuous(
        self, state: _ColState, series: pd.Series, buf: dict[str, np.ndarray]
    ) -> None:
        vals = series.to_numpy(dtype=float).reshape(-1, 1)
        if state.linear:
            buf[state.source] = _linear_encode(state, vals.ravel())
        elif state.qt is None:
            buf[state.source] = np.full(len(vals), 0.5)
        else:
            buf[state.source] = state.qt.transform(vals).ravel()

    def _transform_discrete(
        self, state: _ColState, series: pd.Series, buf: dict[str, np.ndarray]
    ) -> None:
        vals = series.to_numpy(dtype=float).reshape(-1, 1)
        if state.linear:
            buf[state.source] = _linear_encode(state, vals.ravel())
        elif state.qt is None:
            buf[state.source] = np.full(len(vals), 0.5)
        else:
            buf[state.source] = state.qt.transform(vals).ravel()

    def _transform_categorical(
        self, state: _ColState, series: pd.Series, buf: dict[str, np.ndarray]
    ) -> None:
        str_vals: np.ndarray = series.astype(str).to_numpy()
        vocab_set = set(state.vocab) - {_OTHER}

        for v in state.vocab[:-1]:  # everything except "other"
            buf[f"{state.source}__{v}"] = (str_vals == v).astype(float)

        # "other": any value not in the non-other vocab
        buf[f"{state.source}__{_OTHER}"] = np.array(
            [s not in vocab_set for s in str_vals], dtype=float
        )

    def _transform_datetime(
        self, state: _ColState, series: pd.Series, buf: dict[str, np.ndarray]
    ) -> None:
        dt = pd.to_datetime(series)
        if hasattr(dt.dt, "tz") and dt.dt.tz is not None:
            dt = dt.dt.tz_localize(None)

        ref = pd.to_datetime(state.dt_ref, unit="s")
        seconds_norm = (
            (dt - ref).dt.total_seconds() / state.dt_scale
        ).to_numpy(dtype=float).reshape(-1, 1)

        if state.linear:
            buf[f"{state.source}__epoch"] = seconds_norm.ravel().clip(0.0, 1.0)
        elif state.qt is None:
            buf[f"{state.source}__epoch"] = np.full(len(dt), 0.5)
        else:
            buf[f"{state.source}__epoch"] = state.qt.transform(
                seconds_norm.clip(0.0, 1.0)
            ).ravel()

        dow = dt.dt.dayofweek.to_numpy(dtype=float)
        sin_dow, cos_dow = _cyclical_encode(dow, 7.0)
        buf[f"{state.source}__dow_sin"] = sin_dow
        buf[f"{state.source}__dow_cos"] = cos_dow

        month = (dt.dt.month.to_numpy(dtype=int) - 1).astype(float)  # 0-indexed
        sin_month, cos_month = _cyclical_encode(month, 12.0)
        buf[f"{state.source}__month_sin"] = sin_month
        buf[f"{state.source}__month_cos"] = cos_month

        if state.dt_has_time:
            hour = dt.dt.hour.to_numpy(dtype=float)
            sin_hour, cos_hour = _cyclical_encode(hour, 24.0)
            buf[f"{state.source}__hour_sin"] = sin_hour
            buf[f"{state.source}__hour_cos"] = cos_hour

    # ------------------------------------------------------------------
    # Inverse transform helpers
    # ------------------------------------------------------------------

    def _inverse_column(self, state: _ColState, encoded: pd.DataFrame) -> pd.Series:
        if not state.encoded_cols:  # text column
            return pd.Series([None] * len(encoded), name=state.source, dtype=object)

        n = len(encoded)
        missing_mask: np.ndarray | None = None

        if state.is_nullable:
            miss_col = f"{state.source}{_MISSING_SUFFIX}"
            missing_mask = np.asarray(encoded[miss_col].to_numpy(), dtype=float) > 0.5

        if state.dtype == "continuous":
            result = self._inverse_continuous(state, encoded)
        elif state.dtype == "discrete":
            result = self._inverse_discrete(state, encoded)
        elif state.dtype in ("categorical", "boolean"):
            result = self._inverse_categorical(state, encoded)
        elif state.dtype == "datetime":
            result = self._inverse_datetime(state, encoded)
        else:
            result = pd.Series([None] * n, name=state.source, dtype=object)

        if missing_mask is not None and missing_mask.any():
            result = result.astype(object)
            result.iloc[missing_mask] = np.nan

        return result

    def _inverse_continuous(self, state: _ColState, encoded: pd.DataFrame) -> pd.Series:
        vals = (
            np.asarray(encoded[state.source].to_numpy(), dtype=float)
            .clip(0.0, 1.0)
            .reshape(-1, 1)
        )
        if state.linear:
            decoded = _linear_decode(state, vals.ravel())
        elif state.qt is None:
            decoded = np.full(len(vals), state.null_fill_num)
        else:
            decoded = state.qt.inverse_transform(vals).ravel()
        return pd.Series(decoded.astype(float), name=state.source)

    def _inverse_discrete(self, state: _ColState, encoded: pd.DataFrame) -> pd.Series:
        vals = (
            np.asarray(encoded[state.source].to_numpy(), dtype=float)
            .clip(0.0, 1.0)
            .reshape(-1, 1)
        )
        if state.linear:
            decoded_int = np.round(_linear_decode(state, vals.ravel())).astype(int)
            decoded_int = np.clip(decoded_int, state.disc_min, state.disc_max)
        elif state.qt is None:
            decoded_int = np.full(len(vals), int(state.null_fill_num), dtype=int)
        else:
            decoded_f = state.qt.inverse_transform(vals).ravel()
            decoded_int = np.round(decoded_f).astype(int)
            decoded_int = np.clip(decoded_int, state.disc_min, state.disc_max)
        return pd.Series(decoded_int, name=state.source, dtype=state.pd_dtype)

    def _inverse_categorical(self, state: _ColState, encoded: pd.DataFrame) -> pd.Series:
        onehot_cols = [c for c in state.encoded_cols if not c.endswith(_MISSING_SUFFIX)]
        onehot = encoded[onehot_cols].to_numpy(dtype=float)
        argmax = np.argmax(onehot, axis=1)
        vocab_arr = np.array(state.vocab)
        decoded_str = vocab_arr[argmax]

        if state.dtype == "boolean":
            # Convert string representation back to original dtype.
            if state.pd_dtype == "bool":
                result = pd.Series(decoded_str == "True", name=state.source)
            else:
                # int-encoded booleans ("0" / "1")
                try:
                    result = pd.Series(
                        decoded_str.astype(int), name=state.source, dtype=state.pd_dtype
                    )
                except (ValueError, TypeError):
                    result = pd.Series(decoded_str == "True", name=state.source)
        else:
            result = pd.Series(decoded_str, name=state.source, dtype=state.pd_dtype)

        return result

    def _inverse_datetime(self, state: _ColState, encoded: pd.DataFrame) -> pd.Series:
        epoch_col = f"{state.source}__epoch"
        epoch_vals = (
            np.asarray(encoded[epoch_col].to_numpy(), dtype=float)
            .clip(0.0, 1.0)
            .reshape(-1, 1)
        )
        if state.linear:
            seconds_norm = epoch_vals.ravel()
        elif state.qt is None:
            seconds_norm = np.zeros(len(epoch_vals))
        else:
            seconds_norm = state.qt.inverse_transform(epoch_vals).ravel()

        seconds = seconds_norm * state.dt_scale
        ref = pd.to_datetime(state.dt_ref, unit="s")
        dt_vals = ref + pd.to_timedelta(seconds, unit="s")
        return pd.Series(dt_vals, name=state.source)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _assert_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Preprocessor is not fitted. Call fit() first.")
