"""Differentially private statistics used to fit the preprocessor.

The preprocessor needs a few facts about each column before training: which
categories exist and what range numbers or dates fall in. Learning these from
raw data without noise leaks individual records (a category held by one
person, one person's exact maximum salary). These helpers learn them under
differential privacy instead.

Neighbouring datasets differ by adding or removing one row, and each row
belongs to one person. Every helper below works on a single column, where one
row changes exactly one histogram count by 1 (L1 sensitivity 1).

- ``dp_numeric_bounds``   (ε, 0)-DP. Fixed, data-independent log-scale bins.
- ``dp_datetime_bounds``  (ε, 0)-DP. Fixed calendar-year bins.
- ``dp_categories``       (ε, δ)-DP. Stability-based histogram: the set of
                          possible categories is unknown, so a category held
                          by very few rows must be dropped with high
                          probability; δ bounds the chance it is not.

Noise is drawn from an unseeded generator (OS entropy) so it cannot be
reproduced from a public seed.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Log-scale magnitude bins for numeric bounds: [2^k, 2^(k+1)) for each k in
# this range, mirrored for negatives, plus one bin for values near zero.
_MIN_EXP: int = -20
_MAX_EXP: int = 60
# Calendar-year bins for datetime bounds, plus one underflow and one overflow bin.
_MIN_YEAR: int = 1800
_MAX_YEAR: int = 2200
# Target chance that some empty bin passes the threshold. Kept tiny: one
# false bin far from the data (e.g. 2^50) would stretch the range and ruin
# the column's scaling. The cost is that a bin needs roughly 19/ε rows to count.
_FALSE_BIN_RATE: float = 1e-6


def _rng() -> np.random.Generator:
    return np.random.default_rng()


def _laplace(counts: np.ndarray, epsilon: float, rng: np.random.Generator) -> np.ndarray:
    return counts + rng.laplace(0.0, 1.0 / epsilon, size=counts.shape)


def _selected_bins(noisy: np.ndarray, epsilon: float) -> np.ndarray:
    """Indices of bins whose noisy count clears a data-independent threshold.

    Falls back to the single largest noisy bin if none clears it. Both are
    post-processing of the noisy counts, so they cost no extra budget.
    """
    threshold = math.log(len(noisy) / _FALSE_BIN_RATE) / epsilon
    chosen = np.flatnonzero(noisy > threshold)
    if len(chosen) == 0:
        chosen = np.array([int(np.argmax(noisy))])
    return chosen


# ---------------------------------------------------------------------------
# Numeric bounds
# ---------------------------------------------------------------------------

_N_EXP = _MAX_EXP - _MIN_EXP + 1
# Bin layout: [neg k=_MAX_EXP .. neg k=_MIN_EXP] [zero] [pos k=_MIN_EXP .. pos k=_MAX_EXP]
_ZERO_BIN = _N_EXP


def _numeric_bin(values: np.ndarray) -> np.ndarray:
    mag = np.abs(values)
    exp = np.floor(np.log2(np.where(mag > 0, mag, 1.0))).astype(int)
    exp = np.clip(exp, _MIN_EXP, _MAX_EXP)
    near_zero = mag < 2.0**_MIN_EXP
    pos_idx = _ZERO_BIN + 1 + (exp - _MIN_EXP)
    neg_idx = _ZERO_BIN - 1 - (exp - _MIN_EXP)
    idx = np.where(values > 0, pos_idx, neg_idx)
    return np.where(near_zero, _ZERO_BIN, idx)


def _numeric_bin_edges(index: int) -> tuple[float, float]:
    if index == _ZERO_BIN:
        return (0.0, 0.0)
    if index > _ZERO_BIN:
        k = _MIN_EXP + (index - _ZERO_BIN - 1)
        return (2.0**k, 2.0 ** (k + 1))
    k = _MIN_EXP + (_ZERO_BIN - 1 - index)
    return (-(2.0 ** (k + 1)), -(2.0**k))


def dp_numeric_bounds(
    values: pd.Series, epsilon: float, rng: np.random.Generator | None = None
) -> tuple[float, float]:
    """Return (low, high) covering most of *values*, under (ε, 0)-DP.

    Bounds are powers of two (or 0), so they are loose by up to a factor of 2.
    Values in sparsely populated bins, such as a single outlier, are excluded.
    """
    rng = rng or _rng()
    arr = np.asarray(values.dropna().to_numpy(), dtype=float)
    counts = np.bincount(_numeric_bin(arr), minlength=2 * _N_EXP + 1).astype(float)
    chosen = _selected_bins(_laplace(counts, epsilon, rng), epsilon)
    edges = [_numeric_bin_edges(int(i)) for i in chosen]
    low = min(e[0] for e in edges)
    high = max(e[1] for e in edges)
    if high <= low:  # only the zero bin was selected
        high = low + 1.0
    return low, high


# ---------------------------------------------------------------------------
# Datetime bounds
# ---------------------------------------------------------------------------


def dp_datetime_bounds(
    values: pd.Series, epsilon: float, rng: np.random.Generator | None = None
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (start, end) year boundaries covering most of *values*, under (ε, 0)-DP."""
    rng = rng or _rng()
    years = pd.to_datetime(values.dropna()).dt.year.to_numpy(dtype=int)
    n_years = _MAX_YEAR - _MIN_YEAR + 1
    # index 0 = underflow, 1..n_years = years, n_years + 1 = overflow
    idx = np.clip(years - _MIN_YEAR + 1, 0, n_years + 1)
    counts = np.bincount(idx, minlength=n_years + 2).astype(float)
    chosen = _selected_bins(_laplace(counts, epsilon, rng), epsilon)
    first = int(np.clip(chosen.min(), 1, n_years)) - 1 + _MIN_YEAR
    last = int(np.clip(chosen.max(), 1, n_years)) - 1 + _MIN_YEAR
    return pd.Timestamp(year=first, month=1, day=1), pd.Timestamp(year=last + 1, month=1, day=1)


# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------


def dp_categories(
    values: pd.Series,
    epsilon: float,
    delta: float,
    max_categories: int,
    rng: np.random.Generator | None = None,
) -> list[str]:
    """Return the categories of *values* that are safe to release, under (ε, δ)-DP.

    Adds Laplace(1/ε) noise to each observed category's count and keeps those
    above 1 + ln(1/(2δ))/ε. A category held by one row is kept with
    probability at most δ. At most *max_categories* are returned, largest
    noisy count first; the result is sorted for a stable column order.
    """
    rng = rng or _rng()
    vc = values.dropna().astype(str).value_counts()
    if vc.empty:
        return []
    noisy = _laplace(vc.to_numpy(dtype=float), epsilon, rng)
    threshold = 1.0 + math.log(1.0 / (2.0 * delta)) / epsilon
    keep = noisy > threshold
    kept = sorted(zip(noisy[keep], vc.index[keep], strict=True), reverse=True)
    return sorted(str(name) for _, name in kept[:max_categories])
