"""TSTR (Train on Synthetic, Test on Real) utility scorer.

Trains LightGBM on synthetic data and evaluates on a held-out real test set.
Compares against TRTR (Train on Real, Test on Real) baseline.
Target ratio ≥ 0.85 (Goal G1 from scope doc).

The scorer is optional: if no real test set is provided, skip it and log
utility=None in the quality report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

from synthforge.quality.report import UtilityMetrics

# TSTR/TRTR ratio threshold for pass/fail
_UTILITY_THRESHOLD: float = 0.85


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------


class _FeatureEncoder:
    """Minimal encoder for TSTR: ordinal-encode categoricals, fill nulls."""

    def __init__(self) -> None:
        self._encoders: dict[str, LabelEncoder] = {}

    def fit_transform(self, data: pd.DataFrame) -> np.ndarray:
        return self._process(data, fit=True)

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        return self._process(data, fit=False)

    def _process(self, data: pd.DataFrame, fit: bool) -> np.ndarray:
        cols: list[np.ndarray] = []
        for col in data.columns:
            s = data[col]
            if pd.api.types.is_numeric_dtype(s):
                arr = s.fillna(s.median()).to_numpy(dtype=float)
                cols.append(arr.reshape(-1, 1))
            elif pd.api.types.is_datetime64_any_dtype(s):
                arr = np.array([
                    v.timestamp() if hasattr(v, "timestamp") else 0.0
                    for v in s.fillna(s.min())
                ], dtype=float)
                cols.append(arr.reshape(-1, 1))
            else:
                s_str = s.fillna("__na__").astype(str)
                if fit:
                    enc = LabelEncoder()
                    enc.fit(s_str)
                    self._encoders[col] = enc
                enc = self._encoders.get(col)
                if enc is None:
                    cols.append(np.zeros((len(s), 1)))
                    continue
                # Capture enc/known by value to avoid B023 loop-variable closure
                known = set(enc.classes_)
                fallback = enc.classes_[0]
                s_clean = s_str.apply(lambda v, _k=known, _f=fallback: v if v in _k else _f)
                cols.append(enc.transform(s_clean).astype(float).reshape(-1, 1))
        return np.hstack(cols) if cols else np.zeros((len(data), 1))


def _encode_target(y: pd.Series) -> np.ndarray:
    """Label-encode a target series to integer labels."""
    enc = LabelEncoder()
    return enc.fit_transform(y.fillna(y.mode().iloc[0]).astype(str))  # type: ignore[no-any-return]


def _train_eval(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    """Train LightGBM, return ROC-AUC on test set."""
    clf = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    clf.fit(x_train, y_train)
    if len(np.unique(y_test)) < 2:
        return 0.5  # degenerate: single class in test set
    proba = np.asarray(clf.predict_proba(x_test))
    if proba.shape[1] == 2:
        return float(roc_auc_score(y_test, proba[:, 1]))
    # Multi-class: macro OvR
    return float(roc_auc_score(y_test, proba, multi_class="ovr", average="macro"))


# ---------------------------------------------------------------------------
# UtilityScorer
# ---------------------------------------------------------------------------


class UtilityScorer:
    """Train-on-Synthetic / Test-on-Real utility evaluation.

    Parameters
    ----------
    passed_threshold:  Minimum TSTR/TRTR ratio to set passed=True (default 0.85).
    """

    def __init__(self, passed_threshold: float = _UTILITY_THRESHOLD) -> None:
        self._threshold = passed_threshold

    def score(
        self,
        synthetic_train: pd.DataFrame,
        real_train: pd.DataFrame,
        real_test: pd.DataFrame,
        target_column: str,
    ) -> UtilityMetrics:
        """Return TSTR utility metrics.

        Trains LightGBM on *synthetic_train* and on *real_train* separately,
        evaluates both on *real_test*, and returns the TSTR/TRTR AUC ratio.
        """
        feature_cols = [c for c in real_train.columns if c != target_column]

        enc = _FeatureEncoder()
        x_synth = enc.fit_transform(synthetic_train[feature_cols])
        y_synth = _encode_target(synthetic_train[target_column])

        x_real_train = enc.transform(real_train[feature_cols])
        y_real_train = _encode_target(real_train[target_column])

        x_test = enc.transform(real_test[feature_cols])
        y_test = _encode_target(real_test[target_column])

        tstr_auc = _train_eval(x_synth, y_synth, x_test, y_test)
        trtr_auc = _train_eval(x_real_train, y_real_train, x_test, y_test)

        ratio = tstr_auc / trtr_auc if trtr_auc > 1e-6 else 0.0
        overall = min(ratio, 1.0)

        return UtilityMetrics(
            tstr_auc=tstr_auc,
            trtr_auc=trtr_auc,
            ratio=ratio,
            overall_score=overall,
            passed=ratio >= self._threshold,
        )
