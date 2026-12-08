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


class _TargetEncoder:
    """One label encoding for every dataset, fitted on the real labels.

    Encoding each dataset separately (the previous behaviour) gives the same
    class different integers whenever a class is missing from one dataset,
    so the model trained on synthetic data was scored against shifted labels.
    """

    def __init__(self, real_labels: pd.Series) -> None:
        self._enc = LabelEncoder().fit(real_labels.dropna().astype(str))
        self.n_classes = len(self._enc.classes_)

    def transform(self, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Return (labels, mask): rows with a null or unknown label are masked out."""
        s = y.astype(str)
        mask = y.notna().to_numpy() & s.isin(set(self._enc.classes_)).to_numpy()
        return self._enc.transform(s[mask]).astype(int), mask


def _train_eval(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
) -> float:
    """Train LightGBM, return ROC-AUC on the test set.

    Probabilities are placed in columns by class label (0..n_classes-1), so a
    class absent from the training data gets probability 0 rather than
    shifting the other columns.
    """
    if len(np.unique(y_test)) < 2:
        return 0.5  # degenerate: single class in test set
    if len(np.unique(y_train)) < 2:
        return 0.5  # cannot learn anything from a single class

    clf = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    clf.fit(x_train, y_train)
    raw = np.asarray(clf.predict_proba(x_test))
    proba = np.zeros((len(x_test), n_classes))
    proba[:, np.asarray(clf.classes_, dtype=int)] = raw

    if n_classes == 2:
        return float(roc_auc_score(y_test, proba[:, 1]))
    present = np.unique(y_test)
    sub = proba[:, present]
    sub = sub / np.clip(sub.sum(axis=1, keepdims=True), 1e-12, None)
    if len(present) == 2:
        return float(roc_auc_score(y_test == present[1], sub[:, 1]))
    # Multi-class: macro one-vs-rest over the classes present in the test set
    return float(
        roc_auc_score(y_test, sub, multi_class="ovr", average="macro", labels=present)
    )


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

        # Fit both encoders on real data only, then apply them to all three sets.
        enc = _FeatureEncoder()
        enc.fit_transform(real_train[feature_cols])
        target = _TargetEncoder(
            pd.concat([real_train[target_column], real_test[target_column]])
        )

        y_synth, m_synth = target.transform(synthetic_train[target_column])
        y_real_train, m_train = target.transform(real_train[target_column])
        y_test, m_test = target.transform(real_test[target_column])

        x_synth = enc.transform(synthetic_train[feature_cols])[m_synth]
        x_real_train = enc.transform(real_train[feature_cols])[m_train]
        x_test = enc.transform(real_test[feature_cols])[m_test]

        k = target.n_classes
        tstr_auc = _train_eval(x_synth, y_synth, x_test, y_test, k)
        trtr_auc = _train_eval(x_real_train, y_real_train, x_test, y_test, k)

        ratio = tstr_auc / trtr_auc if trtr_auc > 1e-6 else 0.0
        overall = min(ratio, 1.0)

        return UtilityMetrics(
            tstr_auc=tstr_auc,
            trtr_auc=trtr_auc,
            ratio=ratio,
            overall_score=overall,
            passed=ratio >= self._threshold,
        )
