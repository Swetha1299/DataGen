"""Privacy risk scorer: DCR (Distance to Closest Record) and a real-vs-synthetic detection AUC.

DCR:  For each synthetic row, find the nearest real training row (L2 distance).
      Low 5th-percentile DCR → memorisation risk.

Detection: train LightGBM to distinguish real rows from synthetic rows.
      AUC ≤ 0.55 → passes (near random guessing). This is NOT a membership
      inference attack: it never asks whether a specific training record was
      used, so a low AUC does not show resistance to membership inference.

Both run on a bounded sample to keep compute manageable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from synthforge.quality.report import PrivacyMetrics

# DCR p5 below this threshold is flagged as memorisation risk
_DCR_THRESHOLD: float = 0.05
# Detection AUC above this is flagged as privacy risk
_DETECTION_AUC_THRESHOLD: float = 0.55


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------


class _NumericTransformer:
    """Encode all columns to float and scale to [0,1] using real data statistics."""

    def __init__(self) -> None:
        self._encoders: dict[str, LabelEncoder] = {}
        self._scaler = MinMaxScaler()

    def fit_transform(self, real: pd.DataFrame) -> np.ndarray:
        arr = self._encode(real, fit=True)
        return self._scaler.fit_transform(arr)  # type: ignore[no-any-return]

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        arr = self._encode(df, fit=False)
        # Clip to [0,1] range (generated values may be out-of-distribution)
        return self._scaler.transform(arr).clip(0.0, 1.0)  # type: ignore[no-any-return]

    def _encode(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        cols: list[np.ndarray] = []
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                arr = s.fillna(0.0).to_numpy(dtype=float)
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
                else:
                    enc = self._encoders.get(col)
                    if enc is None:
                        cols.append(np.zeros((len(s), 1)))
                        continue
                    # Handle unseen categories — capture enc/known by value
                    known = set(enc.classes_)
                    fallback = enc.classes_[0]
                    s_str = s_str.apply(lambda v, _k=known, _f=fallback: v if v in _k else _f)
                transformed = enc.transform(s_str).astype(float)
                cols.append(transformed.reshape(-1, 1))

        if not cols:
            return np.zeros((len(df), 1))
        return np.hstack(cols)


# ---------------------------------------------------------------------------
# DCR
# ---------------------------------------------------------------------------


def compute_dcr(real: np.ndarray, synthetic: np.ndarray) -> np.ndarray:
    """Return L2 distance to the nearest real record for each synthetic row."""
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean", algorithm="ball_tree")
    nn.fit(real)
    distances, _ = nn.kneighbors(synthetic)
    return distances.ravel()  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Real-vs-synthetic detection
# ---------------------------------------------------------------------------


def compute_detection_auc(real: np.ndarray, synthetic: np.ndarray) -> float:
    """AUC of a LightGBM classifier that tells real rows from synthetic rows.

    Trains a binary classifier to distinguish real (label=1) from synthetic
    (label=0). AUC near 0.5 → indistinguishable → good privacy.
    """
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    n = min(len(real), len(synthetic))
    features = np.vstack([real[:n], synthetic[:n]])
    labels = np.array([1] * n + [0] * n)

    clf = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs: list[float] = []
    for train_idx, val_idx in cv.split(features, labels):
        clf.fit(features[train_idx], labels[train_idx])
        proba = np.asarray(clf.predict_proba(features[val_idx]))[:, 1]
        aucs.append(float(roc_auc_score(labels[val_idx], proba)))

    return float(np.mean(aucs))


# Deprecated name kept for existing callers.
compute_mia_auc = compute_detection_auc


# ---------------------------------------------------------------------------
# PrivacyRiskScorer
# ---------------------------------------------------------------------------


class PrivacyRiskScorer:
    """Assess memorisation (DCR) and real-vs-synthetic detectability.

    Parameters
    ----------
    sample_size:       Max rows used for DCR and detection (caps compute cost).
    dcr_threshold:     DCR p5 below this → flagged as memorisation risk.
    detection_threshold: Detection AUC above this → flagged as privacy risk.
    """

    def __init__(
        self,
        sample_size: int = 10_000,
        dcr_threshold: float = _DCR_THRESHOLD,
        detection_threshold: float = _DETECTION_AUC_THRESHOLD,
    ) -> None:
        self._sample_size = sample_size
        self._dcr_threshold = dcr_threshold
        self._detection_threshold = detection_threshold

    def score(
        self,
        real_train: pd.DataFrame,
        synthetic: pd.DataFrame,
    ) -> PrivacyMetrics:
        """Return privacy risk metrics.

        *real_train* — the data used to train the generator.
        *synthetic*  — the generated output.
        """
        # --- Encode to normalised numeric arrays ---
        transformer = _NumericTransformer()
        real_num = transformer.fit_transform(real_train)
        synth_num = transformer.transform(synthetic)

        # --- Sample to bound compute ---
        n = min(self._sample_size, len(real_num), len(synth_num))
        rng = np.random.default_rng(42)
        real_idx = rng.choice(len(real_num), n, replace=False)
        synth_idx = rng.choice(len(synth_num), n, replace=False)
        real_s = real_num[real_idx]
        synth_s = synth_num[synth_idx]

        # --- DCR ---
        dcr = compute_dcr(real_s, synth_s)
        dcr_p5 = float(np.percentile(dcr, 5))
        dcr_mean = float(dcr.mean())
        dcr_passed = dcr_p5 > self._dcr_threshold

        # --- Detection ---
        detection_auc = compute_detection_auc(real_s, synth_s)
        detection_passed = detection_auc <= self._detection_threshold

        # --- Composite privacy score ---
        # Higher = more private
        # detection component peaks at 1.0 when AUC = 0.5
        detection_component = max(0.0, 1.0 - 2 * abs(detection_auc - 0.5))
        dcr_component = min(dcr_p5 / 0.3, 1.0)                    # saturates at DCR=0.3
        overall = 0.6 * detection_component + 0.4 * dcr_component

        return PrivacyMetrics(
            dcr_p5=dcr_p5,
            dcr_mean=dcr_mean,
            dcr_passed=dcr_passed,
            detection_auc=detection_auc,
            detection_passed=detection_passed,
            sample_size_used=n,
            overall_score=overall,
            passed=dcr_passed and detection_passed,
        )
