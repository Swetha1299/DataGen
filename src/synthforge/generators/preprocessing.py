"""Encode/decode pipeline for all column types — implemented in Phase 1, Week 3.

Contract: decode(encode(df)) ≈ df for all column types in scope Section 2.1.
Tested via hypothesis property-based tests in tests/unit/test_preprocessing.py.
"""

import pandas as pd

from synthforge.core.schema import SchemaProfile


class Preprocessor:
    """Fit-transform-inverse_transform pipeline for tabular data.

    Column type handling (Phase 1, Week 3):
        continuous   — quantile normalisation → [0, 1]
        discrete     — same as continuous; round + cast on inverse
        categorical  — top-N vocab + __other__ bucket → one-hot
        boolean      — map to 0/1
        datetime     — days_since_epoch + sin/cos cyclical features
        nullable     — add {col}_missing indicator before encoding

    Vocabulary and normalisation stats are fitted on training data
    and serialised with the generator so generation is reproducible.
    """

    def fit(self, data: pd.DataFrame, schema: SchemaProfile) -> None:
        """Fit normalisation stats and vocabularies on *data*."""
        raise NotImplementedError("Preprocessor.fit() — implemented in Phase 1")

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Encode *data* into the numeric representation used by the generator."""
        raise NotImplementedError("Preprocessor.transform() — implemented in Phase 1")

    def fit_transform(self, data: pd.DataFrame, schema: SchemaProfile) -> pd.DataFrame:
        """Convenience wrapper: fit then transform."""
        self.fit(data, schema)
        return self.transform(data)

    def inverse_transform(self, encoded: pd.DataFrame) -> pd.DataFrame:
        """Decode generator output back to the original column space."""
        raise NotImplementedError(
            "Preprocessor.inverse_transform() — implemented in Phase 1"
        )
