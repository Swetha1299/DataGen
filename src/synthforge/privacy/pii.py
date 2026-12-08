"""Act on PII flags from the schema profile.

Columns flagged as **direct identifiers** (names, emails, account numbers)
identify a person on their own, and a generator has nothing useful to learn
from them. With ``pii_handling="surrogate"`` (the default) they are left out
of training entirely, and the output gets made-up placeholder values in the
same column with the same dtype family, so downstream schema checks still
see every column.

Quasi-identifiers and sensitive attributes stay in training: the model needs
them for utility, and differential privacy is what protects them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from synthforge.core.schema import SchemaProfile


@dataclass(frozen=True)
class SurrogateColumn:
    """A direct-identifier column replaced by placeholders in the output."""

    name: str
    pd_dtype: str


def direct_identifier_columns(data: pd.DataFrame, schema: SchemaProfile) -> list[SurrogateColumn]:
    """Return the columns of *data* that *schema* flags as direct identifiers."""
    flagged = {
        c.name for c in schema.columns if c.is_pii and c.pii_type == "direct_identifier"
    }
    return [SurrogateColumn(c, str(data[c].dtype)) for c in data.columns if c in flagged]


def surrogate_values(col: SurrogateColumn, n: int) -> pd.Series:
    """Placeholder values that carry no information about the real data.

    Integer columns get 1..n; everything else gets strings like
    ``"<email>_000001"``.
    """
    dtype = pd.api.types.pandas_dtype(col.pd_dtype)
    if pd.api.types.is_integer_dtype(dtype):
        return pd.Series(np.arange(1, n + 1), name=col.name).astype(dtype)
    labels = [f"<{col.name}>_{i:06d}" for i in range(1, n + 1)]
    return pd.Series(labels, name=col.name, dtype=object)
