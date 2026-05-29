"""Abstract base class that every generator must implement."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

import pandas as pd

from synthforge.core.config import PrivacyConfig
from synthforge.core.schema import SchemaProfile


class BaseGenerator(ABC):
    """Contract for all synthetic data generators.

    Implementations: TVAEGenerator (Phase 1), CTGANGenerator (Phase 1).
    New generators can be added by subclassing and registering in registry.py.
    """

    # ------------------------------------------------------------------
    # Required interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(
        self,
        data: pd.DataFrame,
        schema: SchemaProfile,
        privacy: PrivacyConfig,
    ) -> None:
        """Train the generator on *data* under the given *privacy* config."""
        ...

    @abstractmethod
    def sample(self, n: int, seed: int) -> pd.DataFrame:
        """Return a DataFrame of *n* synthetic rows.

        *seed* must be honoured so that identical calls produce identical output.
        The caller is responsible for setting the global seed before calling;
        this parameter is an additional per-call seed for reproducibility.
        """
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Serialise the fitted generator to *path* (directory or file)."""
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> Self:
        """Load a fitted generator from *path*."""
        ...

    def __init__(self) -> None:
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Optional helpers with default implementations
    # ------------------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        """True once fit() has been called successfully."""
        return self._fitted

    def _mark_fitted(self) -> None:
        """Call at the end of fit() to flip is_fitted."""
        self._fitted = True
