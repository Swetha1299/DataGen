"""TVAE (Tabular Variational Autoencoder) generator — implemented in Phase 1."""

from pathlib import Path
from typing import Self

import pandas as pd

from synthforge.core.config import PrivacyConfig
from synthforge.core.exceptions import GeneratorNotFittedError
from synthforge.core.schema import SchemaProfile
from synthforge.generators.base import BaseGenerator


class TVAEGenerator(BaseGenerator):
    """TVAE with DP-SGD training via Opacus.

    Architecture and training loop implemented in Phase 1, Week 4-5.
    """

    def fit(
        self,
        data: pd.DataFrame,
        schema: SchemaProfile,
        privacy: PrivacyConfig,
    ) -> None:
        raise NotImplementedError("TVAEGenerator.fit() — implemented in Phase 1")

    def sample(self, n: int, seed: int) -> pd.DataFrame:
        if not self.is_fitted:
            raise GeneratorNotFittedError("Call fit() before sample()")
        raise NotImplementedError("TVAEGenerator.sample() — implemented in Phase 1")

    def save(self, path: Path) -> None:
        raise NotImplementedError("TVAEGenerator.save() — implemented in Phase 1")

    @classmethod
    def load(cls, path: Path) -> Self:
        raise NotImplementedError("TVAEGenerator.load() — implemented in Phase 1")
