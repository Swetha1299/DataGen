"""CTGAN (Conditional GAN) generator — implemented in Phase 1."""

from pathlib import Path
from typing import Self

import pandas as pd

from synthforge.core.config import PrivacyConfig
from synthforge.core.exceptions import GeneratorNotFittedError
from synthforge.core.schema import SchemaProfile
from synthforge.generators.base import BaseGenerator


class CTGANGenerator(BaseGenerator):
    """CTGAN with DP-SGD applied to the discriminator via Opacus.

    Architecture and training loop implemented in Phase 1, Week 5.
    See plan.md — Phase 1 Week 5 for known risk: GAN + DP-SGD instability.
    """

    def fit(
        self,
        data: pd.DataFrame,
        schema: SchemaProfile,
        privacy: PrivacyConfig,
    ) -> None:
        raise NotImplementedError("CTGANGenerator.fit() — implemented in Phase 1")

    def sample(self, n: int, seed: int) -> pd.DataFrame:
        if not self.is_fitted:
            raise GeneratorNotFittedError("Call fit() before sample()")
        raise NotImplementedError("CTGANGenerator.sample() — implemented in Phase 1")

    def save(self, path: Path) -> None:
        raise NotImplementedError("CTGANGenerator.save() — implemented in Phase 1")

    @classmethod
    def load(cls, path: Path) -> Self:
        raise NotImplementedError("CTGANGenerator.load() — implemented in Phase 1")
