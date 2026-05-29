"""Helper functions for configuring DP-SGD mechanism parameters — Phase 1, Week 4."""

from synthforge.core.config import PrivacyConfig


def auto_tune_noise_multiplier(
    config: PrivacyConfig,
    dataset_size: int,
    batch_size: int,
    epochs: int,
) -> float:
    """Use Opacus to find the noise_multiplier that achieves target epsilon.

    Wraps opacus.privacy_engine.get_noise_multiplier().
    Implemented in Phase 1, Week 4.
    """
    raise NotImplementedError("auto_tune_noise_multiplier() — Phase 1")
