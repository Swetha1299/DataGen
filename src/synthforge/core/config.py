"""Pydantic models for generation and privacy configuration."""

from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, Field, field_validator

from synthforge.core.schema import SchemaProfile
from synthforge.core.types import GeneratorName, PrivacyMechanism


class PrivacyConfig(BaseModel):
    """Differential privacy parameters for a generation run."""

    mechanism: PrivacyMechanism = "dp_sgd"
    epsilon: float = 10.0
    delta: float | None = None          # None → auto-computed as 1/n² at training time
    max_grad_norm: float = 1.0
    noise_multiplier: float | None = None  # None → auto-tuned by Opacus to hit target epsilon
    # Share of epsilon (and half of delta) spent on DP preprocessing statistics
    # (categories, value ranges); the rest goes to DP-SGD training.
    preprocessing_epsilon_fraction: float = 0.1
    # Public metadata: columns listed here cost no budget and get exact settings.
    public_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    public_categories: dict[str, list[str]] = Field(default_factory=dict)
    # Columns the schema flags as direct identifiers (pii_type="direct_identifier"):
    # "surrogate" leaves them out of training and fills the output with placeholders;
    # "keep" trains on them like any other column.
    pii_handling: Literal["surrogate", "keep"] = "surrogate"

    @field_validator("mechanism", mode="before")
    @classmethod
    def reject_unbuilt_mechanisms(cls, v: Any) -> Any:
        if v == "pate":
            raise ValueError(
                "mechanism 'pate' is not implemented (it never added noise); "
                "use 'dp_sgd', or 'none' for no differential privacy"
            )
        return v

    @field_validator("preprocessing_epsilon_fraction")
    @classmethod
    def fraction_in_open_unit_interval(cls, v: float) -> float:
        if not 0.0 < v < 1.0:
            raise ValueError("preprocessing_epsilon_fraction must be in (0, 1)")
        return v

    @field_validator("epsilon")
    @classmethod
    def epsilon_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("epsilon must be positive")
        return v

    @field_validator("max_grad_norm")
    @classmethod
    def grad_norm_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("max_grad_norm must be positive")
        return v


class GenerationConfig(BaseModel):
    """Full configuration for a single generation run.

    Pass to PipelineRunner.run() to execute the full pipeline.
    Serialise to YAML with to_yaml(); reload with from_yaml().
    """

    generator: GeneratorName = "auto"
    n_samples: int
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    seed: int = 42
    schema_profile: SchemaProfile | None = None  # None → run profiler before generation
    constraints: list[str] = Field(default_factory=list)
    # Generator training hyperparameters (passed through to the generator)
    epochs: int = 300
    batch_size: int = 500

    @field_validator("generator", mode="before")
    @classmethod
    def reject_unbuilt_generators(cls, v: Any) -> Any:
        if v == "ctgan":
            raise ValueError("generator 'ctgan' is not implemented; use 'tvae' or 'auto'")
        return v

    @field_validator("n_samples")
    @classmethod
    def n_samples_must_be_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("n_samples must be positive")
        return v

    def to_yaml(self, path: Path) -> None:
        """Serialise this config to a YAML file at *path*."""
        data = self.model_dump(mode="json")
        path.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False))

    @classmethod
    def from_yaml(cls, path: Path) -> "GenerationConfig":
        """Load a GenerationConfig from a YAML file."""
        raw: dict[str, Any] = cast(
            dict[str, Any], yaml.safe_load(path.read_text())
        )
        return cls.model_validate(raw)
