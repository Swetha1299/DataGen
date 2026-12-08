"""Tests for core Pydantic models: ColumnProfile, SchemaProfile, PrivacyConfig, GenerationConfig."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from synthforge.core.config import GenerationConfig, PrivacyConfig
from synthforge.core.schema import ColumnProfile, Relationship, SchemaProfile

# ---------------------------------------------------------------------------
# ColumnProfile
# ---------------------------------------------------------------------------


def test_column_profile_minimal() -> None:
    col = ColumnProfile(name="age", dtype="continuous", nullable=False)
    assert col.name == "age"
    assert col.dtype == "continuous"
    assert col.nullable is False


def test_column_profile_defaults() -> None:
    col = ColumnProfile(name="label", dtype="categorical", nullable=True)
    assert col.is_pii is False
    assert col.pii_type is None
    assert col.semantic_description == ""
    assert col.constraints == []
    assert col.distribution_hint is None
    assert col.null_rate == 0.0
    assert col.cardinality is None


def test_column_profile_with_pii() -> None:
    col = ColumnProfile(
        name="ssn",
        dtype="categorical",
        nullable=False,
        is_pii=True,
        pii_type="direct_identifier",
        semantic_description="Social Security Number",
    )
    assert col.is_pii is True
    assert col.pii_type == "direct_identifier"


def test_column_profile_invalid_dtype() -> None:
    with pytest.raises(ValidationError):
        ColumnProfile(name="x", dtype="unknown_type", nullable=False)  # type: ignore[arg-type]


def test_column_profile_with_constraints() -> None:
    col = ColumnProfile(
        name="amount",
        dtype="continuous",
        nullable=False,
        constraints=["amount > 0", "amount < 1000000"],
    )
    assert len(col.constraints) == 2


# ---------------------------------------------------------------------------
# SchemaProfile
# ---------------------------------------------------------------------------


def test_schema_profile_minimal() -> None:
    col = ColumnProfile(name="value", dtype="continuous", nullable=False)
    schema = SchemaProfile(columns=[col], row_count=1000)
    assert schema.row_count == 1000
    assert len(schema.columns) == 1


def test_schema_profile_column_names() -> None:
    cols = [
        ColumnProfile(name="a", dtype="continuous", nullable=False),
        ColumnProfile(name="b", dtype="categorical", nullable=True),
    ]
    schema = SchemaProfile(columns=cols, row_count=500)
    assert schema.column_names == ["a", "b"]


def test_schema_profile_get_column_found() -> None:
    col = ColumnProfile(name="age", dtype="continuous", nullable=False)
    schema = SchemaProfile(columns=[col], row_count=100)
    result = schema.get_column("age")
    assert result.name == "age"


def test_schema_profile_get_column_missing() -> None:
    col = ColumnProfile(name="age", dtype="continuous", nullable=False)
    schema = SchemaProfile(columns=[col], row_count=100)
    with pytest.raises(KeyError):
        schema.get_column("nonexistent")


def test_schema_profile_pii_columns() -> None:
    cols = [
        ColumnProfile(name="name", dtype="text", nullable=False, is_pii=True),
        ColumnProfile(name="amount", dtype="continuous", nullable=False, is_pii=False),
    ]
    schema = SchemaProfile(columns=cols, row_count=200)
    assert schema.pii_columns == ["name"]


def test_schema_profile_defaults() -> None:
    schema = SchemaProfile(columns=[], row_count=0)
    assert schema.relationships == []
    assert schema.sensitive_fields == []
    assert schema.generation_recommendations == {}


# ---------------------------------------------------------------------------
# PrivacyConfig
# ---------------------------------------------------------------------------


def test_privacy_config_defaults() -> None:
    cfg = PrivacyConfig()
    assert cfg.epsilon == 10.0
    assert cfg.mechanism == "dp_sgd"
    assert cfg.delta is None
    assert cfg.max_grad_norm == 1.0
    assert cfg.noise_multiplier is None


def test_privacy_config_strict() -> None:
    cfg = PrivacyConfig(epsilon=1.0)
    assert cfg.epsilon == 1.0


def test_privacy_config_invalid_epsilon() -> None:
    with pytest.raises(ValidationError):
        PrivacyConfig(epsilon=-1.0)


def test_privacy_config_invalid_grad_norm() -> None:
    with pytest.raises(ValidationError):
        PrivacyConfig(max_grad_norm=0.0)


# ---------------------------------------------------------------------------
# GenerationConfig
# ---------------------------------------------------------------------------


def test_generation_config_minimal() -> None:
    cfg = GenerationConfig(n_samples=1000)
    assert cfg.n_samples == 1000
    assert cfg.generator == "auto"
    assert cfg.seed == 42
    assert cfg.constraints == []
    assert cfg.schema_profile is None


def test_generation_config_invalid_n_samples() -> None:
    with pytest.raises(ValidationError):
        GenerationConfig(n_samples=0)


def test_generation_config_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = GenerationConfig(
        generator="tvae",
        n_samples=5000,
        privacy=PrivacyConfig(epsilon=5.0, max_grad_norm=0.5),
        seed=123,
        constraints=["amount > 0"],
    )
    yaml_path = tmp_path / "config.yaml"
    cfg.to_yaml(yaml_path)
    loaded = GenerationConfig.from_yaml(yaml_path)

    assert loaded.n_samples == cfg.n_samples
    assert loaded.generator == cfg.generator
    assert loaded.seed == cfg.seed
    assert loaded.privacy.epsilon == cfg.privacy.epsilon
    assert loaded.privacy.max_grad_norm == cfg.privacy.max_grad_norm
    assert loaded.constraints == cfg.constraints


def test_generation_config_yaml_file_is_readable(tmp_path: Path) -> None:
    cfg = GenerationConfig(n_samples=100)
    yaml_path = tmp_path / "config.yaml"
    cfg.to_yaml(yaml_path)
    content = yaml_path.read_text()
    assert "n_samples" in content
    assert "privacy" in content


# ---------------------------------------------------------------------------
# Relationship
# ---------------------------------------------------------------------------


def test_relationship_valid() -> None:
    rel = Relationship(
        columns=["signup_date", "last_purchase_date"],
        constraint_type="ordering",
        description="signup_date must precede last_purchase_date",
    )
    assert rel.constraint_type == "ordering"
    assert rel.formula is None


# ---------------------------------------------------------------------------
# Unbuilt options are rejected, not silently accepted (review item 17)
# ---------------------------------------------------------------------------


def test_pate_is_rejected() -> None:
    with pytest.raises(ValidationError, match="pate' is not implemented"):
        PrivacyConfig(mechanism="pate")  # type: ignore[arg-type]


def test_ctgan_is_rejected() -> None:
    with pytest.raises(ValidationError, match="ctgan' is not implemented"):
        GenerationConfig(generator="ctgan", n_samples=10)  # type: ignore[arg-type]


def test_pate_in_yaml_is_rejected(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("n_samples: 10\nprivacy:\n  mechanism: pate\n")
    with pytest.raises(ValidationError, match="pate"):
        GenerationConfig.from_yaml(cfg)
