"""Shared type aliases and Literal types used across all modules."""

from typing import Literal

# Column data type as understood by the generation engine
ColumnDtype = Literal["continuous", "discrete", "categorical", "boolean", "datetime", "text"]

# PII classification produced by the LLM PII detector
PIIType = Literal["direct_identifier", "quasi_identifier", "sensitive_attribute"]

# Differential privacy mechanism
PrivacyMechanism = Literal["dp_sgd", "pate", "none"]

# Generator name (must match a key registered in generators/registry.py)
GeneratorName = Literal["tvae", "ctgan", "auto"]

# Severity level used in semantic validation violations
SeverityLevel = Literal["low", "medium", "high"]
