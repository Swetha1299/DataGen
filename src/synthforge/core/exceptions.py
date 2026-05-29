"""Exception hierarchy for SynthForge.

Hard failures (SynthForgeError subclasses) stop execution immediately.
Soft warnings (UserWarning subclasses) are logged and execution continues.
"""


# ---------------------------------------------------------------------------
# Hard failures — always re-raised; execution cannot continue
# ---------------------------------------------------------------------------


class SynthForgeError(Exception):
    """Base class for all SynthForge hard failures."""


class PrivacyBudgetExceeded(SynthForgeError):
    """Raised before training when the requested ε cannot be met.

    The DP accountant validates the budget before any data is touched.
    If the requested epsilon would be exceeded by the chosen training
    configuration, this exception is raised and no model is trained.
    """


class SchemaComplianceError(SynthForgeError):
    """Raised post-generation when the synthetic output violates the schema contract.

    Checked before writing the SyntheticDataPackage: column names, dtypes,
    nullable status, and row count must exactly match the input schema.
    """


class MemorizationDetected(SynthForgeError):
    """Raised when an exact real record is found in the synthetic output.

    The output guarantee "no real records leaked" is a hard gate. If any
    synthetic row is an exact match for a training row, this exception
    is raised and the package is not written.
    """


class GeneratorNotFittedError(SynthForgeError):
    """Raised when sample() is called on an unfitted generator."""


class UnknownGeneratorError(SynthForgeError):
    """Raised when the registry is asked for a generator name it doesn't know."""


# ---------------------------------------------------------------------------
# Soft warnings — logged; execution continues with degraded behaviour
# ---------------------------------------------------------------------------


class GenerationQualityWarning(UserWarning):
    """Emitted when quality metrics fall below configured thresholds.

    The package is still written, but pass_fail in the quality report is False.
    """


class LLMUnavailableWarning(UserWarning):
    """Emitted when the LLM API is unreachable.

    The pipeline falls back to a statistical-only schema profile.
    """


class PIIDetectionWarning(UserWarning):
    """Emitted when the LLM PII detector cannot confidently classify a column.

    The user should manually review the schema profile for missed PII.
    """
