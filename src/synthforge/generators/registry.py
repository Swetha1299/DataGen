"""Generator registry — maps string names to generator classes."""

from synthforge.core.exceptions import UnknownGeneratorError
from synthforge.generators.base import BaseGenerator
from synthforge.generators.ctgan import CTGANGenerator
from synthforge.generators.tvae import TVAEGenerator

_REGISTRY: dict[str, type[BaseGenerator]] = {
    "tvae": TVAEGenerator,
    "ctgan": CTGANGenerator,
}

# v1 default when generator="auto"
_DEFAULT: str = "tvae"


def get_generator(name: str) -> type[BaseGenerator]:
    """Return the generator class for *name*.

    "auto" resolves to the v1 default (TVAE).
    Raises UnknownGeneratorError for unrecognised names.
    """
    resolved = _DEFAULT if name == "auto" else name
    if resolved not in _REGISTRY:
        raise UnknownGeneratorError(
            f"Unknown generator '{name}'. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[resolved]


def register(name: str, cls: type[BaseGenerator]) -> None:
    """Register a new generator class under *name*."""
    _REGISTRY[name] = cls


def available() -> list[str]:
    """Return a sorted list of registered generator names."""
    return sorted(_REGISTRY)
