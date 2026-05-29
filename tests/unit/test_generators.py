"""Tests for generator registry and base interface — Phase 1."""

import pytest

from synthforge.core.exceptions import UnknownGeneratorError
from synthforge.generators.ctgan import CTGANGenerator
from synthforge.generators.registry import available, get_generator
from synthforge.generators.tvae import TVAEGenerator


def test_registry_returns_tvae() -> None:
    assert get_generator("tvae") is TVAEGenerator


def test_registry_returns_ctgan() -> None:
    assert get_generator("ctgan") is CTGANGenerator


def test_registry_auto_resolves_to_tvae() -> None:
    assert get_generator("auto") is TVAEGenerator


def test_registry_unknown_raises() -> None:
    with pytest.raises(UnknownGeneratorError):
        get_generator("flux_capacitor")


def test_registry_available_sorted() -> None:
    names = available()
    assert names == sorted(names)
    assert "tvae" in names
    assert "ctgan" in names


def test_tvae_not_fitted_on_init() -> None:
    gen = TVAEGenerator()
    assert gen.is_fitted is False


def test_ctgan_not_fitted_on_init() -> None:
    gen = CTGANGenerator()
    assert gen.is_fitted is False
