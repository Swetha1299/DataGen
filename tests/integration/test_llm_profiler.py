"""Integration tests for the LLM schema profiler — Phase 2.

Requires a live API key. Excluded from CI by default via @pytest.mark.llm.
Run manually with: pytest -m llm
"""

import pytest


@pytest.mark.llm
def test_llm_analyzer_returns_valid_schema_profile() -> None:
    pytest.skip("LLMAnalyzer not yet implemented — Phase 2")


@pytest.mark.llm
def test_llm_analyzer_cache_hit_skips_api_call() -> None:
    pytest.skip("SchemaCache not yet implemented — Phase 2")
