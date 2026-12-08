"""Live test of the LLM schema analyzer.

Needs ANTHROPIC_API_KEY or OPENAI_API_KEY and makes one real API call.
Marked llm, so CI's `-m "not llm"` excludes it. Run with: pytest -m llm
"""

import os
import warnings

import pandas as pd
import pytest

from synthforge.core.exceptions import LLMUnavailableWarning
from synthforge.profiler.llm_analyzer import LLMAnalyzer
from synthforge.profiler.statistical import StatisticalProfiler

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(
        not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")),
        reason="needs ANTHROPIC_API_KEY or OPENAI_API_KEY",
    ),
]


def test_llm_analyzer_flags_an_email_column() -> None:
    df = pd.DataFrame({
        "customer_email": [f"user{i}@example.com" for i in range(50)],
        "order_total": [float(i) * 3.5 for i in range(50)],
    })
    profile = StatisticalProfiler().profile(df)

    with warnings.catch_warnings():
        warnings.simplefilter("error", LLMUnavailableWarning)  # a failed call fails the test
        out = LLMAnalyzer().analyze(profile, data=df)

    email = next(c for c in out.columns if c.name == "customer_email")
    assert email.is_pii and email.pii_type == "direct_identifier"
    assert email.semantic_description
