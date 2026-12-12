"""Opt-in live test: actually calls Anthropic. Skipped unless RUN_LIVE_LLM=1.

Run it on purpose (a few Haiku cents):
    RUN_LIVE_LLM=1 ./.venv/bin/python -m pytest tests/test_anthropic_live.py -q
The default suite stays offline and free.
"""

import os

import pytest

from app.config import settings
from app.llm.base import Message

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM") != "1",
    reason="set RUN_LIVE_LLM=1 to run the live Anthropic test (costs money)",
)


def test_anthropic_completes_for_real():
    pytest.importorskip("anthropic")
    from app.llm.anthropic_provider import AnthropicProvider

    provider = AnthropicProvider(settings.anthropic_api_key)
    result = provider.complete(
        system="Responde en una sola frase.",
        messages=[Message(role="user", content="Di 'hola' y nada mas.")],
        model="claude-haiku-5-5",
        max_tokens=64,
    )
    assert result.text.strip()             # got text back
    assert result.usage.output_tokens > 0  # and it was metered for real