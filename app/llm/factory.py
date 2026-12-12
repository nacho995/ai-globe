"""Builds the LLMProvider the app should use, based on settings."""

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.fake import FakeProvider

def build_provider(settings:Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        return FakeProvider()
    raise ValueError(
          f"Unknown LLM_PROVIDER {settings.llm_provider!r}. "
          "Known providers: 'fake'. (The 'anthropic' adapter arrives later.)"
      )