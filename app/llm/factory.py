"""Builds the LLMProvider the app should use, based on settings."""

from app.config import Settings
from app.llm.base import LLMProvider
from app.llm.fake import FakeProvider

def build_provider(settings: Settings) -> LLMProvider:
      if settings.llm_provider == "fake":
          return FakeProvider()
      if settings.llm_provider == "anthropic":
          from app.llm.anthropic_provider import AnthropicProvider
          return AnthropicProvider(settings.anthropic_api_key)
      raise ValueError(
          f"Unknown LLM_PROVIDER {settings.llm_provider!r}. "
          "Known providers: 'fake', 'anthropic'."
      )