"""The real LLM: an adapter over Anthropic's API, behind the LLMProvider port.

Same contract as FakeProvider -- the rest of the app does not know or care
which 'brain' it talks to. That is the whole point of the port: swap the
adapter in the factory and nothing else changes.
"""

from collections.abc import Iterator

from app.llm.base import CompletionResult, LLMProvider, Message, Usage


class AnthropicProvider(LLMProvider):
    """Talks to Claude through the official anthropic SDK."""

    def __init__(self, api_key: str | None) -> None:
        # Lazy import: load the SDK only when this provider is actually built,
        # so the app can still run on the fake provider without anthropic
        # installed (same trick as EmbeddingRetriever with sentence-transformers).
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key)

    def _to_sdk_messages(self, messages: list[Message]) -> list[dict]:
        """Translate our Message objects into the dicts the SDK expects."""
        # Our roles ("user"/"assistant") already match the SDK's vocabulary.
        return [{"role": m.role, "content": m.content} for m in messages]

    def complete(
        self,
        *,
        system: str | None,
        messages: list[Message],
        model: str,
        max_tokens: int,
    ) -> CompletionResult:
        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system if system is not None else self._anthropic.NOT_GIVEN,
            messages=self._to_sdk_messages(messages),
            thinking={"type": "disabled"},  # plain chat: no reasoning tokens
        )
        # The reply may arrive as several content blocks; keep the text ones.
        text = "".join(
            block.text for block in response.content if block.type == "text"
        )
        usage = Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return CompletionResult(text=text, usage=usage)

    def stream(
        self,
        *,
        system: str | None,
        messages: list[Message],
        model: str,
        max_tokens: int,
    ) -> Iterator[str]:
        with self._client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system if system is not None else self._anthropic.NOT_GIVEN,
            messages=self._to_sdk_messages(messages),
            thinking={"type": "disabled"},
        ) as stream:
            # text_stream is the SDK helper that yields just the text deltas.
            for text in stream.text_stream:
                yield text