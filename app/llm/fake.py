"""A deterministic, offline provider: a canned reply + plausible usage.

No network, no cost. It implements the LLMProvider port so the rest of the app
can run and be tested for free, long before we wire in a real model.
"""

from collections.abc import Iterator

from app.llm.base import CompletionResult, LLMProvider, Message, Usage


def estimate_tokens(text: str) -> int:
    """Rough token count: about 4 characters per token, never less than 1."""
    return max(1, len(text) // 4)


class FakeProvider(LLMProvider):
    """Implements the port with a fixed reply. Useful for wiring and tests."""

    def _reply(self, model: str, messages: list[Message]) -> str:
        """Build the canned reply. Shared by complete() and stream()."""
        last_message = messages[-1].content
        return (
            f"(fake:{model}) Tu busqueda tiene {len(last_message)} caracteres. "
            "Aqui iria un sitio sugerido."
        )

    def complete(
        self,
        *,
        system: str | None,
        messages: list[Message],
        model: str,
        max_tokens: int,
    ) -> CompletionResult:
        reply = self._reply(model, messages)
        prompt_text = (system or "") + "".join(m.content for m in messages)
        usage = Usage(
            input_tokens=estimate_tokens(prompt_text),
            output_tokens=estimate_tokens(reply),
        )
        return CompletionResult(text=reply, usage=usage)

    def stream(
        self,
        *,
        system: str | None,
        messages: list[Message],
        model: str,
        max_tokens: int,
    ) -> Iterator[str]:
        # A real model emits tokens one at a time; the fake fakes that by
        # splitting its canned reply into words and yielding them in order.
        reply = self._reply(model, messages)
        for word in reply.split(" "):
            yield word + " "