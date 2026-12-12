"""A deterministic, offline provider: a canned reply + plausible usage.

No network, no cost. It implements the LLMProvider port so the rest of the app
can run and be tested for free, long before we wire in a real model.
"""

from app.llm.base import CompletionResult, LLMProvider, Message, Usage

def estimate_tokens(text: str) -> int:
    """Rough token count: about 4 characters per token, never less than 1."""
    return max(1, len(text) // 4)

class FakeProvider(LLMProvider):
    """Implements the port with a fixed reply. Useful for wiring and tests."""

    def complete(
        self,
        *,
        system: str | None,
        messages: list[Message],
        model: str,
        max_tokens: int,
    ) -> CompletionResult:
        # The current user turn is the last message in the list
        last_message = messages[-1].content
        reply = (f"(fake:{model}) Tu busqueda tiene {len(last_message)} caracteres. "
        "Aqui iria un sitio sugerido.")
    
          # Input tokens = everything the model would read: the system instruction
          # plus the content of every message. (system can be None.)
        prompt_text = (system or "") + "".join(m.content for m in messages)

        usage = Usage(
        input_tokens = estimate_tokens(prompt_text),
        output_tokens = estimate_tokens(reply),
        )

        return CompletionResult(
        text = reply,
        usage = usage,
        )
    