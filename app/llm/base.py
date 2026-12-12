"""The LLM provider port: the contract every 'brain' must satisfy."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Iterator

@dataclass(frozen=True)
class Message:
    """One turn of the dialogue. role is "user" or "assistant"."""

    role: str
    content: str


@dataclass(frozen=True)
class Usage:
    """Token meter for one call."""

    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class CompletionResult:
    """What a provider returns: the reply text plus its usage."""

    text: str
    usage: Usage


class LLMProvider(ABC):
    """Port: anything that can turn a prompt into a reply + usage."""

    @abstractmethod
    def complete(
        self,
        *,
        system: str | None,
        messages: list[Message],
        model: str,
        max_tokens: int,
    ) -> CompletionResult:
        """Produce one assistant reply for the given conversation."""
        ...
    @abstractmethod
    def stream(
        self,
        *,
        system: str | None,
        messages: list[Message],
        model: str,
        max_tokens: int,
    ) -> Iterator[str]:
        """Produce the reply incrementally, yielding text chunks as made."""
        ...