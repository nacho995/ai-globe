"""The Retriever port: an abstraction over how we find relevant places.

Same idea as the LLMProvider port — callers depend on this interface, and we
swap the concrete strategy (lexical, embeddings) behind it via the factory.
"""

from abc import ABC, abstractmethod

from app.rag.places import Place


class Retriever(ABC):
    """Finds the places most relevant to a query.

    Each adapter owns its corpus and decides how relevance is scored. The
    corpus is bound at construction, so callers only pass the query and k.
    """

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[Place]:
        """Return up to k places most relevant to query, most relevant first.

        May return fewer than k (or none) when little or nothing matches.
        """
        ...