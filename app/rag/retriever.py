"""Lexical retriever: rank places by word overlap with the query.

The simplest retriever that works: it counts how many query words appear in
each place's text. Crude -- no notion of meaning, so "costa" will not match
"playa" -- but it shows the RAG shape (score -> top-k) and runs offline with
zero dependencies. The embedding retriever fixes the "meaning" gap.
"""

from app.rag.base import Retriever
from app.rag.places import Place

_PUNCTUATION = ".,!?:;()\"'"


def _words(text: str) -> set[str]:
    """Lowercase the text and split it into a set of bare words."""
    return {
        word.strip(_PUNCTUATION).lower()
        for word in text.split()
        if word.strip(_PUNCTUATION)
    }


class LexicalRetriever(Retriever):
    """Scores places by how many query words overlap their name + description."""

    def __init__(self, places: list[Place]) -> None:
        self._places = places

    def retrieve(self, query: str, k: int) -> list[Place]:
        """Return the k places whose text shares the most words with the query.

        Places with zero overlap are dropped, so the result can be shorter than
        k (empty when nothing matches). Ties keep the corpus order.
        """
        query_words = _words(query)
        scored = [
            (len(query_words & _words(f"{place.name} {place.description}")), place)
            for place in self._places
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [place for score, place in scored if score > 0][:k]