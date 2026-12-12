"""Embedding retriever: rank places by semantic similarity to the query.

Unlike the lexical retriever, this understands *meaning*: "costa" or "arena
litoral" find the beach even though the word "playa" never appears. It embeds
every place once at startup, then compares the query embedding by cosine
similarity. A minimum score floors out weak matches -- embeddings never score
exactly zero, so without a floor every query would return something.
"""

from app.rag.base import Retriever
from app.rag.places import Place


class EmbeddingRetriever(Retriever):
    """Semantic retriever backed by a sentence-transformers model."""

    def __init__(
        self,
        places: list[Place],
        model_name: str,
        min_score: float,
    ) -> None:
        # Imported here, not at module top: the model is heavy and only needed
        # when this adapter is actually used (the default retriever is lexical).
        from sentence_transformers import SentenceTransformer

        self._places = places
        self._min_score = min_score
        self._model = SentenceTransformer(model_name)
        texts = [f"{place.name}. {place.description}" for place in places]
        # normalize_embeddings=True -> each vector has length 1, so the dot
        # product of two of them IS their cosine similarity. Done once here.
        self._embeddings = self._model.encode(texts, normalize_embeddings=True)

    def retrieve(self, query: str, k: int) -> list[Place]:
        """Return up to k places most semantically similar to the query.

        Drops places below min_score, so an off-topic query returns fewer (or
        none) -- same contract as the lexical retriever.
        """
        query_vec = self._model.encode(query, normalize_embeddings=True)
        scores = self._embeddings @ query_vec        # cosine similarity per place
        ranked = sorted(
            zip(scores, self._places),
            key=lambda pair: pair[0],
            reverse=True,
        )
        return [place for score, place in ranked if score >= self._min_score][:k]