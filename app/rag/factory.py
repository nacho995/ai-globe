"""Build the configured Retriever (ports/adapters, like the LLM factory)."""

from app.rag.base import Retriever
from app.rag.places import PLACES
from app.rag.retriever import LexicalRetriever


def build_retriever(settings) -> Retriever:
    """Return the Retriever adapter named by settings.retriever.

    Binds the place corpus here so callers get a ready-to-use retriever,
    mirroring build_provider for the LLM.
    """
    if settings.retriever == "lexical":
        return LexicalRetriever(PLACES)
    if settings.retriever == "embedding":
        from app.rag.embedding import EmbeddingRetriever

        return EmbeddingRetriever(
            PLACES,
            settings.embedding_model,
            settings.embedding_min_score,
        )
    raise ValueError(f"Unknown retriever: {settings.retriever!r}")