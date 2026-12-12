
"""Tests for the semantic retriever: it matches meaning, not shared words."""

import pytest

pytest.importorskip("sentence_transformers")  # skip cleanly if dep not installed

from app.config import settings
from app.rag.embedding import EmbeddingRetriever
from app.rag.places import PLACES
from app.rag.retriever import LexicalRetriever

# Built once per module -- loading the model is the slow part.
_embedding = EmbeddingRetriever(PLACES, settings.embedding_model, min_score=0.0)


def test_embedding_matches_meaning_not_words():
    # "costa arena litoral marina" shares NO word with any place text, so the
    # lexical retriever finds nothing -- but the meaning is clearly the beach.
    query = "costa arena litoral marina"
    assert LexicalRetriever(PLACES).retrieve(query, k=1) == []
    semantic = _embedding.retrieve(query, k=1)
    assert semantic[0].name == "Cala Macarella"


def test_embedding_min_score_filters_garbage():
    strict = EmbeddingRetriever(PLACES, settings.embedding_model, min_score=0.9)
    assert strict.retrieve("xyzzy qwerty zzz", k=3) == []