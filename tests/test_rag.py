"""Tests for the lexical RAG retriever against the places corpus."""

from app.rag.places import PLACES
from app.rag.retriever import LexicalRetriever

retriever = LexicalRetriever(PLACES)


def test_retrieve_ranks_beach_first_for_beach_query() -> None:
    results = retriever.retrieve("playa tranquila para nadar", k=3)
    assert results
    assert results[0].name == "Cala Macarella"


def test_retrieve_ranks_iceland_first_for_hiking_query() -> None:
    results = retriever.retrieve("senderismo naturaleza montanas", k=3)
    assert results[0].name == "Landmannalaugar"


def test_retrieve_respects_k() -> None:
    results = retriever.retrieve("playa mercado naturaleza", k=2)
    assert len(results) <= 2


def test_retrieve_empty_when_nothing_matches() -> None:
    assert retriever.retrieve("zxqwerty", k=3) == []