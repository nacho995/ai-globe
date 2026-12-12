
"""Tests for the chat graph: retrieve -> ground -> generate on the fake LLM."""

from app.graph.chat_graph import build_chat_graph
from app.llm.base import Message
from app.llm.fake import FakeProvider
from app.rag.places import PLACES
from app.rag.retriever import LexicalRetriever

graph = build_chat_graph(
    LexicalRetriever(PLACES),
    FakeProvider(),
    model="fake-model",
    max_tokens=256,
)


def _state(text: str) -> dict:
    return {
        "messages": [Message(role="user", content=text)],
        "base_system": "Eres un guia.",
        "k": 3,
    }


def test_graph_runs_all_three_nodes():
    result = graph.invoke(_state("playa tranquila para nadar"))
    assert any(p.name == "Cala Macarella" for p in result["places"])  # retrieve
    assert "Cala Macarella" in result["system"]                       # ground
    assert result["reply"]                                            # generate
    assert result["usage"].input_tokens > 0


def test_graph_without_match_leaves_system_ungrounded():
    result = graph.invoke(_state("xyzzy nada coincide"))
    assert result["places"] == []
    assert result["system"] == "Eres un guia."   # ground fell back to base
    assert result["reply"]                         # still generates