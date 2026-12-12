"""Tests for RAG grounding: retrieved places injected into the system prompt."""

from app.llm.base import Message
from app.rag.grounding import build_system
from app.rag.places import PLACES
from app.rag.retriever import LexicalRetriever

BASE = "Eres un guia."
RETRIEVER = LexicalRetriever(PLACES)


def _user(text: str) -> list[Message]:
    return [Message(role="user", content=text)]


def test_build_system_without_match_returns_base_unchanged():
    system = build_system(BASE, _user("xyzzy nada coincide"), RETRIEVER, k=3)
    assert system == BASE


def test_build_system_injects_relevant_place():
    system = build_system(BASE, _user("quiero una playa tranquila"), RETRIEVER, k=3)
    assert BASE in system
    assert "Cala Macarella" in system
    assert "catalogo" in system.lower()


def test_build_system_grounds_on_latest_user_turn():
    messages = [
        Message(role="user", content="montanas y senderismo"),
        Message(role="assistant", content="(respuesta previa)"),
        Message(role="user", content="mejor una playa"),
    ]
    system = build_system(BASE, messages, RETRIEVER, k=3)
    assert "Cala Macarella" in system
    assert "Landmannalaugar" not in system


def test_build_system_respects_k():
    system = build_system(BASE, _user("playa tranquila naturaleza"), RETRIEVER, k=1)
    bullets = [line for line in system.splitlines() if line.startswith("- ")]
    assert len(bullets) == 1