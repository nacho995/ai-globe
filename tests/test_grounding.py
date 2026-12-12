"""Tests for RAG grounding: retrieved places injected into the system prompt."""

from app.llm.base import Message
from app.rag.grounding import build_system
from app.rag.places import PLACES

BASE = "Eres un guia."


def _user(text: str) -> list[Message]:
    return [Message(role="user", content=text)]


def test_build_system_without_match_returns_base_unchanged():
    system = build_system(BASE, _user("xyzzy nada coincide"), PLACES, k=3)
    assert system == BASE


def test_build_system_injects_relevant_place():
    system = build_system(BASE, _user("quiero una playa tranquila"), PLACES, k=3)
    assert BASE in system
    assert "Cala Macarella" in system
    assert "catalogo" in system.lower()


def test_build_system_grounds_on_latest_user_turn():
    messages = [
        Message(role="user", content="montanas y senderismo"),
        Message(role="assistant", content="(respuesta previa)"),
        Message(role="user", content="mejor una playa"),
    ]
    system = build_system(BASE, messages, PLACES, k=3)
    assert "Cala Macarella" in system          # grounded on the beach query
    assert "Landmannalaugar" not in system     # NOT on the earlier mountains turn


def test_build_system_respects_k():
    system = build_system(BASE, _user("playa tranquila naturaleza"), PLACES, k=1)
    bullets = [line for line in system.splitlines() if line.startswith("- ")]
    assert len(bullets) == 1