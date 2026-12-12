"""Tests for M0: the port, the fake provider, pricing, and the /chat endpoint.

Everything runs against the deterministic FakeProvider -- offline, free,
repeatable. That is the whole reason the fake exists.
"""

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.llm.base import Message, Usage
from app.llm.fake import FakeProvider, estimate_tokens
from app.pricing import cost_usd
from app.main import app

client = TestClient(app)

# --- unit tests ---------------------------------------------------------------

def test_estimate_tokens_is_about_four_chars_each() -> None:
    assert estimate_tokens("12345678") == 2   # 8 // 4
    assert estimate_tokens("") == 1            # never zero


def test_fake_provider_returns_reply_and_usage() -> None:
    provider = FakeProvider()
    result = provider.complete(
        system="Eres un guia.",
        messages=[Message(role="user", content="playa")],
        model="fake-model",
        max_tokens=100,
    )
    assert result.text != ""
    assert result.usage.input_tokens >= 1
    assert result.usage.output_tokens >= 1


def test_cost_usd_matches_manual_formula() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    # 1M in * 0.10 + 1M out * 0.50 = 0.60
    assert cost_usd("fake-model", usage) == Decimal("0.600000")


def test_cost_usd_unknown_model_raises() -> None:
    with pytest.raises(KeyError):
        cost_usd("modelo-inventado", Usage(input_tokens=1, output_tokens=1))


# --- integration tests (the HTTP endpoint) -----------------------------------

def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_happy_path() -> None:
      response = client.post("/chat", json={
          "messages": [{"role": "user", "content": "playa tranquila en Europa"}],
      })
      assert response.status_code == 200
      body = response.json()
      assert body["reply"] != ""
      assert body["model"] == "fake-model"
      assert body["usage"]["input_tokens"] >= 1
      assert Decimal(body["cost_usd"]) >= 0


def test_chat_rejects_empty_messages() -> None:
    response = client.post("/chat", json={"messages": []})
    assert response.status_code == 422


def test_chat_remembers_history_costs_more() -> None:
    short = client.post("/chat", json={
        "messages": [{"role": "user", "content": "hola"}],
    }).json()
    long = client.post("/chat", json={
        "messages": [
            {"role": "user", "content": "hola"},
            {"role": "assistant", "content": "qué tal, dime qué buscas"},
            {"role": "user", "content": "una playa tranquila en Europa en octubre"},
        ],
    }).json()
    # The whole history is sent (and paid) each turn: more history = more input tokens.
    assert long["usage"]["input_tokens"] > short["usage"]["input_tokens"]

def test_chat_stream_emits_sse_chunks() -> None:
    response = client.post("/chat/stream", json={
        "messages": [{"role": "user", "content": "playa"}],
    })
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert body.count("data: ") > 1       # varios eventos, no uno solo
    assert "data: [DONE]" in body          # marca de cierre
    assert "sugerido" in body              # los trozos reconstruyen la frase
def test_default_system_prompt_is_applied() -> None:
    from app.config import settings
    body = client.post("/chat", json={
        "messages": [{"role": "user", "content": "hola"}],
    }).json()
    # Sin system del cliente, se antepone la persona -> cuenta en los tokens.
    assert body["usage"]["input_tokens"] >= estimate_tokens(settings.system_prompt)


def test_client_system_overrides_default() -> None:
    default_tokens = client.post("/chat", json={
        "messages": [{"role": "user", "content": "hola"}],
    }).json()["usage"]["input_tokens"]
    override_tokens = client.post("/chat", json={
        "messages": [{"role": "user", "content": "hola"}],
        "system": "corto",
    }).json()["usage"]["input_tokens"]
    # Un system corto del cliente reemplaza la persona larga -> menos tokens.
    assert override_tokens < default_tokens