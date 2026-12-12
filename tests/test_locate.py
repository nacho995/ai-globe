"""Tests for /locate -- stubs the LLM AND the geocoder, so zero cost, no network."""
import pytest
from fastapi.testclient import TestClient

from app.api.locate import get_geocoder, get_provider
from app.geo.base import GeocoderProvider, GeoPoint
from app.llm.base import CompletionResult, LLMProvider, Usage
from app.main import app


class StubProvider(LLMProvider):
    def __init__(self, text: str) -> None:
        self._text = text

    def complete(self, *, system, messages, model, max_tokens) -> CompletionResult:
        return CompletionResult(text=self._text, usage=Usage(input_tokens=0, output_tokens=0))

    def stream(self, *, system, messages, model, max_tokens):
        yield self._text


class StubGeocoder(GeocoderProvider):
    def __init__(self, point: GeoPoint | None) -> None:
        self._point = point

    def geocode(self, query: str) -> GeoPoint | None:
        return self._point


def _client(llm_text: str, point: GeoPoint | None) -> TestClient:
    app.dependency_overrides[get_provider] = lambda: StubProvider(llm_text)
    app.dependency_overrides[get_geocoder] = lambda: StubGeocoder(point)
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_locate_returns_place_with_geocoded_coords() -> None:
    llm = '{"place": "Torre Eiffel, Paris, Francia", "reason": "Icono de Paris."}'
    point = GeoPoint(lat=48.8584, lon=2.2945, display_name="Tour Eiffel")
    client = _client(llm, point)

    response = client.post("/locate", json={"query": "llevame a la torre eiffel"})

    assert response.status_code == 200
    body = response.json()
    assert body["place"] == "Torre Eiffel, Paris, Francia"
    assert body["lat"] == pytest.approx(48.8584)
    assert body["lon"] == pytest.approx(2.2945)
    assert body["reason"]


def test_locate_rejects_non_json_from_model() -> None:
    client = _client("Lo siento, no puedo ayudarte.", GeoPoint(0.0, 0.0, "x"))
    response = client.post("/locate", json={"query": "cualquier cosa"})
    assert response.status_code == 502


def test_locate_404_when_geocoder_finds_nothing() -> None:
    llm = '{"place": "Calle inventada 9999, Narnia", "reason": "..."}'
    client = _client(llm, None)  # geocoder resolves to nothing
    response = client.post("/locate", json={"query": "una calle que no existe"})
    assert response.status_code == 404