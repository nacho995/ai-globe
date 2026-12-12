"""The AI comprehension layer: natural language -> a place on the globe.

The LLM INTERPRETS the query into a geocodable place name; a real geocoder turns
that name into accurate coordinates. Each component does what it is good at --
the model never guesses coordinates (it hallucinates them for anywhere that is
not famous, which is exactly the bug we are fixing).
"""
import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.geo.base import GeocoderProvider
from app.geo.factory import build_geocoder
from app.llm.base import LLMProvider, Message
from app.llm.factory import build_provider

router = APIRouter()


class LocateRequest(BaseModel):
    """What the frontend sends: the user's free-text query."""
    query: str


class LocateResult(BaseModel):
    """The structured target the globe flies to."""
    place: str
    lat: float
    lon: float
    reason: str


# The LLM now returns a NAME, not coordinates. ASCII on purpose.
LOCATE_SYSTEM = (
    "Eres un interprete geografico. Dada la peticion del usuario, identifica UN "
    "lugar del mundo y responde EXCLUSIVAMENTE con un objeto JSON con estas claves "
    'exactas: "place" (una cadena buscable: nombre o direccion lo mas precisa '
    'posible, con ciudad y pais cuando los sepas, por ejemplo '
    '"Puerta del Sol, Madrid, Espana") y "reason" (una frase breve en espanol de '
    "por que ese lugar). NO incluyas coordenadas. No escribas nada fuera del JSON."
)


def get_provider() -> LLMProvider:
    return build_provider(settings)


def get_geocoder() -> GeocoderProvider:
    return build_geocoder(settings)


def _extract_json(text: str) -> dict:
    """Parse the model's JSON, tolerating prose or ```json fences around it."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])


@router.post("/locate")
def locate(
    req: LocateRequest,
    provider: LLMProvider = Depends(get_provider),
    geocoder: GeocoderProvider = Depends(get_geocoder),
) -> LocateResult:
    completion = provider.complete(
        system=LOCATE_SYSTEM,
        messages=[Message(role="user", content=req.query)],
        model=settings.llm_model,
        max_tokens=settings.max_tokens,
    )
    try:
        data = _extract_json(completion.text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="LLM did not return valid JSON") from exc

    place = data.get("place")
    reason = data.get("reason", "")
    if not place:
        raise HTTPException(status_code=502, detail="LLM response missing 'place'")

    point = geocoder.geocode(place)
    if point is None:
        raise HTTPException(status_code=404, detail=f"No encontre: {place}")

    return LocateResult(place=place, lat=point.lat, lon=point.lon, reason=reason)