"""Real geocoder: an adapter over OpenStreetMap's Nominatim, behind the port."""
import httpx

from app.geo.base import GeocoderProvider, GeoPoint

# Nominatim's usage policy REQUIRES a User-Agent identifying the app. We send a
# GENERIC app name -- never personal data (no email, no user name).
_USER_AGENT = "descubrir-sitios/0.1 (learning project)"
_ENDPOINT = "https://nominatim.openstreetmap.org/search"


class NominatimGeocoder(GeocoderProvider):
    def geocode(self, query: str) -> GeoPoint | None:
        response = httpx.get(
            _ENDPOINT,
            params={"q": query, "format": "json", "limit": 1},
            headers={"User-Agent": _USER_AGENT},
            timeout=10.0,
        )
        response.raise_for_status()
        results = response.json()
        if not results:
            return None
        top = results[0]
        return GeoPoint(
            lat=float(top["lat"]),
            lon=float(top["lon"]),
            display_name=top["display_name"],
        )