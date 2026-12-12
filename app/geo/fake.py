"""Offline geocoder for tests: a fixed point, no network, deterministic."""
from app.geo.base import GeocoderProvider, GeoPoint


class FakeGeocoder(GeocoderProvider):
    def geocode(self, query: str) -> GeoPoint | None:
        # Always returns Madrid's center -- no network, no cost.
        return GeoPoint(lat=40.4168, lon=-3.7038, display_name=f"Fake: {query}")