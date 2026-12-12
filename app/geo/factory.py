"""Pick the geocoder adapter from settings -- swap here, nothing else changes."""
from app.config import Settings
from app.geo.base import GeocoderProvider


def build_geocoder(settings: Settings) -> GeocoderProvider:
    if settings.geocoder_provider == "fake":
        from app.geo.fake import FakeGeocoder
        return FakeGeocoder()
    if settings.geocoder_provider == "nominatim":
        from app.geo.nominatim import NominatimGeocoder
        return NominatimGeocoder()
    raise ValueError(
        f"Unknown GEOCODER_PROVIDER {settings.geocoder_provider!r}. "
        "Known: 'fake', 'nominatim'."
    )