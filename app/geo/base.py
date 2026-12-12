"""The geocoder port: turn a place name/address into a point on Earth."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class GeoPoint:
    """A resolved location. display_name is the geocoder's canonical label."""
    lat: float
    lon: float
    display_name: str


class GeocoderProvider(ABC):
    @abstractmethod
    def geocode(self, query: str) -> GeoPoint | None:
        """Resolve free-text place -> a point, or None if nothing is found."""
        ...