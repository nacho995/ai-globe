"""A tiny in-memory corpus of places to discover. The RAG knowledge base.

In a real system this lives in a database; a hardcoded list is enough to build
and test the retrieval pipeline offline.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Place:
    """One entry in the knowledge base: a place and what it is like."""

    name: str
    description: str


PLACES: list[Place] = [
    Place("Cala Macarella",
        "Playa tranquila de aguas turquesa en Menorca, pocas multitudes, ideal para nadar."),
    Place("Hallstatt",
        "Pueblo junto a un lago entre montanas en Austria, casas de madera, senderos tranquilos."),
    Place("Arashiyama",
        "Bosque de bambu y templos en Kioto, Japon. Paseos tranquilos y naturaleza."),
    Place("Zoco de Marrakech",
        "Mercado bullicioso en Marruecos, especias, colores y mucha gente."),
    Place("Landmannalaugar",
        "Montanas de colores y aguas termales en Islandia, senderismo en plena naturaleza."),
]