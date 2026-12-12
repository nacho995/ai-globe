"""Build a grounded system prompt from retrieved places (the 'G' in RAG)."""

from app.llm.base import Message
from app.rag.places import Place
from app.rag.retriever import retrieve


def _last_user_query(messages: list[Message]) -> str:
    """Return the most recent user message content, or '' if there is none.

    We retrieve on the latest user turn — that is what the person is asking
    for *now*. Earlier turns are conversation context, not the query.
    """
    for message in reversed(messages):      # walk from the end backwards
        if message.role == "user":
            return message.content
    return ""                               # no user turn → empty query


def _format_places(places: list[Place]) -> str:
    """Render places as a bulleted catalog block, one line each."""
    return "\n".join(f"- {place.name}: {place.description}" for place in places)


def build_system(
    base_system: str,
    messages: list[Message],
    places: list[Place],
    k: int,
) -> str:
    """Compose the system prompt: base persona + retrieved catalog.

    Retrieves the top-k places for the latest user query and appends them,
    telling the model to answer only from that catalog (grounding). When
    nothing is retrieved, the base prompt is returned unchanged — no empty
    catalog, no instruction the model cannot satisfy.
    """
    query = _last_user_query(messages)
    retrieved = retrieve(query, places, k)
    if not retrieved:                       # no match → don't lie to the model
        return base_system
    catalog = _format_places(retrieved)
    return (
        f"{base_system}\n\n"
        "Usa EXCLUSIVAMENTE estos sitios de tu catalogo:\n"
        f"{catalog}"
    )