"""Build a grounded system prompt from retrieved places (the 'G' in RAG)."""

from app.llm.base import Message
from app.rag.places import Place
from app.rag.base import Retriever


def _last_user_query(messages: list[Message]) -> str:
    """Return the most recent user message content, or '' if there is none.

    We retrieve on the latest user turn that is what the person is asking
    for *now*. Earlier turns are conversation context, not the query.
    """
    for message in reversed(messages):      # walk from the end backwards
        if message.role == "user":
            return message.content
    return ""                               # no user turn → empty query


def _format_places(places: list[Place]) -> str:
    """Render places as a bulleted catalog block, one line each."""
    return "\n".join(f"- {place.name}: {place.description}" for place in places)

def ground_system(base_system: str, places: list[Place]) -> str:
      """Append a retrieved-places catalog to the base system prompt.

      Returns the base prompt unchanged when there are no places  the grounding
      decision lives here, independent of how the places were retrieved.
      """
      if not places:
          return base_system
      catalog = _format_places(places)
      return (
          f"{base_system}\n\n"
          "Usa EXCLUSIVAMENTE estos sitios de tu catalogo:\n"
          f"{catalog}"
      )

def build_system(
      base_system: str,
      messages: list[Message],
      retriever: Retriever,
      k: int,
  ) -> str:
      """Retrieve the top-k places for the latest user turn and ground on them."""
      query = _last_user_query(messages)
      places = retriever.retrieve(query, k)
      return ground_system(base_system, places)