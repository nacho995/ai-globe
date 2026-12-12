"""The chat flow as a LangGraph StateGraph: retrieve -> ground -> generate.

For this linear flow a plain function would do -- we model it as a graph to
learn LangGraph's state/node/edge model on familiar ground, before adding real
agentic branching (the LLM deciding whether to retrieve) in the next milestone.
"""

from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

from app.llm.base import LLMProvider, Message, Usage
from app.rag.base import Retriever
from app.rag.grounding import _last_user_query, ground_system
from app.rag.places import Place


class ChatState(TypedDict):
    messages: list[Message]   # input: the conversation so far
    base_system: str          # input: persona before grounding
    k: int                    # input: how many places to retrieve
    places: list[Place]       # set by the retrieve node
    system: str               # set by the ground node (grounded prompt)
    reply: str                # set by the generate node
    usage: Usage              # set by the generate node


def build_chat_graph(
    retriever: Retriever,
    provider: LLMProvider,
    model: str,
    max_tokens: int,
):
    """Compile the retrieve -> ground -> generate graph.

    Dependencies (retriever, provider, model, max_tokens) are bound here via
    closures; only per-request data travels in the state.
    """

    def retrieve(state: ChatState) -> dict:
        query = _last_user_query(state["messages"])
        return {"places": retriever.retrieve(query, state["k"])}

    def ground(state: ChatState) -> dict:
        return {"system": ground_system(state["base_system"], state["places"])}

    def generate(state: ChatState) -> dict:
        result = provider.complete(
            system=state["system"],
            messages=state["messages"],
            model=model,
            max_tokens=max_tokens,
        )
        return {"reply": result.text, "usage": result.usage}

    return (
        StateGraph(ChatState)
        .add_node("retrieve", retrieve)
        .add_node("ground", ground)
        .add_node("generate", generate)
        .add_edge(START, "retrieve")
        .add_edge("retrieve", "ground")
        .add_edge("ground", "generate")
        .add_edge("generate", END)
        .compile()
    )