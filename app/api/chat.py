"""The /chat endpoint: one user message in, one assistant reply + meter out."""

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.config import settings
from app.llm.base import Message
from app.llm.factory import build_provider
from app.pricing import cost_usd
from app.schemas import ChatRequest, ChatResponse, UsageResponse
from app.rag.grounding import build_system
from app.rag.grounding import build_system
from app.rag.factory import build_retriever

router = APIRouter()

# Built once when the module loads, reused for every request.
_provider = build_provider(settings)
_retriever = build_retriever(settings)

@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    messages = [Message(role=m.role, content=m.content) for m in request.messages]
    system = build_system(
          request.system or settings.system_prompt,
          messages,
          _retriever,
          settings.rag_top_k,
      )
    result = _provider.complete(
        system=system,
        messages=messages,
        model = settings.llm_model,
        max_tokens=settings.max_tokens,
    )
    return ChatResponse(
        reply = result.text,
        model = settings.llm_model,
        usage = UsageResponse(
            input_tokens = result.usage.input_tokens,
            output_tokens = result.usage.output_tokens,
        ),
        cost_usd = cost_usd(settings.llm_model, result.usage),
    )
@router.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    messages = [Message(role=m.role, content=m.content) for m in request.messages]
    system = build_system(
          request.system or settings.system_prompt,
          messages,
          _retriever,
          settings.rag_top_k,
      )
    def event_stream():
        for chunk in _provider.stream(
            system=system,
            messages=messages,
            model=settings.llm_model,
            max_tokens=settings.max_tokens,
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")