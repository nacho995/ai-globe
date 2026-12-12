"""HTTP request/response contracts for the chat API (Pydantic v2)."""

from decimal import Decimal

from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)
    system: str | None = Field(default=None, max_length=4_000)

class UsageResponse(BaseModel):
    input_tokens: int
    output_tokens: int

class ChatResponse(BaseModel):
    reply: str
    model: str
    usage: UsageResponse
    cost_usd: Decimal