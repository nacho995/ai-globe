"""Model price table and cost arithmetic.

Prices are USD per 1,000,000 tokens, from Anthropic's published rates. One place
for the table means the cost formula is identical whether the tokens came from
the fake or from the real API later.
"""

from decimal import Decimal

from app.llm.base import Usage

# USD per 1M tokens as (input, output). Output costs several times the input on
# every model -- a chatbot that rambles is expensive.
_PRICES: dict[str, tuple[Decimal, Decimal]] = {
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
    "claude-sonnet-5-5": (Decimal("2.00"), Decimal("10.00")),
    "claude-opus-5-5": (Decimal("4.00"), Decimal("20.00")),
    "fake-model": (Decimal("0.10"), Decimal("0.50")),
}

_PER_MILLION = Decimal("1000000")

def cost_usd(model: str, usage: Usage) -> Decimal:
    """Dollar cost of one call, derived from its token usage."""

    input_price, output_price = _PRICES[model]
    cost = (
        Decimal(usage.input_tokens) / _PER_MILLION * input_price
        + Decimal(usage.output_tokens) / _PER_MILLION * output_price
    )
    return cost.quantize(Decimal("0.000001"))