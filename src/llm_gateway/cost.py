"""Token counting and cost estimation.

Token counts are approximate (roughly 4 characters per token). That is
honest for a demo and for budget enforcement at this scale; a production
gateway would use the provider's tokenizer. Prices are per 1,000 tokens
and come from config/gateway.yaml, so they are changeable without code.
"""

from __future__ import annotations

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    price_in_per_1k: float,
    price_out_per_1k: float,
) -> float:
    return round(
        (input_tokens * price_in_per_1k + output_tokens * price_out_per_1k) / 1000,
        6,
    )
