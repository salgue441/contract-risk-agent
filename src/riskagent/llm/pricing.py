"""Cost estimation from token usage."""

from __future__ import annotations


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    *,
    input_price: float | None,
    output_price: float | None,
) -> float | None:
    """USD cost, or None when prices are not configured."""
    if input_price is None or output_price is None:
        return None
    return input_tokens / 1_000_000 * input_price + output_tokens / 1_000_000 * output_price
