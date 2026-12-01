"""Model prices used to estimate the cost of LLM calls.

Prices are US dollars per 1,000 tokens. They were entered by hand from public list prices
and providers change them, so verify them against your provider before relying on the
numbers. Use :func:`register_price` to add or correct a model.

A model that is not in the table has no cost (None), never a cost of zero.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import NamedTuple


class ModelPrice(NamedTuple):
    """Price of one model in US dollars per 1,000 tokens."""

    input_per_1k: float
    output_per_1k: float


PRICES: dict[str, ModelPrice] = {
    # Used by agentlens.testing.FakeChatModel. Not a real price.
    "fake-model": ModelPrice(0.001, 0.002),
    "gpt-4o": ModelPrice(0.0025, 0.01),
    "gpt-4o-mini": ModelPrice(0.00015, 0.0006),
    "gpt-4.1": ModelPrice(0.002, 0.008),
    "gpt-4.1-mini": ModelPrice(0.0004, 0.0016),
    "gpt-4.1-nano": ModelPrice(0.0001, 0.0004),
    "claude-3-5-haiku": ModelPrice(0.0008, 0.004),
    "claude-3-5-sonnet": ModelPrice(0.003, 0.015),
    "claude-sonnet-4-5": ModelPrice(0.003, 0.015),
    "claude-haiku-4-5": ModelPrice(0.001, 0.005),
    "llama-3.1-8b-instant": ModelPrice(0.00005, 0.00008),
    "llama-3.3-70b-versatile": ModelPrice(0.00059, 0.00079),
}

# A release date or "-latest" at the end of a model name does not change its price here.
_SUFFIX = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|latest)$")
_PROVIDER = re.compile(r"^[a-z0-9_-]+[:/]")


def register_price(model: str, input_per_1k: float, output_per_1k: float) -> None:
    """Add or replace the price of a model, in US dollars per 1,000 tokens."""
    if not model:
        raise ValueError("The model name must not be empty.")
    if input_per_1k < 0 or output_per_1k < 0:
        raise ValueError("Prices must not be negative.")
    PRICES[model] = ModelPrice(input_per_1k, output_per_1k)


def find_price(model: str, table: Mapping[str, ModelPrice] | None = None) -> ModelPrice | None:
    """Look a model up by exact name, then without provider prefix and date suffix."""
    prices = PRICES if table is None else table
    bare = _PROVIDER.sub("", model)
    for candidate in (model, bare, _SUFFIX.sub("", model), _SUFFIX.sub("", bare)):
        if candidate in prices:
            return prices[candidate]
    return None


def estimate_cost(
    model: str | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    table: Mapping[str, ModelPrice] | None = None,
) -> float | None:
    """Cost of one call in US dollars, or None when it cannot be known.

    Args:
        model: Model name as reported by the provider.
        prompt_tokens: Input token count.
        completion_tokens: Output token count.
        table: Price table to use instead of the built-in one.

    Returns:
        None when the model is not priced or either token count is missing.
    """
    if model is None or prompt_tokens is None or completion_tokens is None:
        return None
    price = find_price(model, table)
    if price is None:
        return None
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1000
