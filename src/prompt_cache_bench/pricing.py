"""List prices in USD per 1M tokens. Check current pricing before relying on them."""

from __future__ import annotations

from dataclasses import dataclass

from .types import CallResult


@dataclass(frozen=True)
class Pricing:
    input: float
    output: float
    cache_write: float
    cache_read: float

    def cost(self, r: CallResult) -> float:
        """What a call is billed. Response-cache hits never reach the model and cost 0."""
        if r.from_response_cache:
            return 0.0
        return (
            r.uncached_input * self.input
            + r.cache_write * self.cache_write
            + r.cache_read * self.cache_read
            + r.output * self.output
        ) / 1e6

    def cost_without_cache(self, r: CallResult) -> float:
        """What the same tokens would cost if every input token were billed at the base rate."""
        return (r.total_input * self.input + r.output * self.output) / 1e6


PRICES: dict[str, Pricing] = {
    # Anthropic API. Cache write (5-minute TTL) = 1.25x input; cache read = 0.05x on Opus 5.5.
    "claude-opus-5-5": Pricing(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20),
    "claude-sonnet-5-5": Pricing(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10),
    # Amazon Bedrock, us-east-1 on-demand (AWS Price List API, 2026-11-25).
    # No cache-read SKU exists for Mistral, so cached tokens are billed at the input rate.
    "mistral.mistral-large-3-675b-instruct": Pricing(
        input=0.50, output=1.50, cache_write=0.50, cache_read=0.50
    ),
}


def pricing_for(model: str) -> Pricing:
    try:
        return PRICES[model]
    except KeyError:
        known = ", ".join(sorted(PRICES))
        raise ValueError(f"No pricing for model {model!r}. Known models: {known}") from None
