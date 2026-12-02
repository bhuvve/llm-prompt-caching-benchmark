"""Shared result types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CallResult:
    """Token usage for one request, normalised across providers.

    The four token counts add up to the full prompt:
      uncached_input + cache_write + cache_read = all input tokens
    """

    text: str
    uncached_input: int
    cache_write: int
    cache_read: int
    output: int
    stop_reason: str | None = None
    from_response_cache: bool = False

    @property
    def total_input(self) -> int:
        return self.uncached_input + self.cache_write + self.cache_read
