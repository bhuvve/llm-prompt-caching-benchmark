"""Run the question set against a provider and collect per-call results."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .pricing import Pricing
from .providers.base import Provider
from .response_cache import ResponseCache
from .types import CallResult


@dataclass(frozen=True)
class CallRecord:
    index: int
    round: int
    question_no: int
    result: CallResult
    seconds: float
    cost: float
    cost_without_cache: float


@dataclass(frozen=True)
class Summary:
    records: list[CallRecord]

    @property
    def cost(self) -> float:
        return sum(r.cost for r in self.records)

    @property
    def cost_without_cache(self) -> float:
        return sum(r.cost_without_cache for r in self.records)

    @property
    def cache_read_tokens(self) -> int:
        return sum(r.result.cache_read for r in self.records)

    @property
    def savings_pct(self) -> float:
        base = self.cost_without_cache
        return 100 * (base - self.cost) / base if base else 0.0


def run_benchmark(
    provider: Provider,
    pricing: Pricing,
    static_text: str,
    questions: Sequence[str],
    rounds: int = 2,
    response_cache: ResponseCache | None = None,
    on_record: Callable[[CallRecord], None] | None = None,
) -> Summary:
    records: list[CallRecord] = []
    for rnd in range(1, rounds + 1):
        for qi, question in enumerate(questions, 1):
            t0 = time.perf_counter()
            result = None
            key = None
            if response_cache is not None:
                key = ResponseCache.key(provider.model, static_text, question)
                result = response_cache.get(key)
            if result is None:
                result = provider.complete(static_text, question)
                if response_cache is not None and key is not None:
                    response_cache.put(key, result)
            record = CallRecord(
                index=len(records) + 1,
                round=rnd,
                question_no=qi,
                result=result,
                seconds=time.perf_counter() - t0,
                cost=pricing.cost(result),
                cost_without_cache=pricing.cost_without_cache(result),
            )
            records.append(record)
            if on_record:
                on_record(record)
    return Summary(records)
