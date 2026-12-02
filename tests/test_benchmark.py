import pytest
from fakes import FakeAnthropic

from prompt_cache_bench import prompt
from prompt_cache_bench.benchmark import run_benchmark
from prompt_cache_bench.pricing import Pricing
from prompt_cache_bench.providers import ClaudeProvider
from prompt_cache_bench.report import format_footer, format_row
from prompt_cache_bench.response_cache import ResponseCache

P = Pricing(input=4.0, output=20.0, cache_write=5.0, cache_read=0.2)
QUESTIONS = ("q1", "q2")


def test_prompt_is_deterministic():
    assert prompt.static_text() == prompt.static_text()
    assert "AC-1007" in prompt.static_text()


def test_prompt_cache_lowers_total_cost():
    cached = run_benchmark(ClaudeProvider(client=FakeAnthropic()), P, "S", QUESTIONS, rounds=2)
    baseline = run_benchmark(
        ClaudeProvider(client=FakeAnthropic(), use_cache=False), P, "S", QUESTIONS, rounds=2
    )
    assert len(cached.records) == 4
    assert cached.records[0].result.cache_write == 1000
    assert all(r.result.cache_read == 1000 for r in cached.records[1:])
    assert cached.cost < baseline.cost
    assert baseline.savings_pct == 0
    assert cached.savings_pct > 0


def test_response_cache_skips_the_model_on_repeats(tmp_path):
    client = FakeAnthropic()
    cache = ResponseCache(str(tmp_path / "c.sqlite3"))
    summary = run_benchmark(
        ClaudeProvider(client=client), P, "S", QUESTIONS, rounds=2, response_cache=cache
    )
    cache.close()
    assert len(client.requests) == 2  # round 2 never reached the model
    assert [r.result.from_response_cache for r in summary.records] == [False, False, True, True]
    assert all(r.cost == 0 for r in summary.records[2:])


def test_response_cache_expires(tmp_path):
    cache = ResponseCache(str(tmp_path / "c.sqlite3"), ttl_seconds=-1)
    r = ClaudeProvider(client=FakeAnthropic()).complete("S", "q")
    cache.put("k", r)
    assert cache.get("k") is None
    cache.close()


def test_report_formats_rows_and_footer():
    summary = run_benchmark(ClaudeProvider(client=FakeAnthropic()), P, "S", QUESTIONS, rounds=1)
    assert "model+cache-wr" in format_row(summary.records[0])
    assert "model+cache-hit" in format_row(summary.records[1])
    footer = format_footer(summary)
    assert "saved:" in footer and f"{summary.cost:.5f}" in footer


def test_savings_pct_is_zero_with_no_records():
    from prompt_cache_bench.benchmark import Summary

    assert Summary([]).savings_pct == pytest.approx(0.0)
