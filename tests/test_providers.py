from fakes import FakeAnthropic, FakeOpenAI

from prompt_cache_bench.providers import ClaudeProvider, MistralBedrockProvider


def test_claude_marks_system_prompt_for_caching():
    client = FakeAnthropic()
    ClaudeProvider(client=client).complete("STATIC", "q1")
    block = client.requests[0]["system"][0]
    assert block["cache_control"] == {"type": "ephemeral"}
    assert block["text"] == "STATIC"
    assert client.requests[0]["messages"] == [{"role": "user", "content": "q1"}]


def test_claude_cache_ttl_is_passed_through():
    client = FakeAnthropic()
    ClaudeProvider(client=client, cache_ttl="1h").complete("STATIC", "q1")
    assert client.requests[0]["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_claude_no_cache_sends_no_marker():
    client = FakeAnthropic()
    r = ClaudeProvider(client=client, use_cache=False).complete("STATIC", "q1")
    assert "cache_control" not in client.requests[0]["system"][0]
    assert r.cache_write == r.cache_read == 0


def test_claude_first_call_writes_then_reads():
    provider = ClaudeProvider(client=FakeAnthropic())
    first = provider.complete("STATIC", "q1")
    second = provider.complete("STATIC", "q2")  # different question, same prefix
    assert (first.cache_write, first.cache_read) == (1000, 0)
    assert (second.cache_write, second.cache_read) == (0, 1000)
    assert second.total_input == first.total_input


def test_mistral_cache_mode_keeps_prefix_identical():
    client = FakeOpenAI()
    provider = MistralBedrockProvider(client=client)
    provider.complete("STATIC", "q1")
    provider.complete("STATIC", "q2")
    systems = [r["messages"][0]["content"] for r in client.requests]
    assert systems == ["STATIC", "STATIC"]


def test_mistral_no_cache_mode_makes_every_prefix_unique():
    client = FakeOpenAI()
    provider = MistralBedrockProvider(client=client, use_cache=False)
    provider.complete("STATIC", "q1")
    provider.complete("STATIC", "q1")
    a, b = (r["messages"][0]["content"] for r in client.requests)
    assert a != b
    assert a.startswith("Request-ID:") and a.endswith("STATIC")


def test_mistral_reports_cached_tokens_as_cache_reads():
    r = MistralBedrockProvider(client=FakeOpenAI(cached_tokens=900)).complete("S", "q")
    assert (r.uncached_input, r.cache_read, r.cache_write) == (110, 900, 0)
    assert r.total_input == 1010


def test_mistral_missing_cache_field_means_no_hit():
    r = MistralBedrockProvider(client=FakeOpenAI(cached_tokens=None)).complete("S", "q")
    assert r.cache_read == 0 and r.uncached_input == 1010
