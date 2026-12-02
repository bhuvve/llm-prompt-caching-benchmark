"""Minimal stand-ins for the SDK clients, so tests run offline with no API keys."""

from types import SimpleNamespace


class FakeAnthropic:
    """Simulates server-side prompt caching: the first request with a cache_control prefix
    writes it, later identical prefixes read it."""

    PREFIX_TOKENS = 1000

    def __init__(self):
        self.requests = []
        self._cached = set()
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        block = kwargs["system"][0]
        write = read = 0
        uncached = 10
        if "cache_control" in block:
            if block["text"] in self._cached:
                read = self.PREFIX_TOKENS
            else:
                write = self.PREFIX_TOKENS
                self._cached.add(block["text"])
        else:
            uncached += self.PREFIX_TOKENS
        usage = SimpleNamespace(
            input_tokens=uncached,
            cache_creation_input_tokens=write,
            cache_read_input_tokens=read,
            output_tokens=5,
        )
        return SimpleNamespace(
            usage=usage,
            content=[SimpleNamespace(type="text", text="answer")],
            stop_reason="end_turn",
        )


class FakeOpenAI:
    def __init__(self, cached_tokens=None):
        self.requests = []
        self.cached_tokens = cached_tokens
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        details = SimpleNamespace(cached_tokens=self.cached_tokens) if self.cached_tokens else None
        usage = SimpleNamespace(
            prompt_tokens=1010, completion_tokens=5, prompt_tokens_details=details
        )
        choice = SimpleNamespace(message=SimpleNamespace(content="answer"), finish_reason="stop")
        return SimpleNamespace(usage=usage, choices=[choice])
