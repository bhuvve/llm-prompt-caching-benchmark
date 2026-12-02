"""Claude through the Anthropic API, with explicit prompt caching."""

from __future__ import annotations

from typing import Any

from ..types import CallResult

DEFAULT_MODEL = "claude-opus-5-5"


class ClaudeProvider:
    """Puts the fixed context in the system prompt and, when caching is on, marks it with
    cache_control. The server then stores the processed prefix: the first call reports
    cache_creation_input_tokens, later calls with the same prefix report cache_read_input_tokens.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        use_cache: bool = True,
        cache_ttl: str | None = None,
        effort: str = "medium",
        max_tokens: int = 16000,
        client: Any = None,
    ):
        self.model = model
        self.use_cache = use_cache
        self.cache_ttl = cache_ttl
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self._client = client

    def build_request(self, static_text: str, question: str) -> dict[str, Any]:
        system_block: dict[str, Any] = {"type": "text", "text": static_text}
        if self.use_cache:
            cache_control: dict[str, Any] = {"type": "ephemeral"}
            if self.cache_ttl:
                cache_control["ttl"] = self.cache_ttl
            system_block["cache_control"] = cache_control
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "output_config": {"effort": self.effort},
            # If the model declines a request, retry it on a fallback model chosen by the API.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
            "system": [system_block],
            # The changing part goes after the cached prefix.
            "messages": [{"role": "user", "content": question}],
        }

    def complete(self, static_text: str, question: str) -> CallResult:
        resp = self._client.beta.messages.create(**self.build_request(static_text, question))
        u = resp.usage
        text = "".join(b.text for b in resp.content if b.type == "text")
        return CallResult(
            text=text,
            uncached_input=u.input_tokens,
            cache_write=u.cache_creation_input_tokens or 0,
            cache_read=u.cache_read_input_tokens or 0,
            output=u.output_tokens,
            stop_reason=resp.stop_reason,
        )
