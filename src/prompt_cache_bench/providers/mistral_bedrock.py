"""Mistral on Amazon Bedrock through the OpenAI-compatible Chat Completions endpoint.

Bedrock rejects explicit cache markers for Mistral. It may reuse an identical prompt prefix
on its own (best effort), reported as usage.prompt_tokens_details.cached_tokens, but AWS
publishes no discounted rate for those tokens.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any

from ..types import CallResult

DEFAULT_MODEL = "mistral.mistral-large-3-675b-instruct"


class MistralBedrockProvider:
    """use_cache=True keeps the prefix byte-identical so Bedrock can reuse it.
    use_cache=False puts a request ID and timestamp at the top of the system prompt, a common
    real-world mistake that makes every prefix unique, so nothing can be reused.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        use_cache: bool = True,
        region: str | None = None,
        max_tokens: int = 300,
        client: Any = None,
    ):
        self.model = model
        self.use_cache = use_cache
        self.max_tokens = max_tokens
        if client is None:
            from openai import OpenAI

            key = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
            if not key:
                raise RuntimeError("Set AWS_BEARER_TOKEN_BEDROCK to your Amazon Bedrock API key.")
            region = region or os.getenv("AWS_REGION", "us-east-1")
            client = OpenAI(
                api_key=key, base_url=f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
            )
        self._client = client

    def build_messages(self, static_text: str, question: str) -> list[dict[str, str]]:
        system = static_text
        if not self.use_cache:
            header = (
                f"Request-ID: {uuid.uuid4()}\n"
                f"Timestamp: {datetime.now(timezone.utc).isoformat()}\n\n"
            )
            system = header + static_text
        return [{"role": "system", "content": system}, {"role": "user", "content": question}]

    def complete(self, static_text: str, question: str) -> CallResult:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=self.build_messages(static_text, question),
            max_tokens=self.max_tokens,
            temperature=0,
        )
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", None) or 0) if details else 0
        choice = resp.choices[0]
        return CallResult(
            text=choice.message.content or "",
            uncached_input=u.prompt_tokens - cached,
            cache_write=0,
            cache_read=cached,
            output=u.completion_tokens,
            stop_reason=choice.finish_reason,
        )
