"""Provider interface."""

from __future__ import annotations

from typing import Protocol

from ..types import CallResult


class Provider(Protocol):
    model: str

    def complete(self, static_text: str, question: str) -> CallResult:
        """Send the fixed context plus one question and return normalised usage."""
        ...
