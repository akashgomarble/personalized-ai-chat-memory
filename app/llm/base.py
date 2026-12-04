"""Provider-neutral LLM interface. Everything else depends only on this module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class ChatTurn:
    role: Literal["user", "assistant"]
    content: str


class LLMError(Exception):
    """Any failure to get a usable answer from a provider."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMUnavailable(LLMError):
    """Every configured provider failed."""


class LLMClient(Protocol):
    name: str

    def generate(self, system: str, messages: list[ChatTurn]) -> str:
        """Return the assistant's reply text. Raise LLMError on failure."""
        ...
