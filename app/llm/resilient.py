"""Provider failover: try each client in order until one answers."""

from __future__ import annotations

import logging

from app.llm.base import ChatTurn, LLMClient, LLMError, LLMUnavailable

log = logging.getLogger(__name__)


class FallbackLLM:
    """Wraps several providers behind the same LLMClient interface.

    Per-provider retries (with backoff) live in each client; this class only moves
    to the next provider when one fails. A non-retryable error such as bad auth or a
    refusal still fails over, because another provider may be configured correctly.
    """

    def __init__(self, providers: list[LLMClient]) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self._providers = providers
        self.name = "+".join(p.name for p in providers)
        self.last_provider: str | None = None

    def generate(self, system: str, messages: list[ChatTurn]) -> str:
        errors: list[str] = []
        for provider in self._providers:
            try:
                text = provider.generate(system, messages)
                self.last_provider = provider.name
                return text
            except LLMError as exc:
                log.warning("LLM provider %s failed: %s", provider.name, exc)
                errors.append(f"{provider.name}: {exc}")
        raise LLMUnavailable("; ".join(errors))
