"""Deterministic offline LLM for tests, demos and running without an API key.

It records every call, so tests can assert exactly what context reached the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.llm.base import ChatTurn


MEMORY_MARKER = "What you know about the user:"


@dataclass
class RecordedCall:
    system: str
    messages: list[ChatTurn]

    @property
    def known(self) -> str:
        """Only the memory block of the system prompt (what was retrieved)."""
        return self.system.split(MEMORY_MARKER, 1)[-1]


@dataclass
class MockLLM:
    name: str = "mock"
    calls: list[RecordedCall] = field(default_factory=list)

    @property
    def last_call(self) -> RecordedCall:
        return self.calls[-1]

    def generate(self, system: str, messages: list[ChatTurn]) -> str:
        self.calls.append(RecordedCall(system, list(messages)))
        known = self.calls[-1].known
        facts = re.findall(r"^- (.+)$", known, flags=re.MULTILINE)
        language = re.search(r"^- Preferred language: (\w+)", known, flags=re.MULTILINE)
        question = messages[-1].content
        earlier = len(messages) - 1

        parts = []
        if language:
            parts.append(f"[{language.group(1)}]")
        parts.append(f'Regarding "{question}":')
        parts.append(("Based on what I know - " + "; ".join(facts) + ".") if facts else "I don't have saved details yet.")
        if earlier:
            parts.append(f"(I also considered our last {earlier} messages.)")
        return " ".join(parts)


@dataclass
class FailingLLM:
    """Always fails: used to test graceful degradation."""

    name: str = "failing"

    def generate(self, system: str, messages: list[ChatTurn]) -> str:
        from app.llm.base import LLMError

        raise LLMError("provider is down", retryable=True)
