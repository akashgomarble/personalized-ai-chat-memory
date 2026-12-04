"""The chat use case: one place that orchestrates a turn end to end."""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from app.config import Settings
from app.history import ConversationStore
from app.llm.base import ChatTurn, LLMClient, LLMError
from app.memory.extractor import MemoryExtractor
from app.memory.models import Memory, MemoryChange, RetrievalResult
from app.memory.retriever import MemoryRetriever
from app.memory.store import MemoryStore
from app.prompt import build_messages, build_system_prompt

log = logging.getLogger(__name__)


@dataclass
class ChatResult:
    response: str
    memories_used: list[Memory]
    memories_saved: list[MemoryChange]
    retrieval: RetrievalResult
    history_messages_used: int
    degraded: bool


class ChatService:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        extractor: MemoryExtractor,
        memory_store: MemoryStore,
        retriever: MemoryRetriever,
        conversations: ConversationStore,
        background_extractor: MemoryExtractor | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._extractor = extractor
        self._memories = memory_store
        self._retriever = retriever
        self._conversations = conversations
        # Optional slower extractor (the LLM) that runs after the reply is sent,
        # so it never adds latency. Its facts are available from the next turn.
        self._background = background_extractor
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="memory") if background_extractor else None
        self._pending: list[Future] = []

    def chat(self, user_id: str, session_id: str, message: str) -> ChatResult:
        # 1. Short-term context: the last few messages of this session.
        history = self._conversations.recent(user_id, session_id, self._settings.history_messages)

        # 2. Learn from this message first, so a fact stated now
        #    ("...and I prefer Hindi, so what about my career?") is used now.
        saved = self._memories.apply(user_id, session_id, self._extractor.extract(message))

        # 3. Long-term context: only memories relevant to this question.
        retrieval = self._retriever.retrieve(user_id, message, history)

        # 4. Generate, degrading gracefully if every provider is down.
        system = build_system_prompt(retrieval.memories)
        degraded = False
        try:
            response = self._llm.generate(system, build_messages(history, message))
        except LLMError as exc:
            log.error("LLM unavailable for user=%s session=%s: %s", user_id, session_id, exc)
            response, degraded = self._fallback_response(retrieval.memories), True

        # 5. Persist the exchange. A fallback reply is not stored, so it can't
        #    pollute the history the model sees on the next turn.
        turns = [ChatTurn("user", message)] + ([] if degraded else [ChatTurn("assistant", response)])
        self._conversations.append(user_id, session_id, turns)

        # 6. Deeper extraction off the request path.
        if self._executor is not None:
            self._pending = [f for f in self._pending if not f.done()]
            self._pending.append(self._executor.submit(self._extract_in_background, user_id, session_id, message))

        return ChatResult(
            response=response,
            memories_used=retrieval.memories,
            memories_saved=[c for c in saved if c.action != "unchanged"],
            retrieval=retrieval,
            history_messages_used=len(history),
            degraded=degraded,
        )

    def _extract_in_background(self, user_id: str, session_id: str, message: str) -> None:
        try:
            candidates = self._background.extract(message) if self._background else []
            self._memories.apply(user_id, session_id, candidates)
        except Exception:  # never let a background job crash the worker
            log.exception("background memory extraction failed for user=%s", user_id)

    def wait_for_background(self, timeout: float | None = 10.0) -> None:
        """Block until queued background extraction finishes (tests and shutdown)."""
        for future in list(self._pending):
            future.result(timeout=timeout)
        self._pending.clear()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)

    @staticmethod
    def _fallback_response(memories: list[Memory]) -> str:
        base = "I'm having trouble reaching my guidance engine right now. Please try again in a moment."
        topical = [m for m in memories if not m.is_profile]
        if not topical:
            return base
        facts = "; ".join(f"{m.label.lower()}: {m.value}" for m in topical[:3])
        return f"{base} I still have your details saved ({facts}), so we can pick up right where we left off."
