"""Runtime settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    db_path: str = "chat.db"
    # "openai" for a real model, "mock" for offline/deterministic runs.
    llm_provider: str = "mock"
    llm_model: str = "gpt-5.4-mini"
    # Optional second model tried if the primary fails (e.g. "gpt-4o-mini"). Empty = none.
    llm_fallback_model: str = ""
    # Optional: "minimal" | "low" | "medium" | "high". Only for reasoning models; empty = not sent.
    llm_reasoning_effort: str = ""
    llm_timeout_s: float = 30.0
    # Number of recent messages (user + assistant) sent to the LLM. 6 = 3 exchanges.
    history_messages: int = 6
    # Max topical long-term memories put in the prompt per turn (profile facts are extra).
    max_memories: int = 5
    # "rules" (deterministic, default) or "hybrid" (rules + LLM extraction in the background).
    memory_extractor: str = "rules"
    # "none" (keyword retrieval only) or "openai" (adds semantic retrieval).
    embeddings: str = "none"
    embedding_model: str = "text-embedding-3-small"
    # Minimum cosine similarity for a memory to count as relevant on meaning alone.
    semantic_threshold: float = 0.35  # chosen with scripts/eval_retrieval.py --sweep

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            db_path=os.getenv("DB_PATH", cls.db_path),
            llm_provider=os.getenv("LLM_PROVIDER", cls.llm_provider).lower(),
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", cls.llm_fallback_model),
            llm_reasoning_effort=os.getenv("LLM_REASONING_EFFORT", cls.llm_reasoning_effort),
            llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", cls.llm_timeout_s)),
            history_messages=int(os.getenv("HISTORY_MESSAGES", cls.history_messages)),
            max_memories=int(os.getenv("MAX_MEMORIES", cls.max_memories)),
            memory_extractor=os.getenv("MEMORY_EXTRACTOR", cls.memory_extractor).lower(),
            embeddings=os.getenv("EMBEDDINGS", cls.embeddings).lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            semantic_threshold=float(os.getenv("SEMANTIC_THRESHOLD", cls.semantic_threshold)),
        )
