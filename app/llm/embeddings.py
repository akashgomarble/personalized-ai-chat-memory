"""Text embeddings for semantic memory retrieval (optional).

With EMBEDDINGS=openai, every memory is embedded once when saved and every question
once per turn. Retrieval then matches on meaning ("ask for a raise" finds a career
goal) instead of relying only on the keyword vocabulary.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Protocol

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        """One vector per text, or None if embedding is unavailable (callers fall back to keywords)."""
        ...


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", timeout_s: float = 15.0, client: Any | None = None) -> None:
        import openai

        self._client = client or openai.OpenAI(timeout=timeout_s, max_retries=2)
        self._model = model
        self.calls = 0
        self.tokens = 0

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return []
        try:
            res = self._client.embeddings.create(model=self._model, input=texts)
        except Exception as exc:  # embeddings are an enhancement: never fail the chat over them
            log.warning("embedding failed, falling back to keyword retrieval: %s", exc)
            return None
        self.calls += 1
        self.tokens += getattr(getattr(res, "usage", None), "total_tokens", 0) or 0
        return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
