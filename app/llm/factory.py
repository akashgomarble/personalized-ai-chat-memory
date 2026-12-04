"""Build the configured LLM client. The only place that knows provider names."""

from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMClient
from app.llm.embeddings import Embedder
from app.llm.mock import MockLLM
from app.llm.resilient import FallbackLLM


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "mock":
        return MockLLM()
    if settings.llm_provider == "openai":
        from app.llm.openai_client import OpenAILLM  # imported lazily: optional dependency

        primary = OpenAILLM(
            model=settings.llm_model,
            timeout_s=settings.llm_timeout_s,
            reasoning_effort=settings.llm_reasoning_effort or None,
        )
        providers: list[LLMClient] = [primary]
        if settings.llm_fallback_model:
            # Same provider, cheaper/other model: used only if the primary model fails.
            providers.append(OpenAILLM(model=settings.llm_fallback_model, timeout_s=settings.llm_timeout_s))
        return FallbackLLM(providers)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r} (use 'openai' or 'mock')")


def build_embedder(settings: Settings) -> Embedder | None:
    if settings.embeddings in ("", "none"):
        return None
    if settings.embeddings == "openai":
        from app.llm.embeddings import OpenAIEmbedder

        return OpenAIEmbedder(model=settings.embedding_model, timeout_s=settings.llm_timeout_s)
    raise ValueError(f"Unknown EMBEDDINGS: {settings.embeddings!r} (use 'openai' or 'none')")
