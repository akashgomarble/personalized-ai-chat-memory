"""FastAPI app: wiring + HTTP endpoints. Business logic lives in app.service.

Run with:  uvicorn app.main:create_app --factory --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response

from app.config import Settings
from app.db import Database
from app.history import ConversationStore
from app.llm.base import LLMClient
from app.llm.embeddings import Embedder
from app.llm.factory import build_embedder, build_llm
from app.memory.extractor import LLMExtractor, RuleBasedExtractor
from app.memory.models import Memory
from app.memory.retriever import MemoryRetriever
from app.memory.store import MemoryStore
from app.schemas import ChatRequest, ChatResponse, MemoriesResponse, MemoryChangeOut, MemoryOut
from app.service import ChatService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _memory_out(m: Memory) -> MemoryOut:
    return MemoryOut(key=m.key, label=m.label, value=m.value, category=m.category)


def create_app(
    settings: Settings | None = None, llm: LLMClient | None = None, embedder: Embedder | None = None
) -> FastAPI:
    """App factory. Tests pass a mock LLM (and optionally a fake embedder) and a temporary database."""
    settings = settings or Settings.from_env()
    llm = llm or build_llm(settings)
    embedder = embedder or build_embedder(settings)
    db = Database(settings.db_path)
    memory_store = MemoryStore(db, embedder)

    service = ChatService(
        settings=settings,
        llm=llm,
        extractor=RuleBasedExtractor(),
        # hybrid: the LLM also extracts facts, in the background after each reply.
        background_extractor=LLMExtractor(llm) if settings.memory_extractor == "hybrid" else None,
        memory_store=memory_store,
        retriever=MemoryRetriever(memory_store, settings.max_memories, embedder, settings.semantic_threshold),
        conversations=ConversationStore(db),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        service.close()
        db.close()

    app = FastAPI(title="Personalized AI Chat", version="1.0.0", lifespan=lifespan)
    app.state.db, app.state.llm, app.state.embedder, app.state.service = db, llm, embedder, service

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "llm_provider": getattr(llm, "name", "unknown"),
            "retrieval": "keyword+semantic" if embedder else "keyword",
        }

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        result = service.chat(req.user_id, req.session_id, req.message)
        return ChatResponse(
            user_id=req.user_id,
            session_id=req.session_id,
            response=result.response,
            # Memory types used, as in the brief ("career_goal"); exact keys are in memories_used.
            context_used=list(dict.fromkeys(m.base_key for m in result.memories_used)),
            memories_used=[_memory_out(m) for m in result.memories_used],
            memories_saved=[MemoryChangeOut(key=c.key, action=c.action, value=c.value) for c in result.memories_saved],
            history_messages_used=result.history_messages_used,
            degraded=result.degraded,
        )

    @app.get("/users/{user_id}/memories", response_model=MemoriesResponse)
    def list_memories(user_id: str) -> MemoriesResponse:
        return MemoriesResponse(user_id=user_id, memories=[_memory_out(m) for m in memory_store.active(user_id)])

    @app.delete("/users/{user_id}/memories/{key}", status_code=204, response_class=Response)
    def forget_memory(user_id: str, key: str) -> Response:
        if not memory_store.forget(user_id, key):
            raise HTTPException(status_code=404, detail="memory not found")
        return Response(status_code=204)

    return app
