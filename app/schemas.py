"""HTTP request/response models."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

_ID = dict(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:\-]+$")


class ChatRequest(BaseModel):
    user_id: str = Field(..., **_ID, examples=["user-123"])
    session_id: str = Field(..., **_ID, examples=["session-456"])
    message: str = Field(..., min_length=1, max_length=4000, examples=["What should I focus on for my career?"])

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v.strip()


class MemoryOut(BaseModel):
    key: str
    label: str
    value: str
    category: str


class MemoryChangeOut(BaseModel):
    key: str
    action: str
    value: str


class ChatResponse(BaseModel):
    user_id: str
    session_id: str
    response: str
    context_used: list[str] = Field(description="Keys of the long-term memories given to the LLM.")
    memories_used: list[MemoryOut]
    memories_saved: list[MemoryChangeOut]
    history_messages_used: int
    degraded: bool = Field(description="True when the LLM was unavailable and a fallback reply was returned.")


class MemoriesResponse(BaseModel):
    user_id: str
    memories: list[MemoryOut]
