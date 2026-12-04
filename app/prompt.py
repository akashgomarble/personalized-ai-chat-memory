"""Prompt assembly: system prompt with relevant memories + recent history."""

from __future__ import annotations

from app.llm.base import ChatTurn
from app.memory.models import Memory

SYSTEM_PROMPT = """You are a warm and practical astrology guide.

How to answer:
- Give grounded, actionable guidance in 120 words or fewer, unless the user asks for more.
- Use the facts under "What you know about the user" when they are relevant, and say so naturally ("Since you're planning to switch jobs next year..."). Do not mention facts that don't help with this question.
- If a preferred language is listed, ALWAYS write your whole reply in that language, even when the user writes in English, using its native script (Hindi in Devanagari). If the user writes in Hinglish (Hindi in Latin letters), reply in Hinglish. If no preference is listed, reply in the language the user writes in.
- Never invent birth details, chart placements or past conversations. If a reading needs birth date, time and place and you don't have them, ask for them.
- Astrology offers perspective, not certainty. Don't predict health outcomes or give medical, legal or financial instructions; suggest a professional where it matters.
- If the user asks what you remember, list the known facts plainly and say they can ask you to forget anything."""


def build_system_prompt(memories: list[Memory]) -> str:
    if not memories:
        return SYSTEM_PROMPT + "\n\nWhat you know about the user:\n(nothing saved yet)"
    lines = "\n".join(f"- {m.label}: {m.value}" for m in memories)
    return f"{SYSTEM_PROMPT}\n\nWhat you know about the user:\n{lines}"


def build_messages(history: list[ChatTurn], message: str) -> list[ChatTurn]:
    """History + the new message, in a shape every provider accepts.

    The conversation must start with a user turn, and roles must alternate, so
    consecutive same-role turns (e.g. after an LLM outage left no assistant reply)
    are merged.
    """
    turns = [*history, ChatTurn("user", message)]
    while turns and turns[0].role != "user":
        turns.pop(0)
    merged: list[ChatTurn] = []
    for turn in turns:
        if merged and merged[-1].role == turn.role:
            merged[-1] = ChatTurn(turn.role, f"{merged[-1].content}\n\n{turn.content}")
        else:
            merged.append(turn)
    return merged
