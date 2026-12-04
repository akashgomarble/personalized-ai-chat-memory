"""Short-term memory: the raw per-session message log."""

from __future__ import annotations

from app.db import Database
from app.llm.base import ChatTurn


class ConversationStore:
    def __init__(self, db: Database) -> None:
        self._db = db

    def recent(self, user_id: str, session_id: str, limit: int) -> list[ChatTurn]:
        """The last `limit` messages of this session, oldest first."""
        if limit <= 0:
            return []
        rows = self._db.query(
            """SELECT role, content FROM messages
               WHERE user_id = ? AND session_id = ?
               ORDER BY id DESC LIMIT ?""",
            (user_id, session_id, limit),
        )
        return [ChatTurn(r["role"], r["content"]) for r in reversed(rows)]

    def append(self, user_id: str, session_id: str, turns: list[ChatTurn]) -> None:
        with self._db.transaction() as conn:
            conn.executemany(
                "INSERT INTO messages (user_id, session_id, role, content) VALUES (?, ?, ?, ?)",
                [(user_id, session_id, t.role, t.content) for t in turns],
            )
