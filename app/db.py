"""SQLite storage: schema + a thin connection helper.

Two tables:
- messages: the raw, append-only conversation log (source of truth for history).
- memories: distilled long-term facts, one *active* row per (user_id, key).
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_session
    ON messages (user_id, session_id, id);

CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       TEXT NOT NULL,
    key           TEXT NOT NULL,      -- slot, e.g. career_goal, language_preference, interest:cricket
    category      TEXT NOT NULL,      -- topic used for retrieval: career, preference, relationship...
    value         TEXT NOT NULL,      -- human-readable fact shown to the LLM
    importance    INTEGER NOT NULL DEFAULT 5,   -- 1..10, set once at write time
    confidence    REAL NOT NULL DEFAULT 0.8,    -- 0..1, from the extractor
    source        TEXT NOT NULL DEFAULT 'rules',-- rules | llm
    source_session_id TEXT,
    status        TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'retracted')),
    superseded_by INTEGER REFERENCES memories(id),
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    last_used_at  TEXT,
    expires_at    TEXT,
    embedding     TEXT                -- JSON vector, only when EMBEDDINGS is enabled
);
-- At most one active fact per slot per user: corrections supersede, never duplicate.
CREATE UNIQUE INDEX IF NOT EXISTS uq_memories_active_slot
    ON memories (user_id, key) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_memories_user_category
    ON memories (user_id, status, category);
"""


class Database:
    """One SQLite connection guarded by a lock.

    FastAPI runs sync endpoints in a thread pool, so the connection is shared
    across threads (check_same_thread=False) and writes are serialised by the lock.
    """

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._migrate()
        self._lock = threading.RLock()

    def _migrate(self) -> None:
        """Add columns introduced after a database file was first created."""
        columns = {r["name"] for r in self._conn.execute("PRAGMA table_info(memories)")}
        if "embedding" not in columns:
            self._conn.execute("ALTER TABLE memories ADD COLUMN embedding TEXT")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def close(self) -> None:
        self._conn.close()
