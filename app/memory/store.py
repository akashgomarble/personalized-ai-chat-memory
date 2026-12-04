"""Persistence for long-term memories, and the write policy that keeps them safe.

Two kinds of slots:

- Single-valued (language_preference, name, location, occupation, ...): a new value
  replaces the old one. These come from narrow, precise patterns.
- Multi-valued (goals, interests, situations, notes): keys carry a suffix
  (career_goal:planning_to_switch_jobs_next_year), so several can be true at once.

The write policy for multi-valued memories is ADD-ONLY by default:

- A new goal is ADDED next to existing ones. It never silently replaces them.
- It REPLACES the user's other goals in that topic only on an explicit correction
  ("actually ... instead", "changed my mind").
- A goal is RETRACTED only when the user negates the same action ("not switching
  jobs" retracts the goal containing "switch"; "don't want to stay" does not).
- Near-duplicates ("cricket" vs "playing cricket") are merged, not added twice.

So a misread message can at worst ADD a visible, forgettable memory; it can never
destroy a correct one. Replaced and retracted rows are kept (status + superseded_by)
for history. One active row per (user, key) is enforced by a partial unique index.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

from app.db import Database
from app.llm.embeddings import Embedder
from app.memory.models import Memory, MemoryCandidate, MemoryChange, base_key, is_goal, is_multi_valued, label_for
from app.text import content_stems, normalize, stem, time_stems

# Words that say *that* a plan changed, not *which* plan.
_PLAN_STEMS = {stem(w) for w in (
    "plan planning want going think thinking look looking consider anymore longer instead actually changed mind "
    "about idea dropped cancelled canceled scrapped gave given called off not don't won't never").split()}
DUPLICATE_OVERLAP = 0.6

_ACTIVE_FILTER = "status = 'active' AND (expires_at IS NULL OR expires_at > ?)"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _row_to_memory(row: sqlite3.Row) -> Memory:
    return Memory(
        id=row["id"], user_id=row["user_id"], key=row["key"], category=row["category"], value=row["value"],
        importance=row["importance"], confidence=row["confidence"], source=row["source"],
        created_at=row["created_at"], updated_at=row["updated_at"],
        embedding=json.loads(row["embedding"]) if row["embedding"] else None,
    )


def embedding_text(key: str, value: str) -> str:
    """What gets embedded for a memory: its label gives the bare value its meaning."""
    return f"{label_for(key)}: {value}"


def _meaning(value: str) -> set[str]:
    """Content stems without plan words or time words: what the memory is *about*."""
    stems = content_stems(value) - _PLAN_STEMS
    return stems - time_stems(stems)


def _near_duplicate(a: str, b: str) -> bool:
    sa, sb = _meaning(a), _meaning(b)
    if not sa or not sb:
        return False
    if sa <= sb or sb <= sa:  # "cricket" vs "playing cricket"
        return True
    return len(sa & sb) / len(sa | sb) >= DUPLICATE_OVERLAP


class MemoryStore:
    # A weaker, inferred fact must not overwrite a much more certain one.
    OVERRIDE_MARGIN = 0.2

    def __init__(self, db: Database, embedder: Embedder | None = None) -> None:
        self._db = db
        self._embedder = embedder

    # ------------------------------------------------------------------ reads
    def active(self, user_id: str) -> list[Memory]:
        rows = self._db.query(
            f"SELECT * FROM memories WHERE user_id = ? AND {_ACTIVE_FILTER} ORDER BY updated_at DESC",
            (user_id, _now()),
        )
        return [_row_to_memory(r) for r in rows]

    def history(self, user_id: str, key_prefix: str) -> list[sqlite3.Row]:
        """All versions of a slot (any suffix), newest first."""
        return self._db.query(
            "SELECT * FROM memories WHERE user_id = ? AND (key = ? OR key LIKE ?) ORDER BY id DESC",
            (user_id, key_prefix, f"{key_prefix}:%"),
        )

    # ----------------------------------------------------------------- writes
    def apply(self, user_id: str, session_id: str, candidates: list[MemoryCandidate]) -> list[MemoryChange]:
        """Apply candidates in one transaction and report what changed."""
        if not candidates:
            return []
        # Embed outside the transaction (a network call), one batch per message.
        vectors: dict[str, list[float]] = {}
        to_embed = [c for c in candidates if not c.retract]
        if self._embedder and to_embed:
            embedded = self._embedder.embed([embedding_text(c.key, c.value) for c in to_embed])
            if embedded:
                vectors = {c.key: v for c, v in zip(to_embed, embedded)}
        changes: list[MemoryChange] = []
        now = _now()
        with self._db.transaction() as conn:
            for cand in candidates:
                changes.extend(self._apply_one(conn, user_id, session_id, cand, now, vectors.get(cand.key)))
        return changes

    def _active_rows(self, conn: sqlite3.Connection, user_id: str, base: str, now: str) -> list[sqlite3.Row]:
        return conn.execute(
            f"SELECT * FROM memories WHERE user_id = ? AND (key = ? OR key LIKE ?) AND {_ACTIVE_FILTER}",
            (user_id, base, f"{base}:%", now),
        ).fetchall()

    def _apply_one(
        self, conn: sqlite3.Connection, user_id: str, session_id: str, cand: MemoryCandidate, now: str,
        vector: list[float] | None = None,
    ) -> list[MemoryChange]:
        base = base_key(cand.key)

        if cand.retract:
            return self._retract(conn, base, cand, now, self._active_rows(conn, user_id, base, now))

        if not is_multi_valued(base):
            return [self._replace_single(conn, user_id, session_id, cand, now, vector)]

        existing = self._active_rows(conn, user_id, base, now)
        if cand.correction:
            # "Actually, I want to start a business instead": the user replaced their plan.
            same = [r for r in existing if r["key"] == cand.key or _near_duplicate(r["value"], cand.value)]
            if same:
                # This correction is already stored (e.g. the rules applied it before the
                # background LLM saw the same message): retire only the other plans.
                for row in existing:
                    if row not in same:
                        self._set_status(conn, row["id"], "superseded", now)
                return [MemoryChange(same[0]["key"], "unchanged", same[0]["value"])]
            for row in existing:
                self._set_status(conn, row["id"], "superseded", now)
            new_id = self._insert(conn, user_id, session_id, cand, now, vector)
            for row in existing:
                conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (new_id, row["id"]))
            return [MemoryChange(cand.key, "updated" if existing else "created", cand.value)]

        # The same plan can arrive under two goal slots (rules say career_goal, the LLM
        # says personal_goal), so goals are de-duplicated across every goal slot.
        candidates_for_dup = self._all_active_goals(conn, user_id, now) if is_goal(cand.key) else existing
        for row in candidates_for_dup:
            if row["key"] == cand.key or _near_duplicate(row["value"], cand.value):
                conn.execute("UPDATE memories SET updated_at = ? WHERE id = ?", (now, row["id"]))
                return [MemoryChange(row["key"], "unchanged", row["value"])]

        self._insert(conn, user_id, session_id, cand, now, vector)
        return [MemoryChange(cand.key, "created", cand.value)]

    @staticmethod
    def _all_active_goals(conn: sqlite3.Connection, user_id: str, now: str) -> list[sqlite3.Row]:
        return conn.execute(
            f"SELECT * FROM memories WHERE user_id = ? AND key LIKE '%\\_goal:%' ESCAPE '\\' AND {_ACTIVE_FILTER}",
            (user_id, now),
        ).fetchall()

    def _retract(
        self, conn: sqlite3.Connection, base: str, cand: MemoryCandidate, now: str, rows: list[sqlite3.Row]
    ) -> list[MemoryChange]:
        if cand.action:
            # Negated plan: only a goal containing that exact action is retracted.
            action = stem(cand.action.lower())
            targets = [r for r in rows if action in content_stems(r["value"])]
        else:
            # Explicit cancellation ("changed my mind about the job switch"): match on what it's about.
            said = _meaning(cand.value)
            targets = [r for r in rows if said & _meaning(r["value"])]
        for row in targets:
            self._set_status(conn, row["id"], "retracted", now)
        if targets:
            return [MemoryChange(r["key"], "retracted", r["value"]) for r in targets]
        # Nothing matched: the user's goals stay as they are.
        return [MemoryChange(r["key"], "kept_existing", r["value"]) for r in rows]

    def _replace_single(
        self, conn: sqlite3.Connection, user_id: str, session_id: str, cand: MemoryCandidate, now: str,
        vector: list[float] | None = None,
    ) -> MemoryChange:
        current = conn.execute(
            f"SELECT * FROM memories WHERE user_id = ? AND key = ? AND {_ACTIVE_FILTER}", (user_id, cand.key, now)
        ).fetchone()
        if current is not None and normalize(current["value"]) == normalize(cand.value):
            conn.execute(
                "UPDATE memories SET updated_at = ?, confidence = MAX(confidence, ?) WHERE id = ?",
                (now, cand.confidence, current["id"]),
            )
            return MemoryChange(cand.key, "unchanged", current["value"])
        if current is not None and cand.confidence + self.OVERRIDE_MARGIN < current["confidence"]:
            return MemoryChange(cand.key, "kept_existing", current["value"])
        # Also clears an expired-but-still-'active' row, so the unique slot index stays valid.
        conn.execute(
            "UPDATE memories SET status = 'superseded', updated_at = ? WHERE user_id = ? AND key = ? AND status = 'active'",
            (now, user_id, cand.key),
        )
        new_id = self._insert(conn, user_id, session_id, cand, now, vector)
        if current is not None:
            conn.execute("UPDATE memories SET superseded_by = ? WHERE id = ?", (new_id, current["id"]))
            return MemoryChange(cand.key, "updated", cand.value)
        return MemoryChange(cand.key, "created", cand.value)

    @staticmethod
    def _set_status(conn: sqlite3.Connection, memory_id: int, status: str, now: str) -> None:
        conn.execute("UPDATE memories SET status = ?, updated_at = ? WHERE id = ?", (status, now, memory_id))

    @staticmethod
    def _insert(
        conn: sqlite3.Connection, user_id: str, session_id: str, cand: MemoryCandidate, now: str,
        vector: list[float] | None = None,
    ) -> int:
        # An expired row can still hold this exact key as 'active'; retire it first.
        conn.execute(
            "UPDATE memories SET status = 'superseded' WHERE user_id = ? AND key = ? AND status = 'active'",
            (user_id, cand.key),
        )
        expires_at = None
        if cand.ttl_days:
            expires_at = (datetime.now(timezone.utc) + timedelta(days=cand.ttl_days)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        cur = conn.execute(
            """INSERT INTO memories
               (user_id, key, category, value, importance, confidence, source,
                source_session_id, created_at, updated_at, expires_at, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, cand.key, cand.category, cand.value, cand.importance, cand.confidence,
             cand.source, session_id, now, now, expires_at, json.dumps(vector) if vector else None),
        )
        return int(cur.lastrowid)

    def mark_used(self, memory_ids: list[int]) -> None:
        if not memory_ids:
            return
        placeholders = ",".join("?" * len(memory_ids))
        with self._db.transaction() as conn:
            conn.execute(f"UPDATE memories SET last_used_at = ? WHERE id IN ({placeholders})", (_now(), *memory_ids))

    def forget(self, user_id: str, key: str) -> bool:
        """User-requested deletion: an exact key, or every memory in a slot ("career_goal")."""
        with self._db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE user_id = ? AND (key = ? OR key LIKE ?)", (user_id, key, f"{key}:%")
            )
        return cur.rowcount > 0
