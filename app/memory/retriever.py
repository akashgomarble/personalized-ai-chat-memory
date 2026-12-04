"""Pick the memories relevant to the current question.

Scoring is deterministic and keyword based:

    score = 3 x topic_match + min(word_overlap, 3) + importance / 10

- topic_match: the memory's category is one of the question's topics
  (a career question gets career goals, not hobbies).
- word_overlap: shared content words, e.g. "cricket" in both. Time words
  ("next year") only count when the question has no topic of its own, so
  "career next year" doesn't pull in "married next year".
- importance: a small tie-breaker set when the memory was written.

A memory needs topic_match or word_overlap to be included. On top of that:

- Profile facts (language, name, birth details) are small and shape every answer,
  so they are always offered.
- Follow-ups with no topic ("Why do you say that?", "Can you elaborate?") inherit
  the topic of the most recent user message in the session that had one.
  Plain statements ("I love cricket") never inherit.
- Open questions about the future ("What does my future hold?") get the user's
  goals, since that is what a reading should speak to.
- "What do you remember about me?" gets everything.

Semantic signal (optional, EMBEDDINGS=openai): the question is embedded once and
compared with each memory's stored embedding. A memory whose meaning is close
enough (cosine >= SEMANTIC_THRESHOLD) is relevant even with no shared keyword or
topic word ("Is this a good time to ask for a raise?" -> career goal), and the
similarity adds to the score. Without embeddings, retrieval is keyword-only.
"""

from __future__ import annotations

import re

from app.llm.base import ChatTurn
from app.llm.embeddings import Embedder, cosine
from app.memory.models import Memory, RetrievalResult, is_goal
from app.memory.store import MemoryStore
from app.text import content_stems, detect_topics, normalize, time_stems

_RECALL = re.compile(
    r"\b(what|anything|everything)\b.*\b(remember|know|recall|stored|saved)\b"
    r"|\bwhat (?:have|did) i (?:tell|told|say|said|share|shared)\b"
)
# A message that continues the conversation rather than starting a new subject.
_FOLLOW_UP = re.compile(
    r"\?\s*$|^(why|how|what about|and|so|but|then|really|elaborate|explain|tell me more|go on|"
    r"can you|could you|what do you mean|meaning|kyun|kaise|aur)\b"
)
# Open questions where the user's goals are the right context.
_GENERAL = re.compile(
    r"\b(future|my life|life ahead|overall|horoscope|kundli|kundali|birth chart|my chart|reading|predictions?|"
    r"what lies ahead|coming year|next year|this year|upcoming|in store|destiny|bhavishya)\b"
)
MAX_OVERLAP = 3
TOPIC_WEIGHT = 3
SEMANTIC_WEIGHT = 4


class MemoryRetriever:
    def __init__(
        self,
        store: MemoryStore,
        max_memories: int = 5,
        embedder: Embedder | None = None,
        semantic_threshold: float = 0.35,
    ) -> None:
        self._store = store
        self._max = max_memories
        self._embedder = embedder
        self._threshold = semantic_threshold

    def retrieve(self, user_id: str, message: str, history: list[ChatTurn]) -> RetrievalResult:
        memories = self._store.active(user_id)
        text = normalize(message)
        result = RetrievalResult(recall_request=bool(_RECALL.search(text)))

        result.query_topics = detect_topics(message)
        if not result.query_topics and not result.recall_request and _FOLLOW_UP.search(text):
            for turn in reversed(history):  # most recent user message that had a topic
                if turn.role == "user" and (topics := detect_topics(turn.content)):
                    result.query_topics, result.topics_from_history = topics, True
                    break

        profile = [m for m in memories if m.is_profile]
        topical = [m for m in memories if not m.is_profile]
        by_importance = sorted(topical, key=lambda m: (m.importance, m.updated_at), reverse=True)

        if result.recall_request and not result.query_topics:
            chosen = by_importance[: self._max * 2]  # "what do you remember about me?"
        else:
            query_stems = content_stems(message)
            if result.query_topics:
                query_stems -= time_stems(query_stems)
            similarity = self._similarities(message, history, result.topics_from_history, topical)
            scored = [
                (self._score(m, result.query_topics, query_stems, similarity.get(m.id)), m) for m in topical
            ]
            relevant = sorted(
                ((s, m) for s, m in scored if s >= 1), key=lambda sm: (sm[0], sm[1].updated_at), reverse=True
            )
            chosen = [m for _, m in relevant[: self._max]]
            if not result.query_topics and _GENERAL.search(text):
                # "What does my future hold?": speak to the user's goals.
                chosen += [m for m in by_importance if is_goal(m.key) and m not in chosen]
                chosen = chosen[: self._max]

        result.memories = profile + chosen
        self._store.mark_used([m.id for m in result.memories])
        return result

    def _similarities(
        self, message: str, history: list[ChatTurn], follow_up: bool, memories: list[Memory]
    ) -> dict[int, float]:
        """Cosine similarity of the question to each embedded memory ({} without embeddings)."""
        if self._embedder is None or not any(m.embedding for m in memories):
            return {}
        query = message
        if follow_up:  # "Why do you say that?" means nothing alone: add the question it follows
            last = next((t.content for t in reversed(history) if t.role == "user"), "")
            query = f"{last}\n{message}"
        vectors = self._embedder.embed([query])
        if not vectors:
            return {}
        return {m.id: cosine(vectors[0], m.embedding) for m in memories if m.embedding}

    def _score(self, memory: Memory, topics: list[str], query_stems: set[str], similarity: float | None) -> float:
        topic_match = TOPIC_WEIGHT if memory.category in topics else 0
        overlap = min(len(query_stems & content_stems(memory.value)), MAX_OVERLAP)
        semantic = similarity is not None and similarity >= self._threshold
        if topic_match == 0 and overlap == 0 and not semantic:
            return 0.0
        return topic_match + overlap + (SEMANTIC_WEIGHT * similarity if semantic else 0) + memory.importance / 10
