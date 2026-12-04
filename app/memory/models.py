"""Memory data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# Categories that describe *who the user is* rather than a topic. They are small,
# shape every answer (language, name, birth details), so they are always offered
# to the LLM. Everything else must be relevant to the current question.
PROFILE_CATEGORIES = frozenset({"preference", "identity", "astro_profile"})

# Human-readable labels used in the prompt and in API output.
KEY_LABELS: dict[str, str] = {
    "language_preference": "Preferred language",
    "name": "Name",
    "age": "Age",
    "location": "Lives in",
    "birth_details": "Birth details",
    "zodiac_sign": "Zodiac sign",
    "occupation": "Occupation",
    "relationship_status": "Relationship status",
    "health_condition": "Health",
    "career_goal": "Career goal",
    "finance_goal": "Financial goal",
    "relationship_goal": "Relationship goal",
    "health_goal": "Health goal",
    "education_goal": "Education goal",
    "family_goal": "Family goal",
    "travel_goal": "Travel / relocation plan",
    "spiritual_goal": "Spiritual goal",
    "personal_goal": "Personal goal",
}


# Slots that can hold several values at once. Their keys get a ":<slug>" suffix,
# e.g. career_goal:planning_to_switch_jobs_next_year, interest:cricket.
MULTI_VALUED = frozenset({"interest", "situation", "note", "health_condition", "personal_goal"})
OTHER_LABELS = {"interest": "Interest", "note": "Note", "situation": "Current situation"}


def base_key(key: str) -> str:
    return key.partition(":")[0]


def is_multi_valued(base: str) -> bool:
    return base in MULTI_VALUED or base.endswith("_goal")


def is_goal(key: str) -> bool:
    return base_key(key).endswith("_goal")


def label_for(key: str) -> str:
    base = base_key(key)
    return KEY_LABELS.get(base) or OTHER_LABELS.get(base) or base.replace("_", " ").capitalize()


def finalize_key(cand: "MemoryCandidate") -> "MemoryCandidate":
    """Give multi-valued facts their own key; retractions keep the slot name."""
    from dataclasses import replace

    from app.text import slugify

    base = base_key(cand.key)
    if cand.retract or not is_multi_valued(base):
        return replace(cand, key=base)
    return replace(cand, key=f"{base}:{slugify(cand.value)}")


@dataclass(frozen=True)
class MemoryCandidate:
    """A fact proposed by an extractor; not yet persisted."""

    key: str  # slot: one active value per (user, key)
    category: str  # topic used for retrieval
    value: str  # short human-readable fact
    importance: int = 5  # 1..10
    confidence: float = 0.8  # 0..1
    source: Literal["rules", "llm"] = "rules"
    retract: bool = False  # True = "this is no longer true"
    ttl_days: int | None = None  # short-lived facts ("travelling this week")
    correction: bool = False  # "actually ... instead": replaces the user's other goals in this topic
    action: str | None = None  # for retractions: the negated action ("switch"); must appear in the goal


@dataclass(frozen=True)
class Memory:
    """A persisted, active memory."""

    id: int
    user_id: str
    key: str
    category: str
    value: str
    importance: int
    confidence: float
    source: str
    created_at: str
    updated_at: str
    embedding: list[float] | None = None

    @property
    def label(self) -> str:
        return label_for(self.key)

    @property
    def is_profile(self) -> bool:
        return self.category in PROFILE_CATEGORIES

    @property
    def base_key(self) -> str:
        return base_key(self.key)


MemoryAction = Literal["created", "updated", "unchanged", "kept_existing", "retracted"]


@dataclass(frozen=True)
class MemoryChange:
    key: str
    action: MemoryAction
    value: str


@dataclass
class RetrievalResult:
    memories: list[Memory] = field(default_factory=list)
    query_topics: list[str] = field(default_factory=list)
    topics_from_history: bool = False  # follow-up like "why?" inherited the last topic
    recall_request: bool = False  # "what do you remember about me?"
