"""Tiny text utilities shared by memory extraction and retrieval.

Retrieval is keyword based on purpose (the brief says embeddings are not required):
each memory has a topic *category*, and a question is mapped to topics with the
same vocabulary. That keeps writes and reads consistent and fully testable.
"""

from __future__ import annotations

import re
from collections import Counter

# Topic vocabulary. Keys are memory categories; values are stems or phrases.
# A word matches a stem when it starts with it ("marri" matches married/marriage);
# short ambiguous words use "=word" for an exact match ("=son" must not match "song").
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "career": (
        "job", "career", "=work", "working", "office", "boss", "promotion", "promot", "salary",
        "interview", "resign", "quit", "business", "startup", "profession", "employ",
        "company", "manager", "apprais", "=hike", "freelanc", "layoff", "laid off",
        "switch job", "switching job", "=role", "workplace", "colleague", "entrepreneur",
        "job offer", "=offer", "=raise", "increment", "professional", "career growth", "engineer", "developer", "scientist", "analyst",
        "designer", "lawyer", "consultant", "accountant", "architect", "=ceo", "founder",
        # Hinglish (romanized Hindi)
        "restaurant", "bakery", "=cafe", "=shop", "own brand",
        "naukri", "=kaam", "vyapar", "=dhandha",
    ),
    "finance": (
        "money", "financ", "invest", "saving", "save money", "loan", "debt", "wealth",
        "property", "stock", "income", "budget", "=house", "=flat", "home loan", "real estate", "=emi",
        "=rich", "wealthy", "=save", "=lakh", "=lakhs", "=crore", "=crores", "afford", "=car",
        "paisa", "paise", "=dhan", "=karz", "=karza",
    ),
    "relationship": (
        "marriage", "marri", "marry", "wedding", "partner", "boyfriend", "girlfriend",
        "spouse", "husband", "wife", "love life", "relationship", "dating", "divorc",
        "breakup", "break up", "engage", "soulmate", "compatib", "match making", "matchmaking",
        "shaadi", "shadi", "=vivah", "rishta", "=pyaar", "=pyar",
    ),
    "health": (
        "health", "=ill", "illness", "disease", "diabet", "sleep", "stress", "anxi", "fitness",
        "weight", "surgery", "=pain", "diet", "exercis", "blood pressure", "=bp", "sehat", "bimari",
        "workout", "work out", "gym",
    ),
    "education": (
        "study", "studies", "exam", "college", "universit", "degree", "mba", "master",
        "course", "school", "admission", "scholarship", "upsc", "neet", "jee", "gate exam",
        "phd", "certification", "=gate", "padhai", "pariksha",
    ),
    "family": (
        "family", "parent", "mother", "father", "=mom", "=dad", "=son", "daughter", "child",
        "kids", "baby", "pregnan", "brother", "sister", "in-law", "in law",
        "parivaar", "parivar", "bacche", "=beta", "=beti",
    ),
    "travel": (
        "travel", "trip", "abroad", "relocat", "visa", "settle", "overseas", "vacation",
        "move to", "moving to", "migrat", "videsh", "yatra",
    ),
    "spiritual": (
        "spiritual", "meditat", "puja", "pooja", "temple", "mantra", "karma", "remed",
        "gemstone", "dosha", "vrat",
    ),
}

# Priority when two topics tie (career first: it's the most common question).
TOPIC_PRIORITY = tuple(TOPIC_KEYWORDS)

STOPWORDS = frozenset(
    """a an the and or but if then so to of in on at for from by with about as into
    is am are was were be been being do does did have has had will would should can
    could may might must shall i me my mine myself you your yours we our us he she it
    they them their this that these those what which who whom why how when where
    there here any some all more most very just also too not no yes please tell
    give know think want like need focus really much many one get say said""".split()
)

# Time words: useful when a question has no topic ("Tell me about next year"),
# noise when it does ("career next year" must not pull in "married next year").
TIME_WORDS = frozenset(
    """next year month week today tomorrow future soon now later this coming upcoming""".split()
)

_WORD_RE = re.compile(r"[a-z][a-z'\-]*|\b(?:19|20)\d\d\b")


def normalize(text: str) -> str:
    """Lowercase, straighten quotes, collapse whitespace."""
    text = text.replace("’", "'").replace("‘", "'").lower()
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    return _WORD_RE.findall(normalize(text))


def is_time_word(word: str) -> bool:
    return word in TIME_WORDS or word.isdigit()


def stem(word: str) -> str:
    """Very small suffix stripper; good enough for keyword overlap."""
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_stems(text: str) -> set[str]:
    """Stems of the meaningful words in text (stopwords removed)."""
    return {stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 2}


def time_stems(stems: set[str]) -> set[str]:
    return {s for s in stems if s.isdigit() or s in _TIME_STEMS}


def _matches(keyword: str, text_words: list[str], text_norm: str) -> bool:
    """Phrases match as substrings, "=word" matches the exact word (or its plural),
    and other keywords match as word prefixes (stems)."""
    if " " in keyword or "-" in keyword:
        return re.search(rf"\b{re.escape(keyword)}", text_norm) is not None
    if keyword.startswith("="):
        exact = keyword[1:]
        return any(w in (exact, exact + "s") for w in text_words)
    return any(w.startswith(keyword) for w in text_words)


def topic_scores(text: str) -> Counter[str]:
    """How many keywords of each topic appear in the text."""
    norm = normalize(text)
    toks = words(norm)
    scores: Counter[str] = Counter()
    for topic, keywords in TOPIC_KEYWORDS.items():
        hits = sum(1 for k in keywords if _matches(k, toks, norm))
        if hits:
            scores[topic] = hits
    return scores


def detect_topics(text: str) -> list[str]:
    """Topics mentioned in text, strongest first (ties broken by TOPIC_PRIORITY)."""
    scores = topic_scores(text)
    return sorted(scores, key=lambda t: (-scores[t], TOPIC_PRIORITY.index(t)))


def primary_topic(text: str) -> str | None:
    topics = detect_topics(text)
    return topics[0] if topics else None


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", normalize(text)).strip("_")
    return slug[:max_len].rstrip("_") or "item"


_TIME_STEMS = {stem(w) for w in TIME_WORDS}
