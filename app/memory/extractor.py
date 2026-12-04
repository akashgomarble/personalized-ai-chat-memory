"""Decide what is worth remembering from a user message.

The rule-based extractor works in two stages per clause:

1. analyse(): classify the clause ONCE on independent dimensions
     act      question | request | statement   ("I want to know about my career" is a request)
     subject  user | other | none              ("my sister is getting married" is about someone else)
     timing   passing | short | lasting        ("...later" is passing, "this week" is short)
     topic    career, relationship, ...        (from the shared topic vocabulary)
2. A short ordered list of small rules, each reading only that analysis.
   The first rule that returns a candidate wins.

Only *statements about the user* (or about people in the user's life) are kept.
Questions, requests and passing remarks are dropped before any rule runs, so the
rules don't need to defend against each other.

Words live in `lexicon.py` (English + romanized Hindi), not in the regexes here.

Writing is deliberately conservative, and the store adds a second line of defence:
goals are added, never silently replaced (see store.py).

LLMExtractor (optional, "hybrid" mode) asks the LLM for facts in the same shape.
It only runs on messages that pass the same gate, its output is validated, and
the service runs it in the background so the reply never waits for it.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Protocol

from app.llm.base import ChatTurn, LLMClient, LLMError
from app.memory import lexicon as L
from app.memory.models import MemoryCandidate, finalize_key
from app.text import TOPIC_KEYWORDS, detect_topics, normalize, slugify

log = logging.getLogger(__name__)


class MemoryExtractor(Protocol):
    def extract(self, message: str) -> list[MemoryCandidate]: ...


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Patterns built from the lexicon
# --------------------------------------------------------------------------- #

_LANGS = L.alt(L.LANGUAGE_NAMES)
_FIRST_PERSON = _rx(rf"\b(?:{L.alt(L.FIRST_PERSON['en'], L.FIRST_PERSON['hi'])})\b")
_QUESTION = _rx(rf"\?\s*$|^(?:{L.alt(L.QUESTION_WORDS['en'], L.QUESTION_WORDS['hi'])})\b|\b(?:if i|what if|suppose|imagine)\b")
_REQUEST = _rx(
    rf"\b(?:want|wanna|would like|'d like|need|wish|trying|try|hoping|hope|going|like|curious) to "
    rf"(?:{L.alt(L.COGNITIVE_VERBS)})\b"
    rf"|\b(?:have|got) (?:a |some |one |another )?(?:{L.alt(L.QUESTION_NOUNS)})\b"
    rf"|\b(?:want|need|would like|'d like|looking for|seeking|could use) (?:some |a |your )?(?:{L.alt(L.HELP_NOUNS)})\b"
    rf"|\b(?:tell|show|give) me\b|\b(?:talk|talking|discuss|discussing) about\b|\b(?:curious|wondering|wonder)\b"
    rf"|^my (?:question|query|doubt|request|message|point|concern) (?:is|was)\b"
    rf"|\b(?:want|need|would like|'d like)\b.*\b(?:{L.alt(L.READING_WORDS)})\b"
)
_OTHER_SUBJECT = _rx(
    rf"^(?:my|our|his|her|their) (?:\w+ )?(?:{L.alt(L.OTHER_PEOPLE)})\b|^(?:{L.alt(L.THIRD_PERSON)})\b"
)
# "going to" counts as intent only before a verb ("going to switch"), not a place ("going to the gym").
_WORD_INTENTS = tuple(p for p in (*L.INTENT["en"], *L.INTENT["hi"]) if p != "going to" and not p.startswith("'"))
_CONTRACTED_INTENTS = tuple(p for p in L.INTENT["en"] if p.startswith("'"))  # 'll, 'd like to ...
_INTENT_PHRASES = L.alt(_WORD_INTENTS)
_INTENT = _rx(
    rf"(?<![a-z])(?:{_INTENT_PHRASES})\b|(?:{L.alt(_CONTRACTED_INTENTS)})\b"
    r"|\bgoing to(?! (?:the|a|an|my|some|his|her|our|their)\b)"
)
_LIFE_EVENT = _rx(rf"\b(?:{L.alt(L.LIFE_EVENTS)})\b")
_GOAL_FRAME = _rx(rf"\bmy (?:main |biggest |big |long-term |only )?(?:{L.alt(L.GOAL_NOUNS)}) (?:is|was) (?:to )?")
_IMPLICIT_SUBJECT = _rx(rf"^(?:{_INTENT_PHRASES}|{L.alt(L.LIFE_EVENTS)})\b")  # "Planning to get married in 2027"
_PERSONAL_GOAL = _rx(
    r"\b(?:'d love to|would love to|want to|wish to|aspire to|hope to|dream of) "
    r"(?:become|be an?|open|start|build|own|see|visit|travel|live|write|run|climb|learn to)\b"
)
# "not planning to switch", "don't want to stay", "not switching": group 1 = plan word, group 2 = the action.
_NEGATED_PLAN = _rx(
    rf"\b(?:{L.alt(L.NEGATIONS)})\s+(?:(?:really|actually|be)\s+)?"
    r"(?:((?:planning|plan|want|wanting|going|thinking|looking|considering|gonna))\s+(?:to|of|about|on)?\s*)?"
    r"([a-z]+)"
)
_CANCEL = _rx(rf"\b(?:{L.alt(L.CANCEL_PHRASES)})\b")
_CORRECTION = _rx(rf"\b(?:{L.alt(L.CORRECTION_CUES)})\b")
_PASSING = _rx(rf"\b(?:{L.alt(L.PASSING_TIME)})\b|\blater\b(?! (?:this|next|in|on)\b)")
_SHORT = _rx(rf"\b(?:{L.alt(L.SHORT_TIME)})\b")
_STANDING_ORDER = _rx(r"\b(?:from now on|always|going forward|in future|in the future|henceforth)\b")

_LANG_PATTERNS = (
    _rx(rf"\bprefer ({_LANGS})\b"),
    _rx(rf"\b(?:prefer|want|like|need|would like)\b[^.]*?\bin (?:simple |plain |easy |basic |only )?({_LANGS})\b"),
    _rx(rf"\b(?:reply|respond|answer|talk|speak|write|explain|tell|say)\b[^.]*?\bin (?:simple |plain |easy |basic |only )?({_LANGS})\b"),
    _rx(rf"^(?:please )?(?:in )?({_LANGS})(?: (?:please|pls|only|language|thanks))*$"),
    _rx(rf"\b({_LANGS}) (?:mein|me|main) (?:batao|bataiye|boliye|bolo|samjhao|likho|jawab)\b"),
    _rx(rf"\b({_LANGS}) (?:is|would be) (?:better|preferred|easier) for me\b"),
)
_EXPLICIT = _rx(r"^(?:please )?(?:remember|note|keep in mind) that\s+(.{3,})$")
_NAME = _rx(r"\b(?:my name is|call me)\s+([a-z][a-z\-']{1,30})\b")
_BIRTH = (
    _rx(r"\bi was born (?:on|in|at)\s+(.+)$"),
    _rx(r"\bmy (?:birth ?date|birthday|date of birth|dob|birth time|time of birth|birth place|place of birth)\s+(?:is|was)\s+(.+)$"),
)
_ZODIAC = (
    _rx(rf"\bmy (?:zodiac|sun|moon|rising)?\s*(?:sign|rashi|rasi) is ({L.alt(L.ZODIAC_SIGNS)})\b"),
    _rx(rf"\bi(?:'m| am) an? ({L.alt(L.ZODIAC_SIGNS)})\b"),
)
_AGE = _rx(r"\bi(?:'m| am) (\d{1,2}) (?:years? old|yrs? old|y/?o)\b")
_RELATIONSHIP_STATUS = _rx(r"\bi(?:'m| am| (?:recently |just )?got) (single|married|engaged|divorced|separated|widowed|in a relationship)\b")
_I_AM = r"\bi(?:'m| am)?"
_LOCATION = (
    _rx(_I_AM + r" (?:live|stay|reside|based|living|staying) in ([a-z][a-z .\-]{1,40})$"),
    _rx(r"\bi(?:'ve| have)? ?(?:just |recently )?(?:moved|relocated) to ([a-z][a-z .\-]{1,40})$"),
    _rx(r"\bi(?:'m| am) from ([a-z][a-z .\-]{1,40})$"),
)
_OCCUPATION = (
    _rx(rf"\bi(?:'m| am) (?:working as )?an? ((?:[a-z]+ ){{0,3}}(?:{L.alt(L.PROFESSIONS)}))\b"),
    _rx(r"\bi work (?:as|at|in|for) (?:an? |the )?(.{3,60})$"),
)
_HEALTH = _rx(_I_AM + r" (?:have|suffer from|suffering from|dealing with|struggle with|struggling with|diagnosed with)\s+(.{3,60})$")
_INTEREST = _rx(
    _I_AM + r" (?:(?:really|also|absolutely|just|totally|truly|very|quite|so) ){0,2}"
    r"(?:love|enjoy|like|adore|into|interested in|passionate about|fond of|(?:a )?(?:big |huge )?fan of)\s+(.{3,60})$"
)
_SITUATION = _rx(
    rf"^i (?:recently |just )?(?:{L.alt(L.RECENT_EVENT_VERBS)})\b"
    r"|^(?:i have|i've got|i've)\b"
    r"|^my (?:\w+ ){0,2}(?:is|are|was|were|has|have|had|works|lives|keeps|wants|doesn't|does not)\b"
)
_FEELING = _rx(
    rf"^i(?:'m| am) (?:(?:feeling|not|really|very|so|quite|a bit|bit|kind of|kinda) )*(?:{L.alt(L.FEELINGS)})\b"
)
_TRAILING_FILLER = _rx(rf"(?:[ ,]+(?:{L.alt(L.TRAILING_FILLER, ('instead',))}))+$")
_LEADING_FILLER = _rx(rf"^(?:(?:{L.alt(L.LEADING_FILLER)})[, ]+)+")
_SPLIT = _rx(r"(?<=[.!?;])\s+|,\s*(?:and|but|also)\s+|\s+(?:and|but)\s+(?=i\b|i'm|my\b)")

MAX_CLAUSE_WORDS = 40
MAX_VALUE_CHARS = 200
FEELING_TTL_DAYS = 30
SHORT_TTL_DAYS = 7


# --------------------------------------------------------------------------- #
# Stage 1: analyse a clause once
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Clause:
    raw: str  # with leading filler ("Actually, ...") kept, used to spot corrections
    text: str  # cleaned, original casing
    norm: str  # lowercased
    act: str  # question | request | statement
    subject: str  # user | other | none
    timing: str  # passing | short | lasting
    topic: str | None
    topics: tuple[str, ...]


def analyse(raw: str) -> Clause:
    text = _LEADING_FILLER.sub("", raw.strip(" ,")).rstrip(".! ")
    norm = normalize(text)
    act = "question" if _QUESTION.search(norm) else "request" if _REQUEST.search(norm) else "statement"
    if _OTHER_SUBJECT.search(norm):
        subject = "other"
    elif _FIRST_PERSON.search(norm) or _IMPLICIT_SUBJECT.search(norm):
        subject = "user"
    else:
        subject = "none"
    timing = "passing" if _PASSING.search(norm) else "short" if _SHORT.search(norm) else "lasting"
    topics = tuple(detect_topics(norm))
    return Clause(raw, text, norm, act, subject, timing, topics[0] if topics else None, topics)


def clauses(message: str) -> list[Clause]:
    tidy = re.sub(r"\s+", " ", message.replace("’", "'").replace("‘", "'")).strip()
    return [analyse(part) for part in _SPLIT.split(tidy) if part.strip(" ,.!")]


def _storable(c: Clause) -> bool:
    """The write gate: only statements about the user (or their people), of sane length."""
    n_words = len(c.norm.split())
    return (
        c.act == "statement"
        and 2 <= n_words <= MAX_CLAUSE_WORDS
        and (c.subject != "none" or bool(_STANDING_ORDER.search(c.norm)))
    )


# --------------------------------------------------------------------------- #
# Stage 2: small rules, first match wins
# --------------------------------------------------------------------------- #

def _clean(text: str) -> str:
    text = _TRAILING_FILLER.sub("", text.strip(" .,!;:-\"'"))
    return text[:MAX_VALUE_CHARS].rstrip(" ,")


def _goal_value(text: str) -> str:
    """"I'm planning to switch jobs next year" -> "planning to switch jobs next year"."""
    value = re.sub(r"^(?:i'm|i am|i've|i have|i|im|we're|we are|we)\s+", "", text, flags=re.IGNORECASE)
    value = re.sub(r"^(?:been|really|also|currently|now)\s+", "", value, flags=re.IGNORECASE)
    value = _GOAL_FRAME.sub("", value, count=1) if _GOAL_FRAME.match(value) else value
    return _clean(value)


def _ttl(c: Clause) -> int | None:
    return SHORT_TTL_DAYS if c.timing == "short" else None


def language(c: Clause) -> MemoryCandidate | None:
    """Checked before the gate: language requests are often short or imperative."""
    for pattern in _LANG_PATTERNS:
        if m := pattern.search(c.norm):
            return MemoryCandidate("language_preference", "preference", m.group(1).capitalize(), importance=8, confidence=0.95)
    return None


def explicit_note(c: Clause) -> MemoryCandidate | None:
    if m := _EXPLICIT.search(c.text):
        fact = _clean(m.group(1))
        return MemoryCandidate("note", (detect_topics(fact) or ["general"])[0], fact, importance=8, confidence=1.0)
    return None


def profile_fact(c: Clause) -> MemoryCandidate | None:
    if m := _NAME.search(c.text):
        return MemoryCandidate("name", "identity", m.group(1).capitalize(), importance=7, confidence=0.9)
    for pattern in _BIRTH:
        if m := pattern.search(c.text):
            return MemoryCandidate("birth_details", "astro_profile", _clean(m.group(1)), importance=9, confidence=0.9)
    for pattern in _ZODIAC:
        if m := pattern.search(c.text):
            return MemoryCandidate("zodiac_sign", "astro_profile", m.group(1).capitalize(), importance=7, confidence=0.9)
    if m := _AGE.search(c.text):
        return MemoryCandidate("age", "identity", m.group(1), importance=5, confidence=0.9)
    if c.subject == "user" and (m := _RELATIONSHIP_STATUS.search(c.text)):
        return MemoryCandidate("relationship_status", "relationship", m.group(1).lower(), importance=7, confidence=0.9)
    return None


def retraction(c: Clause) -> MemoryCandidate | None:
    """"I'm not planning to switch jobs anymore" -> retract the goal that mentions *switch*.

    The candidate carries the negated action; the store only retracts a goal that
    contains it, so "I don't want to stay in my job" can't delete "switch jobs".
    """
    if c.subject != "user" or not c.topic:
        return None
    if _CANCEL.search(c.norm):
        action = None  # "changed my mind about the job switch": the store matches on the object words
    elif (m := _NEGATED_PLAN.search(c.norm)) and (m.group(1) or m.group(2).endswith("ing")):
        action = m.group(2)  # a negated *plan*, not "I'm not happy"
    else:
        return None
    return MemoryCandidate(f"{c.topic}_goal", c.topic, c.text, confidence=0.85, retract=True, action=action)


def goal(c: Clause) -> MemoryCandidate | None:
    """A plan: the user is the subject, it lasts, and it is forward-looking."""
    if c.subject != "user" or c.timing == "passing":
        return None
    if not (_INTENT.search(c.norm) or _LIFE_EVENT.search(c.norm) or _GOAL_FRAME.search(c.norm)):
        return None
    if _OCCUPATION[0].search(c.text):
        return None  # "I'm a software engineer planning..." is handled as occupation
    correction = bool(_CORRECTION.search(normalize(c.raw)))
    if c.topic:
        return MemoryCandidate(f"{c.topic}_goal", c.topic, _goal_value(c.text), importance=8, confidence=0.85,
                               ttl_days=_ttl(c), correction=correction)
    if _GOAL_FRAME.search(c.norm) or _PERSONAL_GOAL.search(c.norm):
        return MemoryCandidate("personal_goal", "general", _goal_value(c.text), importance=7, confidence=0.8,
                               correction=correction)
    return None


def current_fact(c: Clause) -> MemoryCandidate | None:
    if c.subject != "user":
        return None
    for pattern in _LOCATION:
        if m := pattern.search(c.text):
            return MemoryCandidate("location", "identity", _clean(m.group(1)).title(), importance=6, confidence=0.85)
    for pattern in _OCCUPATION:
        if m := pattern.search(c.text):
            return MemoryCandidate("occupation", "career", _clean(m.group(1)), importance=7, confidence=0.85)
    if (m := _HEALTH.search(c.text)) and "health" in detect_topics(m.group(1)):
        return MemoryCandidate("health_condition", "health", _clean(m.group(1)), importance=7, confidence=0.8)
    return None


def interest(c: Clause) -> MemoryCandidate | None:
    if c.subject != "user" or not (m := _INTEREST.search(c.text)):
        return None
    thing = _clean(m.group(1))
    if thing.lower().startswith(("my ", "your ", "it", "that", "this", "the way")):
        return None  # "I like my job" is an opinion, not a hobby
    return MemoryCandidate("interest", "interest", thing, importance=4, confidence=0.8)


def situation(c: Clause) -> MemoryCandidate | None:
    """Context about the user's life: "my boss is toxic", "my sister is getting married"."""
    if not c.topic or c.timing == "passing":
        return None
    if c.subject == "other" or _SITUATION.search(c.norm) or _FEELING.search(c.norm):
        topic = "family" if c.subject == "other" and "family" in c.topics else c.topic
        feeling = bool(_FEELING.search(c.norm))
        return MemoryCandidate("situation", topic, _clean(c.text), importance=6, confidence=0.75,
                               ttl_days=FEELING_TTL_DAYS if feeling else _ttl(c))
    return None


# Order matters only where two rules can both match:
# retraction before goal ("not planning to ..."), goal before current_fact
# ("planning to move to Canada" is a plan, not a home city).
RULES = (explicit_note, profile_fact, retraction, goal, current_fact, interest, situation)


class RuleBasedExtractor:
    def extract(self, message: str) -> list[MemoryCandidate]:
        found: dict[str, MemoryCandidate] = {}
        for c in clauses(message):
            cand = language(c)
            if cand is None and _storable(c):
                cand = next((r for rule in RULES if (r := rule(c))), None)
            if cand:
                cand = finalize_key(cand)
                found[cand.key] = cand  # a later clause wins within one message
        return list(found.values())


def worth_extracting(message: str) -> bool:
    """True if any clause could hold a durable fact (used to skip needless LLM calls)."""
    return any(language(c) or _storable(c) for c in clauses(message))


# --------------------------------------------------------------------------- #
# LLM extractor (optional, runs in the background)
# --------------------------------------------------------------------------- #

_ALLOWED_CATEGORIES = {*TOPIC_KEYWORDS, "preference", "identity", "astro_profile", "interest", "general"}
_KEY_RE = re.compile(r"^[a-z_]{3,40}$")

LLM_EXTRACTION_PROMPT = """You extract facts worth remembering about the user from ONE chat message, for an astrology assistant.
Return ONLY a JSON array, no prose. Each item:
{"key": slot, "category": one of %(categories)s, "value": short fact, "importance": 1-10, "confidence": 0-1,
 "retract": bool, "correction": bool}

Slots:
- language_preference, name, age, location, birth_details, zodiac_sign, occupation, relationship_status
- <topic>_goal for plans and goals, topic = career | finance | relationship | health | education | family | travel | spiritual
- personal_goal for a goal that fits no topic
- health_condition, interest
- situation for the user's current circumstances, feelings about an area of life, and news about people close to them
- note when the user says "remember that ..."

Store:
- plans, goals, preferences, personal facts, interests and situations that will matter in later conversations,
  in English or Hinglish. Example: "Mujhe naukri badalni hai" -> career_goal "wants to change jobs".
Do NOT store:
- questions or requests for advice, readings or predictions ("I want to know about my career" -> []);
- things happening today or in the next few hours ("going to the gym later" -> []);
- anything the user did not say. Never infer: do not compute a zodiac sign from a birth date.

Examples:
"I'm looking for a new job" -> [{"key":"career_goal","category":"career","value":"looking for a new job",...}]
"My boss is toxic" -> [{"key":"situation","category":"career","value":"boss is toxic",...}]
"My sister is getting married" -> [{"key":"situation","category":"family","value":"sister is getting married",...}]
"I'm not planning to switch jobs anymore" -> [{"key":"career_goal","category":"career","value":"switch jobs","retract":true,...}]
"Actually, I want to start a business instead" -> [{"key":"career_goal","category":"career","value":"start a business","correction":true,...}]
"Please answer in Hindi" -> [{"key":"language_preference","category":"preference","value":"Hindi",...}]
"What should I focus on?" -> []

Write values short, from the user's point of view. Return [] if nothing qualifies.""" % {"categories": sorted(_ALLOWED_CATEGORIES)}


class LLMExtractor:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def extract(self, message: str) -> list[MemoryCandidate]:
        if not worth_extracting(message):
            return []  # same write gate as the rules: questions and requests never reach the LLM
        try:
            raw = self._llm.generate(LLM_EXTRACTION_PROMPT, [ChatTurn("user", message)])
        except LLMError as exc:
            log.warning("LLM memory extraction failed: %s", exc)
            return []
        return self._parse(raw)

    @staticmethod
    def _parse(raw: str) -> list[MemoryCandidate]:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []
        try:
            items = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        out: list[MemoryCandidate] = []
        for item in items if isinstance(items, list) else []:
            try:
                key, category = str(item["key"]).lower(), str(item["category"]).lower()
                value = _clean(str(item["value"]))
                if not _KEY_RE.match(key) or category not in _ALLOWED_CATEGORIES or not value:
                    continue
                if key == "personal_goal" and (topics := detect_topics(value)):
                    key, category = f"{topics[0]}_goal", topics[0]  # file it where retrieval will look
                out.append(finalize_key(MemoryCandidate(
                    key=key,
                    category=category,
                    value=value,
                    importance=max(1, min(10, int(item.get("importance", 5)))),
                    confidence=max(0.0, min(1.0, float(item.get("confidence", 0.6)))),
                    source="llm",
                    retract=bool(item.get("retract", False)),
                    correction=bool(item.get("correction", False)),
                )))
            except (KeyError, TypeError, ValueError):
                continue
        return out


__all__ = ["LLMExtractor", "MemoryExtractor", "RuleBasedExtractor", "analyse", "clauses", "slugify", "worth_extracting"]
