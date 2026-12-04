"""Unit tests for deciding what to remember."""

from __future__ import annotations

import pytest

from app.llm.mock import MockLLM
from app.memory.extractor import LLMExtractor, RuleBasedExtractor
from tests.extraction_cases import SHOULD_IGNORE, SHOULD_STORE, expected_keys

extract = RuleBasedExtractor().extract


def as_dict(message: str) -> dict[str, str]:
    return {c.key: c.value for c in extract(message) if not c.retract}


@pytest.mark.parametrize(("message", "expected"), SHOULD_STORE)
def test_extracts_useful_facts(message: str, expected: dict[str, str]):
    assert as_dict(message) == expected_keys(expected)


@pytest.mark.parametrize("message", SHOULD_IGNORE)
def test_does_not_store_false_positives(message: str):
    assert extract(message) == []


def test_other_peoples_news_is_family_context_not_my_goal():
    [cand] = extract("My sister is getting married")
    assert cand.key.startswith("situation:") and cand.category == "family"


def test_feelings_expire():
    [cand] = extract("I'm feeling stressed about work")
    assert cand.ttl_days == 30


def test_retraction_carries_the_negated_action():
    [cand] = extract("I'm not planning to switch jobs anymore")
    assert (cand.key, cand.retract, cand.action) == ("career_goal", True, "switch")


def test_negating_a_different_action_is_not_a_switch_retraction():
    [cand] = extract("I don't want to stay in my current job")
    assert cand.retract and cand.action == "stay"  # the store won't match it to "switch jobs"


def test_feeling_is_not_mistaken_for_a_retraction():
    [cand] = extract("I'm not happy at my job")
    assert not cand.retract and cand.key.startswith("situation:")


def test_corrections_are_flagged():
    [cand] = extract("Actually, I want to start my own business instead.")
    assert cand.correction
    [plain] = extract("I want to start my own business")
    assert not plain.correction


def test_short_lived_plans_expire():
    [cand] = extract("I'm travelling to Goa this week for a trip")
    assert cand.key.startswith("travel_goal:") and cand.ttl_days == 7


class ScriptedLLM(MockLLM):
    def __init__(self, reply: str) -> None:
        super().__init__()
        self.reply = reply

    def generate(self, system, messages):  # type: ignore[override]
        super().generate(system, messages)
        return self.reply


def test_llm_extractor_validates_output():
    llm = ScriptedLLM(
        'Sure! [{"key": "career_goal", "category": "career", "value": "become a team lead", "importance": 9, "confidence": 0.9},'
        ' {"key": "BAD KEY!", "category": "career", "value": "x"},'
        ' {"key": "pet", "category": "not-a-category", "value": "dog"}]'
    )
    [cand] = LLMExtractor(llm).extract("I'd love to become a team lead someday")
    assert (cand.key, cand.value, cand.source) == ("career_goal:become_a_team_lead", "become a team lead", "llm")


def test_llm_extractor_skips_questions_without_calling_the_llm():
    llm = ScriptedLLM('[{"key": "career_goal", "category": "career", "value": "x"}]')
    assert LLMExtractor(llm).extract("I want to know about my career") == []
    assert llm.calls == []  # same write gate as the rules


def test_llm_extractor_survives_garbage():
    assert LLMExtractor(ScriptedLLM("no json here")).extract("I like tea") == []


def test_llm_personal_goal_with_a_topic_is_filed_under_that_topic():
    llm = ScriptedLLM('[{"key": "personal_goal", "category": "general", "value": "wants to start their own business"}]')
    [cand] = LLMExtractor(llm).extract("I want to start my own business")
    assert cand.key.startswith("career_goal:") and cand.category == "career"


def test_same_goal_from_rules_and_llm_is_stored_once(tmp_path):
    from app.db import Database
    from app.memory.models import MemoryCandidate, finalize_key
    from app.memory.store import MemoryStore

    store = MemoryStore(Database(str(tmp_path / "d.db")))
    store.apply("u", "s", [finalize_key(MemoryCandidate("career_goal", "career", "want to start my own business"))])
    [change] = store.apply("u", "s", [finalize_key(
        MemoryCandidate("personal_goal", "general", "wants to start their own business", source="llm"))])
    assert change.action == "unchanged"
    assert len(store.active("u")) == 1


def test_repeated_correction_keeps_the_stored_goal(tmp_path):
    from app.db import Database
    from app.memory.models import MemoryCandidate, finalize_key
    from app.memory.store import MemoryStore

    store = MemoryStore(Database(str(tmp_path / "d.db")))
    store.apply("u", "s", [finalize_key(MemoryCandidate("career_goal", "career", "planning to switch jobs"))])
    store.apply("u", "s", [finalize_key(MemoryCandidate("career_goal", "career", "want to start my own business", correction=True))])
    [change] = store.apply("u", "s", [finalize_key(
        MemoryCandidate("career_goal", "career", "start own business", correction=True, source="llm"))])
    assert change.action == "unchanged"
    assert [m.value for m in store.active("u")] == ["want to start my own business"]
