"""End-to-end behaviour through the HTTP API, with a mock LLM that records its inputs."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.mock import FailingLLM, MockLLM
from app.main import create_app

PLAN = "I'm planning to switch jobs next year, and I prefer advice in Hindi."
SWITCH_GOAL = "career_goal:planning_to_switch_jobs_next_year"


def used_keys(body: dict) -> set[str]:
    """Exact memory keys that reached the LLM (context_used lists only their types)."""
    return {m["key"] for m in body["memories_used"]}


def active(client: TestClient, user: str = "u1") -> dict[str, str]:
    return {m["key"]: m["value"] for m in client.get(f"/users/{user}/memories").json()["memories"]}


# --- 1. A user can send a message and receive a response --------------------------

def test_send_message_and_receive_response(chat, llm: MockLLM):
    body = chat("What should I focus on for my career?")

    assert body["user_id"] == "u1" and body["session_id"] == "s1"
    assert body["response"]
    assert body["degraded"] is False
    assert len(llm.calls) == 1
    assert llm.last_call.messages[-1].content == "What should I focus on for my career?"


def test_rejects_invalid_requests(client: TestClient):
    assert client.post("/chat", json={"user_id": "u1", "session_id": "s1", "message": "   "}).status_code == 422
    assert client.post("/chat", json={"user_id": "u1", "message": "hi"}).status_code == 422


# --- 2. Useful memory is saved and retrieved in a later session -------------------

def test_memory_saved_and_recalled_in_new_session(chat, llm: MockLLM):
    first = chat(PLAN, session="s1")
    saved = {m["key"]: m["value"] for m in first["memories_saved"]}
    assert saved == {SWITCH_GOAL: "planning to switch jobs next year", "language_preference": "Hindi"}

    later = chat("What do you remember about my career plans?", session="s2")

    assert "career_goal" in later["context_used"]
    assert "switch jobs next year" in llm.last_call.known
    assert later["history_messages_used"] == 0  # new session: no short-term history


def test_career_question_uses_goal_and_language(chat, llm: MockLLM):
    chat(PLAN)
    body = chat("What should I focus on for my career?")

    assert set(body["context_used"]) == {"career_goal", "language_preference"}
    assert "Preferred language: Hindi" in llm.last_call.known


def test_ordinary_messages_are_not_stored_as_memories(chat, client: TestClient):
    for msg in ["What should I focus on for my career?", "Tell me more", "Thanks!", "Why do you say that?"]:
        assert chat(msg)["memories_saved"] == []
    assert client.get("/users/u1/memories").json()["memories"] == []


# --- 3. Recent conversation history supports a follow-up --------------------------

def test_follow_up_question_gets_recent_history(chat, llm: MockLLM):
    chat(PLAN)
    first = chat("What should I focus on for my career?")
    follow_up = chat("Why do you say that?")

    sent = [(t.role, t.content) for t in llm.last_call.messages]
    assert ("user", "What should I focus on for my career?") in sent
    assert ("assistant", first["response"]) in sent
    assert sent[-1] == ("user", "Why do you say that?")
    # The follow-up has no topic of its own, so it inherits "career" from the last question.
    assert "career_goal" in follow_up["context_used"]


def test_history_window_is_bounded(chat, llm: MockLLM, settings: Settings):
    for i in range(10):
        chat(f"Message number {i}")
    # history_messages earlier turns + the new user message
    assert len(llm.last_call.messages) == settings.history_messages + 1


def test_history_is_per_session_but_memory_is_per_user(chat, llm: MockLLM):
    chat(PLAN, session="s1")
    chat("Why do you say that?", session="s2")

    assert len(llm.last_call.messages) == 1  # nothing from s1's chat
    assert "Preferred language: Hindi" in llm.last_call.known  # profile carries across sessions


# --- 4. Irrelevant memories are excluded from the LLM context ----------------------

def test_irrelevant_memories_are_excluded(chat, llm: MockLLM):
    chat(PLAN)
    chat("I love playing cricket.")
    chat("I'm hoping to get married in 2027.")

    body = chat("What should I focus on for my career?", session="fresh")

    assert "career_goal" in body["context_used"]
    assert "interest" not in body["context_used"]
    assert "relationship_goal" not in body["context_used"]
    assert "cricket" not in llm.last_call.known
    assert "married" not in llm.last_call.known


def test_relationship_question_gets_relationship_memory_not_career(chat, llm: MockLLM):
    chat(PLAN)
    chat("I'm hoping to get married in 2027.")

    body = chat("Will my marriage happen soon?", session="fresh")

    assert "relationship_goal" in body["context_used"]
    assert "career_goal" not in body["context_used"]


def test_recall_everything_lists_all_memories(chat):
    chat(PLAN)
    chat("I love playing cricket.")
    body = chat("What do you remember about me?", session="fresh")
    assert {"career_goal", "language_preference", "interest"} <= set(body["context_used"])


def test_memories_are_isolated_between_users(chat, llm: MockLLM):
    chat(PLAN, user="alice")
    body = chat("What do you remember about my career plans?", user="bob")
    assert body["context_used"] == []
    assert "switch jobs" not in llm.last_call.known


# --- Optional enhancements ---------------------------------------------------------

def test_correction_updates_existing_memory(chat, client: TestClient):
    chat(PLAN)
    body = chat("Actually, I want to start my own business instead.")

    assert body["memories_saved"] == [
        {"key": "career_goal:want_to_start_my_own_business", "action": "updated", "value": "want to start my own business"}
    ]
    goals = [v for k, v in active(client).items() if k.startswith("career_goal")]
    assert goals == ["want to start my own business"]  # the explicit correction replaced the old plan


def test_language_preference_can_change(chat, llm: MockLLM):
    chat(PLAN)
    chat("Please reply in English from now on.")
    chat("What should I focus on for my career?")
    assert "Preferred language: English" in llm.last_call.known
    assert "Hindi" not in llm.last_call.known


def test_retraction_removes_a_goal(chat, client: TestClient):
    chat(PLAN)
    body = chat("I'm not planning to switch jobs anymore.")
    assert body["memories_saved"] == [
        {"key": SWITCH_GOAL, "action": "retracted", "value": "planning to switch jobs next year"}
    ]
    assert not any(k.startswith("career_goal") for k in active(client))


def test_user_can_forget_a_memory(chat, client: TestClient):
    chat(PLAN)
    assert client.delete("/users/u1/memories/career_goal").status_code == 204
    assert client.delete("/users/u1/memories/career_goal").status_code == 404
    keys = {m["key"] for m in client.get("/users/u1/memories").json()["memories"]}
    assert keys == {"language_preference"}


def test_llm_outage_returns_graceful_fallback(tmp_path):
    with TestClient(create_app(Settings(db_path=str(tmp_path / "t.db")), FailingLLM())) as client:
        ok = client.post("/chat", json={"user_id": "u1", "session_id": "s1", "message": PLAN})
        body = client.post(
            "/chat", json={"user_id": "u1", "session_id": "s1", "message": "What should I focus on for my career?"}
        ).json()

    assert ok.status_code == 200
    assert body["degraded"] is True
    assert "trouble reaching" in body["response"]
    assert "switch jobs next year" in body["response"]  # memory still works without the LLM
    assert body["history_messages_used"] == 1  # only the user message was stored, not the fallback text


def test_situation_memory_follows_its_topic(chat, llm: MockLLM):
    chat("My boss is toxic.")
    chat("I have two kids.")

    career = chat("How can I grow in my career?", session="fresh")
    assert "situation:my_boss_is_toxic" in used_keys(career)
    assert "situation:i_have_two_kids" not in used_keys(career)

    family = chat("Any advice for my family life?", session="fresh2")
    assert "situation:i_have_two_kids" in used_keys(family)
    assert "situation:my_boss_is_toxic" not in used_keys(family)


# --- Regressions from code review ----------------------------------------------------

def test_asking_about_a_topic_does_not_overwrite_the_stated_goal(chat, client: TestClient):
    chat(PLAN)
    body = chat("I want to know about my career")
    assert body["memories_saved"] == []
    assert "career_goal" in body["context_used"]
    goals = [v for k, v in active(client).items() if k.startswith("career_goal")]
    assert goals == ["planning to switch jobs next year"]


def test_follow_up_chain_keeps_the_topic(chat):
    chat(PLAN)
    chat("What should I focus on for my career?", session="f")
    chat("Why do you say that?", session="f")
    body = chat("Can you elaborate?", session="f")
    assert "career_goal" in body["context_used"]


def test_statements_do_not_inherit_the_previous_topic(chat):
    chat(PLAN)
    chat("What should I focus on for my career?")
    body = chat("I also love playing cricket on weekends.")
    assert "career_goal" not in body["context_used"]


def test_open_future_questions_get_the_users_goals(chat):
    chat(PLAN)
    chat("I'm hoping to get married in 2027.")
    chat("I love playing cricket.")
    body = chat("What does my future hold?", session="fresh")
    assert {"career_goal", "relationship_goal"} <= set(body["context_used"])
    assert "interest" not in body["context_used"]


def test_time_words_do_not_leak_across_topics(chat):
    chat(PLAN)  # career ... next year
    chat("I'm planning to get married next year.")
    body = chat("What should I focus on for my career next year?", session="fresh")
    assert "career_goal" in body["context_used"]
    assert "relationship_goal" not in body["context_used"]


def test_topicless_time_question_uses_time_overlap(chat):
    chat(PLAN)
    body = chat("Tell me about next year", session="fresh")
    assert "career_goal" in body["context_used"]


def test_hinglish_goal_is_remembered_and_used(chat):
    chat("Mujhe naukri badalni hai")
    body = chat("Should I accept the new offer?", session="fresh")
    assert "career_goal" in body["context_used"]



# --- Second review: ordinary messages must never overwrite or delete a goal ---------

def test_request_mentioning_the_stars_does_not_touch_goals(chat, client: TestClient):
    chat(PLAN)
    body = chat("I want to learn what the stars say about my job")
    assert body["memories_saved"] == []
    assert active(client)[SWITCH_GOAL] == "planning to switch jobs next year"


def test_negating_a_different_action_does_not_delete_the_goal(chat, client: TestClient):
    chat(PLAN)
    body = chat("I don't want to stay in my current job")
    assert all(c["action"] != "retracted" for c in body["memories_saved"])
    assert SWITCH_GOAL in active(client)


def test_a_new_goal_is_added_next_to_the_old_one(chat, client: TestClient):
    chat(PLAN)
    chat("I'm hoping for a promotion")  # no correction words: both plans can be true
    goals = sorted(v for k, v in active(client).items() if k.startswith("career_goal"))
    assert goals == ["hoping for a promotion", "planning to switch jobs next year"]


def test_cancelling_by_topic_retracts_the_matching_goal(chat, client: TestClient):
    chat(PLAN)
    chat("I changed my mind about the job switch")
    assert SWITCH_GOAL not in active(client)


def test_near_duplicate_interests_are_merged(chat, client: TestClient):
    chat("I love playing cricket.")
    body = chat("I also love cricket btw")
    assert body["memories_saved"] == []
    assert [k for k in active(client) if k.startswith("interest")] == ["interest:playing_cricket"]


def test_vocabulary_gaps_from_review(chat):
    chat(PLAN)
    chat("I'm planning to get married in 2027.")
    assert "career_goal" in chat("Is this a good time to ask for a raise?", session="a")["context_used"]
    assert "relationship_goal" in chat("How will 2027 be for me?", session="b")["context_used"]


def test_hybrid_extraction_runs_after_the_reply(tmp_path):
    """The LLM extractor must not delay the reply; its facts arrive for the next turn."""
    import threading

    from app.llm.base import ChatTurn

    release = threading.Event()

    class SlowExtractionLLM(MockLLM):
        def generate(self, system: str, messages: list[ChatTurn]) -> str:
            if system.startswith("You extract facts"):
                release.wait(timeout=5)  # extraction is blocked until the test releases it
                return '[{"key": "interest", "category": "interest", "value": "Carnatic music"}]'
            return super().generate(system, messages)

    settings = Settings(db_path=str(tmp_path / "h.db"), memory_extractor="hybrid")
    app = create_app(settings, SlowExtractionLLM())
    with TestClient(app) as client:
        res = client.post("/chat", json={"user_id": "u1", "session_id": "s1", "message": "I have been learning Carnatic music"})
        assert res.status_code == 200  # replied while extraction was still blocked
        assert "interest:carnatic_music" not in active(client)
        release.set()
        app.state.service.wait_for_background()
        assert active(client)["interest:carnatic_music"] == "Carnatic music"
