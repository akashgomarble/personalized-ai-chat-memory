"""Labelled retrieval cases: which saved memories a question should (and should not) get.

Used by `scripts/eval_retrieval.py` to measure keyword-only vs keyword+semantic
retrieval, and to choose SEMANTIC_THRESHOLD from data instead of guessing it.
Profile facts (language, name, ...) are always included, so they aren't listed.
"""

from __future__ import annotations

# The user's saved memories (what they said earlier).
STATEMENTS = [
    "I'm planning to switch jobs next year",
    "I'm planning to get married in 2027",
    "I love playing cricket",
    "I want to buy a house",
    "I have two kids",
    "I have diabetes",
    "I'm preparing for GATE",
]

# question -> memory key prefixes that SHOULD be retrieved (anything else is a false positive)
QUESTIONS: list[tuple[str, set[str]]] = [
    ("What should I focus on for my career?", {"career_goal"}),
    ("Is this a good time to ask for a raise?", {"career_goal"}),
    ("Should I accept the new offer?", {"career_goal"}),
    ("Will my love life improve this year?", {"relationship_goal"}),
    ("When will I tie the knot?", {"relationship_goal"}),
    ("Can I afford a bigger home?", {"finance_goal"}),
    ("Any tips for my match this weekend?", {"interest"}),
    ("How can I keep my sugar levels in check?", {"health_condition"}),
    ("Will I crack my exam?", {"education_goal"}),
    ("How do I balance work and parenting?", {"career_goal", "situation"}),
    ("What colour should I wear today?", set()),
    ("What is my lucky number?", set()),
]
