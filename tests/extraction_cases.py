"""Labelled messages for the memory extractor.

Used by the unit tests and by `scripts/eval_extraction.py` (precision / recall).
Each case is (message, expected {slot: value}); an empty dict means "store nothing".
Slots are written without the per-value suffix ("career_goal", "interest");
`expected_keys()` adds it the same way the extractor does.
Add every bug you find here first, then fix it.
"""

from __future__ import annotations

from app.memory.models import base_key, is_multi_valued
from app.text import slugify


def expected_keys(expected: dict[str, str]) -> dict[str, str]:
    out = {}
    for key, value in expected.items():
        base = base_key(key)
        out[f"{base}:{slugify(value)}" if is_multi_valued(base) else base] = value
    return out

SHOULD_STORE: list[tuple[str, dict[str, str]]] = [
    # goals and plans
    ("I'm planning to switch jobs next year, and I prefer advice in Hindi.",
     {"career_goal": "planning to switch jobs next year", "language_preference": "Hindi"}),
    ("I want to switch my job", {"career_goal": "want to switch my job"}),
    ("Next year I will change my job", {"career_goal": "Next year I will change my job"}),
    ("My goal is to become a data scientist", {"career_goal": "become a data scientist"}),
    ("My goal is to become a manager", {"career_goal": "become a manager"}),
    ("I'm looking for a new job", {"career_goal": "looking for a new job"}),
    ("I'm going to switch jobs later this year", {"career_goal": "going to switch jobs later this year"}),
    ("I want to crack the UPSC exam", {"education_goal": "want to crack the UPSC exam"}),
    ("I'm thinking of buying a house", {"finance_goal": "thinking of buying a house"}),
    ("I want to buy a house", {"finance_goal": "want to buy a house"}),
    ("I'm planning to move to Canada for work", {"career_goal": "planning to move to Canada for work"}),
    ("I'm planning to move to Canada next year", {"travel_goal": "planning to move to Canada next year"}),
    ("I am getting married next month", {"relationship_goal": "getting married next month"}),
    ("Mujhe naukri badalni hai", {"career_goal": "Mujhe naukri badalni hai"}),
    # preferences
    ("Please reply in Tamil from now on.", {"language_preference": "Tamil"}),
    ("Please answer in Hindi", {"language_preference": "Hindi"}),
    ("Hindi please", {"language_preference": "Hindi"}),
    ("I prefer Hindi", {"language_preference": "Hindi"}),
    ("Hindi mein batao", {"language_preference": "Hindi"}),
    # identity and astro profile
    ("My name is Priya and I was born on 4 March 1995 in Jaipur", {"name": "Priya", "birth_details": "4 March 1995 in Jaipur"}),
    ("My birthday is 5 June 1996", {"birth_details": "5 June 1996"}),
    ("I'm a Leo", {"zodiac_sign": "Leo"}),
    ("I'm 28 years old", {"age": "28"}),
    ("I live in Bengaluru", {"location": "Bengaluru"}),
    ("I am based in Delhi", {"location": "Delhi"}),
    ("I live in Pune and I work as a teacher", {"location": "Pune", "occupation": "teacher"}),
    # current facts
    ("I'm a software engineer", {"occupation": "software engineer"}),
    ("I am married", {"relationship_status": "married"}),
    ("I have diabetes", {"health_condition": "diabetes"}),
    ("I'm dealing with anxiety", {"health_condition": "anxiety"}),
    # interests
    ("I love playing cricket", {"interest:playing_cricket": "playing cricket"}),
    ("I also really enjoy yoga", {"interest:yoga": "yoga"}),
    ("I'm interested in astrology", {"interest:astrology": "astrology"}),
    ("I'm a big fan of Bollywood movies", {"interest:bollywood_movies": "Bollywood movies"}),
    # situations (including facts about other people, stored as the user's situation)
    ("I have two kids", {"situation:i_have_two_kids": "I have two kids"}),
    ("My boss is toxic", {"situation:my_boss_is_toxic": "My boss is toxic"}),
    ("My sister is getting married", {"situation:my_sister_is_getting_married": "My sister is getting married"}),
    ("I'm feeling stressed about work", {"situation:i_m_feeling_stressed_about_work": "I'm feeling stressed about work"}),
    ("I'm not happy at my job", {"situation:i_m_not_happy_at_my_job": "I'm not happy at my job"}),
    # explicit
    ("Remember that my exam is in May", {"note:my_exam_is_in_may": "my exam is in May"}),
    # added after probing new phrasings (not tuned before they were written)
    ("I want to quit my job and start a bakery", {"career_goal": "want to quit my job and start a bakery"}),
    ("We are planning to have a baby next year", {"family_goal": "planning to have a baby next year"}),
    ("I'm hoping for a promotion", {"career_goal": "hoping for a promotion"}),
    ("Main shaadi karna chahta hoon", {"relationship_goal": "Main shaadi karna chahta hoon"}),
    ("I'm going to start my MBA in August", {"education_goal": "going to start my MBA in August"}),
    ("I'd love to settle abroad someday", {"travel_goal": "I'd love to settle abroad someday"}),
    ("I'm preparing for GATE", {"education_goal": "preparing for GATE"}),
    ("I want answers in simple English", {"language_preference": "English"}),
    ("My dream is to open a restaurant", {"career_goal": "open a restaurant"}),
    ("My dream is to see the northern lights", {"personal_goal": "see the northern lights"}),
    ("I recently got divorced", {"relationship_status": "divorced"}),
    ("I lost my job last month", {"situation:i_lost_my_job_last_month": "I lost my job last month"}),
    ("My parents want me to get married", {"situation:my_parents_want_me_to_get_married": "My parents want me to get married"}),
    # second review: sentences the reviewer wrote
    ("Planning to get married in 2027", {"relationship_goal": "Planning to get married in 2027"}),
    ("My plan is to save 10 lakhs", {"finance_goal": "save 10 lakhs"}),
    ("English only please", {"language_preference": "English"}),
    ("I also love cricket btw", {"interest": "cricket"}),
    ("Actually, I want to start my own business instead.", {"career_goal": "want to start my own business"}),
]

SHOULD_IGNORE: list[str] = [
    # questions
    "What should I focus on for my career?",
    "Will I get married next year?",
    "Why do you say that?",
    "Kya meri shaadi jaldi hogi?",
    # requests phrased as statements: they ask about a topic, they don't state a plan
    "I want to know about my career",
    "I want advice about my marriage",
    "I'd like to understand my horoscope",
    "I have a question about my career",
    "I need some guidance on my finances",
    "Tell me about my love life",
    "I don't want to talk about money",
    "My question is about career",
    # passing remarks
    "I'm going to the gym later",
    "I have a meeting tomorrow",
    "I'm going to the office today",
    # small talk, opinions, one-offs, hypotheticals
    "Tell me more",
    "Thanks, that's helpful",
    "I like your answer",
    "I like my job",
    "I love my wife",
    "I have no idea",
    "Explain it in simple words",
    "If I switch jobs, will it go well?",
    "I need to know if I should resign",
    "I want to understand my career prospects",
    "I want some tips for my interview tomorrow",
    # second review
    "I want to learn what the stars say about my job",
    "I'm getting coffee with my colleague",
    "I'm curious what my chart says about money",
    "Can you check my kundli for marriage?",
]
