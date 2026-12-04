"""Word lists used by the rule-based extractor: data only, no logic.

Each concept has an English list and a romanized-Hindi (Hinglish) list. Supporting
another language means adding words here, not editing regexes in the extractor.
Multi-word entries are fine ("thinking of"). Matching is case-insensitive.
"""

from __future__ import annotations

import re


def alt(*word_lists: tuple[str, ...]) -> str:
    """Regex alternation of all words, longest first so "planning" beats "plan"."""
    words = sorted({w for lst in word_lists for w in lst}, key=len, reverse=True)
    return "|".join(re.escape(w).replace(r"\ ", " ") for w in words)


LANGUAGE_NAMES = (
    "hindi", "english", "hinglish", "tamil", "telugu", "marathi", "bengali", "bangla", "gujarati",
    "kannada", "malayalam", "punjabi", "urdu", "odia", "assamese",
)
ZODIAC_SIGNS = (
    "aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpio", "sagittarius",
    "capricorn", "aquarius", "pisces",
    "mesh", "vrishabh", "mithun", "kark", "simha", "kanya", "tula", "vrishchik", "dhanu", "makar", "kumbh", "meen",
)
PROFESSIONS = (
    "engineer", "developer", "programmer", "teacher", "doctor", "designer", "manager", "student", "lawyer",
    "nurse", "analyst", "consultant", "accountant", "founder", "entrepreneur", "artist", "writer", "banker",
    "architect", "scientist", "professor", "businessman", "businesswoman", "homemaker", "freelancer", "marketer",
)

# Who the sentence is about.
FIRST_PERSON = {
    "en": ("i", "i'm", "im", "i've", "i'd", "i'll", "me", "my", "mine", "we", "we're", "we'll", "our", "us"),
    "hi": ("mujhe", "mujhko", "mera", "meri", "mere", "main", "mai", "hum", "humein", "hamara", "hamari", "apna", "apni"),
}
OTHER_PEOPLE = (
    "sister", "brother", "mother", "mom", "mum", "father", "dad", "parent", "parents", "son", "daughter", "kid",
    "kids", "children", "child", "wife", "husband", "partner", "boyfriend", "girlfriend", "fiance", "fiancee",
    "friend", "friends", "boss", "colleague", "colleagues", "cousin", "uncle", "aunt", "grandmother",
    "grandfather", "family", "in-laws", "manager", "team", "neighbour", "neighbor",
)
THIRD_PERSON = ("he", "she", "they", "someone", "people", "everyone")

# Question openers.
QUESTION_WORDS = {
    "en": ("what", "why", "how", "when", "where", "who", "which", "will", "would", "should", "could", "can",
           "do", "does", "did", "is", "are", "am", "tell me", "explain"),
    "hi": ("kya", "kab", "kaise", "kyun", "kyu", "kaun", "kitna", "kitni", "kahan"),
}

# Forward-looking phrases that make a statement a plan or goal.
INTENT = {
    "en": ("plan to", "plans to", "planning to", "planning on", "planning for", "want to", "wants to", "wanna",
           "hope to", "hoping to", "hoping for", "aim to", "aiming to", "aiming for", "intend to", "intending to",
           "thinking of", "thinking about", "looking to", "looking for", "going to", "gonna", "trying to",
           "preparing for", "preparing to", "wish to", "would like to", "'d like to", "would love to",
           "'d love to", "considering", "about to", "decided to", "will", "'ll", "shall", "seeking",
           "searching for", "hunting for", "aspire to", "aspiring to", "working towards", "working toward",
           "saving for", "saving up for"),
    "hi": ("chahta", "chahti", "chahte", "chahiye", "badalni hai", "badalna hai", "karna hai", "karni hai",
           "lena hai", "leni hai", "jana hai", "jaana hai", "banna hai", "banana hai", "soch raha", "soch rahi",
           "soch rahe", "irada", "plan hai", "plan kar"),
}
# Life events stated in the progressive ("I'm switching jobs", "I'm getting married").
LIFE_EVENTS = (
    "switching", "changing", "quitting", "leaving", "starting", "joining", "moving", "relocating", "shifting",
    "getting married", "getting engaged", "getting promoted", "getting divorced", "marrying", "buying",
    "selling", "applying", "launching", "opening", "retiring", "investing", "studying for", "taking up",
    "travelling", "traveling", "visiting", "flying to", "heading to", "going on a trip",
)
# "My plan is to ..." style frames.
GOAL_NOUNS = ("goal", "dream", "plan", "aim", "ambition", "target", "wish", "hope", "resolution")

# want/need/hope + these = asking about something, not planning it.
COGNITIVE_VERBS = (
    "know", "ask", "understand", "learn", "discuss", "talk", "hear", "check", "see", "find out", "figure out",
    "explore", "read", "clarify", "confirm", "get advice", "get guidance", "get a reading", "get predictions",
    "get some advice", "get some guidance", "get insight", "get insights",
)
# Words that mark a message as being about an astrology reading rather than a plan.
READING_WORDS = (
    "stars", "star", "planets", "planet", "chart", "horoscope", "kundli", "kundali", "reading", "prediction",
    "predictions", "transit", "dasha", "graha", "astrology says", "my sign says",
)
HELP_NOUNS = ("advice", "guidance", "tips", "help", "suggestion", "suggestions", "prediction", "predictions",
              "a reading", "reading", "insight", "insights", "remedy", "remedies")
QUESTION_NOUNS = ("question", "questions", "doubt", "doubts", "query", "queries", "concern")

# Corrections and cancellations.
CORRECTION_CUES = ("actually", "instead", "rather", "changed my mind", "change of plan", "change of plans",
                   "scratch that", "correction", "update", "now i want", "now i plan", "not anymore",
                   "no longer")
# Explicit cancellations. Negated plans ("not planning to switch") are handled separately,
# so the store can match the exact action against the stored goal.
CANCEL_PHRASES = ("dropped", "cancelled", "canceled", "gave up on", "given up on", "changed my mind about",
                  "scrapped", "called off", "dropped the idea of", "dropped the plan")
NEGATIONS = ("not", "no longer", "don't", "do not", "won't", "will not", "never", "nahi", "nahin")

# Time.
PASSING_TIME = ("right now", "today", "tonight", "this morning", "this afternoon", "this evening",
                "in a bit", "in a while", "in a few minutes", "in an hour", "aaj", "abhi")
SHORT_TIME = ("tomorrow", "this week", "this weekend", "next week", "kal")

FEELINGS = ("stressed", "unhappy", "happy", "worried", "anxious", "confused", "frustrated", "tired",
            "burnt out", "burned out", "bored", "stuck", "struggling", "excited", "nervous", "scared",
            "lonely", "upset", "overwhelmed", "demotivated", "satisfied", "pareshan", "khush")
RECENT_EVENT_VERBS = ("lost", "got", "quit", "left", "started", "joined", "failed", "passed", "cleared",
                      "bought", "sold", "finished", "completed", "moved")

# Filler that should not end up inside a stored value ("cricket btw").
TRAILING_FILLER = ("btw", "lol", "haha", "too", "as well", "also", "though", "tbh", "really", "a lot",
                   "so much", "very much", "on weekends", "on the weekends", "in my free time")
LEADING_FILLER = ("also", "actually", "so", "well", "btw", "by the way", "and", "but", "oh", "okay", "ok",
                  "hey", "hi", "hello", "fyi", "just so you know")
