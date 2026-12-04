# Personalized AI Chat with Long-Term Memory

A FastAPI chat service that answers through an LLM. It uses **recent conversation history** for follow-up questions and **remembers useful facts** (goals, preferences, personal details, interests, situations) across sessions. Before each reply it **retrieves only the memories relevant to the current question**.

- **Stack:** Python 3.10+, FastAPI, SQLite, OpenAI (official `openai` SDK). The LLM sits behind a small interface, with a deterministic mock for tests.
- **Runs offline by default.** Tests, the demo and the server all work with the mock LLM and keyword retrieval.
- **With an OpenAI key**, you can also turn on semantic retrieval (embeddings) and background LLM extraction.
- **144 automated tests**, offline, about 1 second.
- **Two evaluation scripts** measure extraction and retrieval quality with precision and recall.
- **A real run against `gpt-5.4-mini`** is saved in [`docs/live_demo_output.txt`](docs/live_demo_output.txt).

### Assignment checklist

| Brief | Where |
|---|---|
| Python, FastAPI, any LLM, SQLite | `app/main.py` (FastAPI), `app/llm/openai_client.py` (OpenAI), `app/db.py` (SQLite schema) |
| A. `POST /chat` with `user_id`, `session_id`, `message` → `response`, `context_used` | [§2 API](#2-api), `app/schemas.py` |
| B. Recent history per session; follow-ups like "Why do you say that?" | `app/history.py` (last 6 messages), [§5 samples](#5-sample-requests-and-responses-real-run) step 4 |
| C. Save useful info (goals, preferences, interests, personal facts), not every message | `app/memory/extractor.py`, [§4.3](#43-deciding-what-to-remember-extraction) |
| D. Retrieve memories relevant to the question (career ≠ hobbies) | `app/memory/retriever.py`, [§4.4](#44-retrieving-relevant-memories) |
| E. LLM in a separate, swappable, mockable module | `app/llm/` (interface, OpenAI client, mock) |
| 4. At least 3 automated tests, with a mock LLM | 144 tests in `tests/`, [§7](#7-tests) |
| 6.2 README with install and run instructions | [§1 Quick start](#1-quick-start) |
| 6.3 Architecture and memory storage/retrieval explanation | [§3](#3-architecture), [§4](#4-memory-design) |
| 6.5 Sample API requests and responses | [§5](#5-sample-requests-and-responses-real-run), [`docs/live_demo_output.txt`](docs/live_demo_output.txt) |
| 8. Optional: memory correction, importance/confidence, expiry, LLM fallback | All four: [§4.2](#42-the-write-policy-a-misread-message-cant-destroy-a-correct-memory), [§8](#8-reliability) |

---

## 1. Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                            # 144 tests, offline
uvicorn app.main:create_app --factory --reload    # API with the mock LLM → http://127.0.0.1:8000/docs
python scripts/demo.py                            # the brief's example scenario, full JSON

# With a real model (your own key)
export OPENAI_API_KEY=sk-...
LLM_PROVIDER=openai EMBEDDINGS=openai MEMORY_EXTRACTOR=hybrid python scripts/demo.py
```

### Configuration (environment variables, see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `openai` or `mock` |
| `OPENAI_API_KEY` | | Needed for `openai` (LLM and embeddings) |
| `LLM_MODEL` | `gpt-5.4-mini` | Any Chat Completions model |
| `LLM_FALLBACK_MODEL` | empty | Second model tried if the first fails, e.g. `gpt-4o-mini` |
| `LLM_REASONING_EFFORT` | empty | Reasoning models only: `minimal` / `low` / `medium` / `high` |
| `EMBEDDINGS` | `none` | `openai` adds semantic retrieval (`text-embedding-3-small`) |
| `SEMANTIC_THRESHOLD` | `0.35` | Minimum similarity for a meaning-only match. Chosen with `scripts/eval_retrieval.py --sweep` |
| `MEMORY_EXTRACTOR` | `rules` | `hybrid` adds LLM fact extraction, run in the background after each reply |
| `HISTORY_MESSAGES` | `6` | Recent messages sent to the LLM (3 exchanges) |
| `MAX_MEMORIES` | `5` | Most topical memories per prompt (profile facts are added on top) |
| `DB_PATH` | `chat.db` | SQLite file |

---

## 2. API

### `POST /chat`

```json
{ "user_id": "user-123", "session_id": "session-1", "message": "What should I focus on for my career?" }
```

A real response from `gpt-5.4-mini`. The user had earlier said *"I'm planning to switch jobs next year, and I prefer advice in Hindi"* and *"I also love playing cricket on weekends."*

```json
{
  "user_id": "user-123",
  "session_id": "session-1",
  "response": "चूँकि आप अगले साल job switch plan कर रहे हैं, अभी career में इन 4 चीज़ों पर focus करें: 1) Core skill depth … 2) Switch-ready profile … 3) Market awareness … 4) Networking …",
  "context_used": ["language_preference", "career_goal"],
  "memories_used": [
    {"key": "language_preference", "label": "Preferred language", "value": "Hindi", "category": "preference"},
    {"key": "career_goal:planning_to_switch_jobs_next_year", "label": "Career goal", "value": "planning to switch jobs next year", "category": "career"}
  ],
  "memories_saved": [],
  "history_messages_used": 4,
  "degraded": false
}
```

| Field | Meaning |
|---|---|
| `context_used` | The **types** of memory given to the LLM, as in the brief |
| `memories_used` | The exact memories, so retrieval is easy to inspect. The cricket interest is correctly absent |
| `memories_saved` | What this message changed: `created`, `updated`, `retracted` or `kept_existing` |
| `history_messages_used` | How many recent messages were sent |
| `degraded` | `true` if every LLM provider failed and a fallback reply was returned |

| Other endpoints | Purpose |
|---|---|
| `GET /users/{user_id}/memories` | List a user's active memories |
| `DELETE /users/{user_id}/memories/{key}` | Forget one memory, or a whole slot (`career_goal`) |
| `GET /health` | Liveness, LLM provider and retrieval mode |

---

## 3. Architecture

```
POST /chat → ChatService.chat()                                           app/service.py
  1. history    ConversationStore.recent(session, 6)                      app/history.py
  2. learn      RuleBasedExtractor → MemoryStore.apply (write policy)     app/memory/extractor.py, store.py
  3. retrieve   MemoryRetriever: topic + words (+ meaning)                app/memory/retriever.py
  4. answer     system prompt + memories + history → LLMClient            app/prompt.py, app/llm/
                (all providers down → fallback reply, degraded=true)
  5. persist    user message + reply
  6. background (hybrid) LLMExtractor → MemoryStore.apply, after the reply is sent
```

| Module | Responsibility |
|---|---|
| `app/main.py` | App factory and endpoints, no business logic |
| `app/service.py` | One chat turn end to end, plus background extraction |
| `app/memory/extractor.py` | Decide what to remember: analyse each clause, then run small rules |
| `app/memory/lexicon.py` | Word lists only (English + romanized Hindi). Adding a language means adding words, not regexes |
| `app/memory/store.py` | Persistence **and the write policy** (add-only goals, corrections, retractions, de-duplication) |
| `app/memory/retriever.py` | Relevance scoring: topic, word overlap, optional semantic similarity |
| `app/llm/` | `base.py` (interface), `openai_client.py`, `embeddings.py`, `mock.py`, `resilient.py` (failover), `factory.py` |

The service depends only on interfaces (`LLMClient`, `Embedder`, `MemoryExtractor`), so providers can be swapped or mocked with one argument: `create_app(settings, llm, embedder)`.

### Project layout

```
app/
  main.py              FastAPI app factory + endpoints
  service.py           one chat turn end to end (+ background extraction)
  schemas.py           request/response models
  config.py            settings from environment variables
  db.py                SQLite schema + connection
  history.py           short-term memory: per-session message log
  prompt.py            system prompt + message shaping
  text.py              topic vocabulary, tokenising, stemming
  memory/
    extractor.py       what to remember (rules + optional LLM)
    lexicon.py         word lists (English + Hinglish)
    models.py          memory types, keys, labels
    store.py           persistence + write policy
    retriever.py       relevance scoring
  llm/
    base.py            LLMClient interface + errors
    openai_client.py   OpenAI Chat Completions
    embeddings.py      OpenAI embeddings (optional)
    mock.py            deterministic mock that records prompts
    resilient.py       failover across providers/models
    factory.py         builds the configured clients
tests/                 144 tests + labelled extraction/retrieval cases
scripts/               demo.py, eval_extraction.py, eval_retrieval.py
docs/                  real OpenAI run + LLM extraction eval output
```

---

## 4. Memory design

### 4.1 What is remembered

| Kind | Example | Key | Sent to the LLM |
|---|---|---|---|
| Preference | "I prefer advice in Hindi" | `language_preference` | Always |
| Identity | "My name is Priya", "I'm 28", "I live in Pune" | `name`, `age`, `location` | Always |
| Astro profile | "Born 4 March 1995 in Jaipur", "I'm a Leo" | `birth_details`, `zodiac_sign` | Always |
| Goals / plans | "I'm planning to switch jobs next year" | `career_goal:<slug>` (8 topics + `personal_goal`) | Questions on that topic, or open "future" questions |
| Current facts | "I'm a software engineer", "I'm married", "I have diabetes" | `occupation`, `relationship_status`, `health_condition:<slug>` | That topic |
| Situations | "My boss is toxic", "My sister is getting married", "I'm stressed about work" (expires after 30 days) | `situation:<slug>` | That topic |
| Interests | "I love playing cricket" | `interest:<slug>` | When the question is about it |
| Notes | "Remember that my exam is in May" | `note:<slug>` | Topic or word match |

Short history (the last 6 messages of the session) covers follow-ups. Long-term memory is per user, across sessions.

### Storage (SQLite)

```sql
-- Short-term memory: append-only conversation log, read per session.
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL, session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX idx_messages_session ON messages (user_id, session_id, id);

-- Long-term memory: one row per fact version.
CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,             -- language_preference, career_goal:<slug>, interest:<slug> ...
    category TEXT NOT NULL,        -- topic used for retrieval: career, relationship, preference ...
    value TEXT NOT NULL,           -- the fact, e.g. "planning to switch jobs next year"
    importance INTEGER, confidence REAL, source TEXT,   -- rules | llm
    source_session_id TEXT,
    status TEXT NOT NULL,          -- active | superseded | retracted  (never deleted by the system)
    superseded_by INTEGER,         -- link to the row that replaced it
    created_at TEXT, updated_at TEXT, last_used_at TEXT,
    expires_at TEXT,               -- short-lived facts drop out of retrieval automatically
    embedding TEXT                 -- JSON vector, only when EMBEDDINGS=openai
);
-- At most one active row per (user, key).
CREATE UNIQUE INDEX uq_memories_active_slot ON memories (user_id, key) WHERE status = 'active';
CREATE INDEX idx_memories_user_category ON memories (user_id, status, category);
```

Outdated facts are **invalidated, not deleted**:
- A correction marks the old row `superseded`.
- A cancellation marks it `retracted`.
- Short-lived facts expire through `expires_at`.

Retrieval reads only active, unexpired rows. The only hard delete is `DELETE /users/{id}/memories/{key}`, because when a user asks to forget something, it should really be removed.

### 4.2 The write policy: a misread message can't destroy a correct memory

The first review found that ordinary messages ("I want to learn what the stars say about my job", "I don't want to stay in my current job") could **overwrite or delete** a stored goal. Adding more patterns can't fully prevent that, so the fix is in how memories are **written** (`store.py`).

- **Single-valued slots** (language, name, location, occupation…) are replaced by a new value. They come from narrow, precise patterns.
- **Goals, interests and situations are multi-valued and ADD-ONLY.** A new goal is added *next to* existing ones and never silently replaces them.
- **Replace only on an explicit correction** ("actually … instead", "changed my mind"). The user's other goals in that topic are then marked `superseded`, and history is kept.
- **Retract only the same action.** "Not planning to **switch** jobs" retracts the goal containing *switch*. "I don't want to **stay** in my job" retracts nothing.
- **Near-duplicates are merged**, including across goal slots, so "cricket" and "playing cricket" become one memory, as do the rules' `career_goal` and the LLM's `personal_goal` for the same plan.
- A one-active-row-per-key rule is enforced by a partial unique index. Expired, superseded and retracted rows stay for history.

So the worst a misread message can do is **add** a visible memory, which the user can remove with `DELETE /users/{id}/memories/{key}`.

### 4.3 Deciding what to remember (extraction)

`extractor.py` works in two stages per clause.

1. **Analyse once:**
   - **act:** question / request / statement. *"I want to know about my career"* is a request.
   - **subject:** user / someone else / none. *"My sister is getting married"* is someone else.
   - **timing:** passing / short / lasting. *"…later"* is passing; *"this week"* expires in 7 days.
   - **topic:** from the shared vocabulary.
2. **Small rules**, first match wins: explicit note → profile facts → retraction → goal → current fact → interest → situation.

Questions, requests and passing remarks are dropped **before** any rule runs, so the rules don't need to defend against each other. Language requests ("Hindi please", "answer in English") are checked first because they are often imperative.

**Hybrid mode** (`MEMORY_EXTRACTOR=hybrid`) adds `LLMExtractor`. It:
- runs **in a background thread after the reply**, so it adds no latency;
- only runs on messages that pass the same filter;
- returns validated JSON;
- goes through the same write policy.

### 4.4 Retrieving relevant memories

```
score = 3·topic_match + min(word_overlap, 3) + 4·similarity (if ≥ threshold) + importance/10
```

- **Topic match.** A career question gets career memories, never cricket or marriage.
- **Word overlap.** "tips for my cricket match" finds the cricket interest. Time words ("next year", "2027") count only when the question has no topic, so "career next year" doesn't pull in "married next year".
- **Semantic similarity (optional, `EMBEDDINGS=openai`).** Each memory is embedded once when saved, and the question once per turn. This catches meaning without shared words: *"When will I tie the knot?"* → marriage goal; *"How can I keep my sugar levels in check?"* → diabetes.
- A memory with **no signal is excluded**. The top `MAX_MEMORIES` are kept.
- **Profile facts** (language, name, birth details) are always included.
- **Follow-ups** ("Why do you say that?" → "Can you elaborate?") inherit the topic of the latest message that had one. Statements never inherit.
- **Open questions** ("What does my future hold?") get the user's goals. "What do you remember about me?" gets everything.

---

## 5. Sample requests and responses (real run)

These are the brief's example scenario, run against **`gpt-5.4-mini`** with `EMBEDDINGS=openai MEMORY_EXTRACTOR=hybrid`. Responses are shortened; the full JSON is in [`docs/live_demo_output.txt`](docs/live_demo_output.txt). Reproduce with `LLM_PROVIDER=openai EMBEDDINGS=openai MEMORY_EXTRACTOR=hybrid python scripts/demo.py`, or run it offline with `python scripts/demo.py`.

**1. The user shares a plan and a preference** (session 1)

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"user_id":"user-123","session_id":"session-1","message":"I'\''m planning to switch jobs next year, and I prefer advice in Hindi."}'
```
```json
{
  "response": "यह एक अच्छा समय है तैयारी शुरू करने का। क्योंकि आप अगले साल job switch plan कर रहे हैं, अभी से 3 चीज़ों पर ध्यान दें: 1) अपने resume/LinkedIn को अपडेट करें 2) ... skills gap पहचानें 3) ... networking शुरू करें ...",
  "context_used": ["language_preference", "career_goal"],
  "memories_saved": [
    {"key": "career_goal:planning_to_switch_jobs_next_year", "action": "created", "value": "planning to switch jobs next year"},
    {"key": "language_preference", "action": "created", "value": "Hindi"}
  ],
  "history_messages_used": 0
}
```
Two facts are saved from one message, and the reply is already in Hindi.

**2. An unrelated interest**

```json
// "I also love playing cricket on weekends."
{ "context_used": ["language_preference", "interest"],
  "memories_saved": [{"key": "interest:playing_cricket", "action": "created", "value": "playing cricket"}] }
```

**3. A career question:** it gets the career goal and the language, **not** cricket.

```json
// "What should I focus on for my career?"
{
  "response": "चूँकि आप अगले साल job switch plan कर रहे हैं, अभी career में इन 4 चीज़ों पर focus करें: 1) Core skill depth ... 2) Switch-ready profile ... 3) Market awareness ... 4) Networking ...",
  "context_used": ["language_preference", "career_goal"],
  "memories_saved": [],
  "history_messages_used": 4
}
```

**4. A follow-up in the same session**, answered from recent history.

```json
// "Why do you say that?"
{
  "response": "मैंने यह इसलिए कहा क्योंकि आपने बताया कि आप अगले साल job switch करना चाहते हैं। ...",
  "context_used": ["language_preference", "career_goal"],
  "history_messages_used": 6
}
```

**5. A new session:** the long-term memory is recalled with no history.

```json
// session-2: "What do you remember about my career plans?"
{
  "response": "मैं जानता हूँ कि आप अगले साल नौकरी बदलने की योजना बना रहे हैं। ...",
  "context_used": ["language_preference", "career_goal"],
  "history_messages_used": 0
}
```

**6. An explicit correction replaces the old goal** (the old row is kept as `superseded`).

```json
// "Actually, I want to start my own business instead."
{
  "response": "समझ गया — अब मैं याद रखूँगा कि आपका career goal अपना खुद का business शुरू करना है। ...",
  "memories_saved": [{"key": "career_goal:want_to_start_my_own_business", "action": "updated", "value": "want to start my own business"}]
}
```

**7. An unrelated topic:** only the language preference is used; the career goal and cricket are not.

```json
// "Will I get married soon?"
{
  "response": "... मुझे आपकी जन्म तारीख, जन्म समय, और जन्म स्थान चाहिए। ...",
  "context_used": ["language_preference"]
}
```

**Inspect or forget memories**

```bash
curl -s localhost:8000/users/user-123/memories
# → career_goal:want_to_start_my_own_business, interest:playing_cricket, language_preference
curl -s -X DELETE localhost:8000/users/user-123/memories/interest:playing_cricket   # 204
```

---

## 6. Measured quality

All numbers come from scripts in this repo, using labelled cases in `tests/`.

| What | Script | Result |
|---|---|---|
| Rule extraction (88 cases: 58 store, 30 must-ignore), key + value | `python scripts/eval_extraction.py` | precision 100%, recall 100%, **but on a development set**: the rules were tuned on these cases |
| LLM extraction (`gpt-5.4-mini`), same cases, slot-level | `LLM_PROVIDER=openai python scripts/eval_extraction.py --llm` | precision 86%, recall 89% ([`docs/llm_extraction_eval.txt`](docs/llm_extraction_eval.txt)). Several "misses" are reasonable alternatives (e.g. "move to Canada for work" filed as a travel goal) |
| Retrieval, keyword only (12 questions) | `python scripts/eval_retrieval.py` | precision 100%, recall 73%. Misses "tie the knot", "my match", "sugar levels" |
| Retrieval, keyword + semantic | `EMBEDDINGS=openai python scripts/eval_retrieval.py --sweep` | precision 100%, recall 100% at threshold 0.35 (0.325 lets in one false positive; 0.375 misses one) |

**How to read these numbers.**
- The sets are small, and the rules and threshold were tuned on them, so they overstate real accuracy. The threshold margin is thin.
- The next step is a held-out set sampled from real, anonymised messages, labelled by an LLM and checked by a person.
- **Precision is tracked first**, because a wrong memory misleads every later answer, while a missing one only loses some personalisation.
- Every bug found becomes a labelled case before it is fixed.

---

## 7. Tests

```bash
pytest     # 144 tests, offline, about 1 s
```

| Requirement | Tests |
|---|---|
| Send a message, get a response | `test_send_message_and_receive_response`, `test_rejects_invalid_requests` |
| Memory saved and recalled in a later session | `test_memory_saved_and_recalled_in_new_session`, `test_career_question_uses_goal_and_language` |
| History supports follow-ups | `test_follow_up_question_gets_recent_history`, `test_follow_up_chain_keeps_the_topic`, `test_history_window_is_bounded` |
| Irrelevant memories excluded | `test_irrelevant_memories_are_excluded`, `test_time_words_do_not_leak_across_topics`, `test_statements_do_not_inherit_the_previous_topic` |
| Not every message is stored | `test_does_not_store_false_positives` (30 cases), `test_ordinary_messages_are_not_stored_as_memories` |
| Write policy (review findings) | `test_request_mentioning_the_stars_does_not_touch_goals`, `test_negating_a_different_action_does_not_delete_the_goal`, `test_a_new_goal_is_added_next_to_the_old_one`, `test_near_duplicate_interests_are_merged`, `test_same_goal_from_rules_and_llm_is_stored_once`, `test_repeated_correction_keeps_the_stored_goal` |
| Corrections, retraction, expiry, outage | `test_correction_updates_existing_memory`, `test_retraction_removes_a_goal`, `test_feelings_expire`, `test_llm_outage_returns_graceful_fallback` |
| Background extraction adds no latency | `test_hybrid_extraction_runs_after_the_reply` (the reply returns while extraction is still blocked) |
| LLM adapter | `test_openai_client_*`, `test_factory_builds_openai_with_fallback_model`, `test_llm_extractor_*` |

The mock LLM **records the exact prompt** it received, so tests check what context reached the model (`"cricket" not in llm.last_call.known`), not just that a reply came back.

---

## 8. Reliability

- **OpenAI errors** are mapped to one `LLMError` with a `retryable` flag (auth/bad request: no; 429, 5xx, network: yes). The SDK retries transient errors twice with backoff. Refusals, content filters and empty replies are not treated as answers.
- **Failover:** `LLM_FALLBACK_MODEL` adds a second model.
- **Graceful degradation:** if every provider fails, `/chat` still returns 200 with `degraded: true` and a reply built from saved memories. That reply isn't stored in history.
- **Embedding failure:** retrieval falls back to keywords, and the chat never fails because of it.
- **Input validation:** IDs are limited to 128 safe characters, messages to 4,000 characters, and blank messages are rejected (422).

---

## 9. Trade-offs and next steps

| Decision | Why | Limitation → next step |
|---|---|---|
| Rules as the default extractor | Free, instant, deterministic, testable without a key | The word lists still need to grow for new phrasings, and Devanagari script isn't covered. In production: LLM extraction as the primary path (already built: background, validated, same write policy), with the rules kept as a pre-filter and an offline fallback |
| Add-only goals with explicit correction | A misread message can't destroy a correct memory | Two contradictory goals can coexist without "actually/instead". The prompt shows both, and the user can delete one. Next: show memory dates in the prompt so the model can weigh recency |
| Keyword + optional semantic retrieval | Works offline. Meaning-based matches when a key is available | Threshold tuned on 12 questions. Grow the labelled set before trusting 0.35 |
| Synchronous rule extraction, before retrieval | A fact stated now is used in this reply | At scale, move all inferred writes to a queue; keep explicit "remember that" synchronous |
| SQLite, embeddings as JSON | Matches the brief, zero setup | Postgres + pgvector, partitioned by `user_id` |
| Fixed 6-message history | Bounded prompt | Rolling summary for long sessions |

**Scope.** The brief asks for a small solution. The core path (API, history, rules, store, keyword retrieval, one LLM client) is about half the code. Embeddings, background LLM extraction, failover and the eval scripts are optional layers, all off by default.

**Privacy.** Health and birth details are sensitive. In production they would be encrypted at rest, and users can see and delete them through the existing endpoints.
