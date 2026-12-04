"""Run the assignment's example scenario end to end and print every request/response.

    python scripts/demo.py                         # offline, mock LLM
    LLM_PROVIDER=openai python scripts/demo.py     # real model (needs OPENAI_API_KEY)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

SCENARIO = [
    ("session-1", "I'm planning to switch jobs next year, and I prefer advice in Hindi."),
    ("session-1", "I also love playing cricket on weekends."),
    ("session-1", "What should I focus on for my career?"),
    ("session-1", "Why do you say that?"),
    ("session-2", "What do you remember about my career plans?"),
    ("session-2", "Actually, I want to start my own business instead."),
    ("session-2", "Will I get married soon?"),
]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings.from_env()  # set LLM_PROVIDER / EMBEDDINGS / MEMORY_EXTRACTOR to try other modes
        settings = Settings(**{**settings.__dict__, "db_path": os.path.join(tmp, "demo.db")})
        with TestClient(create_app(settings)) as client:
            for session_id, message in SCENARIO:
                request = {"user_id": "user-123", "session_id": session_id, "message": message}
                response = client.post("/chat", json=request).json()
                print("POST /chat")
                print(json.dumps(request, ensure_ascii=False, indent=2))
                print("->")
                print(json.dumps(response, ensure_ascii=False, indent=2))
                print("-" * 70)
            app = client.app
            app.state.service.wait_for_background()  # let hybrid extraction finish before listing
            print("GET /users/user-123/memories")
            print(json.dumps(client.get("/users/user-123/memories").json(), ensure_ascii=False, indent=2))
            _print_usage(app.state.llm, app.state.embedder)


def _print_usage(llm, embedder) -> None:
    """Token totals for the run (real providers only), so cost can be checked."""
    providers = [p for p in getattr(llm, "_providers", [llm]) if isinstance(getattr(p, "calls", None), int)]
    calls = sum(p.calls for p in providers)
    if not calls and embedder is None:
        return
    prompt = sum(getattr(p, "prompt_tokens", 0) for p in providers)
    completion = sum(getattr(p, "completion_tokens", 0) for p in providers)
    print("-" * 70)
    print(f"LLM calls: {calls}, prompt tokens: {prompt}, completion tokens: {completion}")
    if embedder is not None:
        print(f"embedding calls: {embedder.calls}, tokens: {embedder.tokens}")


if __name__ == "__main__":
    main()
