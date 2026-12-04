from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.mock import MockLLM
from app.main import create_app


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(db_path=str(tmp_path / "test.db"), llm_provider="mock")


@pytest.fixture
def llm() -> MockLLM:
    return MockLLM()


@pytest.fixture
def client(settings: Settings, llm: MockLLM) -> Iterator[TestClient]:
    with TestClient(create_app(settings, llm)) as c:
        yield c


ChatFn = Callable[..., dict]


@pytest.fixture
def chat(client: TestClient) -> ChatFn:
    """chat("message", session="s1", user="u1") -> response JSON (asserts HTTP 200)."""

    def _chat(message: str, session: str = "s1", user: str = "u1") -> dict:
        res = client.post("/chat", json={"user_id": user, "session_id": session, "message": message})
        assert res.status_code == 200, res.text
        return res.json()

    return _chat
