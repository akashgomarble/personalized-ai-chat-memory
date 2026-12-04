"""The LLM layer is swappable and fails safely."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.llm.base import ChatTurn, LLMError, LLMUnavailable
from app.llm.mock import FailingLLM, MockLLM
from app.llm.openai_client import OpenAILLM
from app.llm.resilient import FallbackLLM
from app.prompt import build_messages

MSGS = [ChatTurn("user", "hello")]


def test_fallback_uses_next_provider():
    backup = MockLLM(name="backup")
    llm = FallbackLLM([FailingLLM(), backup])
    assert llm.generate("sys", MSGS)
    assert llm.last_provider == "backup"


def test_fallback_raises_when_all_fail():
    with pytest.raises(LLMUnavailable):
        FallbackLLM([FailingLLM(), FailingLLM()]).generate("sys", MSGS)


def _fake_sdk(response):
    """Stand-in for openai.OpenAI(): records the kwargs passed to chat.completions.create."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def _completion(content, finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def test_openai_client_sends_system_prompt_and_returns_text():
    client, calls = _fake_sdk(_completion("Namaste!"))
    llm = OpenAILLM(model="gpt-5.4-mini", client=client)

    assert llm.generate("be kind", MSGS) == "Namaste!"
    sent = calls[0]
    assert sent["model"] == "gpt-5.4-mini"
    assert sent["messages"] == [{"role": "system", "content": "be kind"}, {"role": "user", "content": "hello"}]
    assert "reasoning_effort" not in sent  # only sent when configured


def test_openai_client_passes_reasoning_effort_when_set():
    client, calls = _fake_sdk(_completion("ok"))
    OpenAILLM(client=client, reasoning_effort="low").generate("sys", MSGS)
    assert calls[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    "response",
    [
        _completion(None, refusal="I can't help with that."),
        _completion("", finish_reason="content_filter"),
        _completion("", finish_reason="length"),
        SimpleNamespace(choices=[]),
    ],
)
def test_openai_client_raises_on_unusable_responses(response):
    client, _ = _fake_sdk(response)
    with pytest.raises(LLMError):
        OpenAILLM(client=client).generate("sys", MSGS)


def test_openai_sdk_errors_become_llm_errors():
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def boom(**_):
        raise openai.APIConnectionError(request=request)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))
    with pytest.raises(LLMError) as exc:
        OpenAILLM(client=client).generate("sys", MSGS)
    assert exc.value.retryable


def test_messages_start_with_user_and_alternate():
    history = [ChatTurn("assistant", "orphan"), ChatTurn("user", "a"), ChatTurn("user", "b")]
    turns = build_messages(history, "c")
    assert [t.role for t in turns] == ["user"]
    assert turns[0].content == "a\n\nb\n\nc"


def test_factory_builds_openai_with_fallback_model(monkeypatch):
    from app.config import Settings
    from app.llm.factory import build_llm

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # client construction only; no request is sent
    llm = build_llm(Settings(llm_provider="openai", llm_model="gpt-5.4-mini", llm_fallback_model="gpt-4o-mini"))
    assert isinstance(llm, FallbackLLM)
    assert llm.name == "openai+openai"
    with pytest.raises(ValueError):
        build_llm(Settings(llm_provider="nope"))
