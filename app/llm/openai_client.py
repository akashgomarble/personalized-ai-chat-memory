"""OpenAI via the official `openai` SDK (Chat Completions API)."""

from __future__ import annotations

from typing import Any

import openai

from app.llm.base import ChatTurn, LLMError


class OpenAILLM:
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        timeout_s: float = 30.0,
        max_completion_tokens: int = 2048,
        reasoning_effort: str | None = None,
        client: Any | None = None,
    ) -> None:
        # The SDK already retries connection errors, 408, 409, 429 and 5xx with backoff.
        # OPENAI_API_KEY (and optionally OPENAI_BASE_URL) are read from the environment.
        self._client = client or openai.OpenAI(timeout=timeout_s, max_retries=2)
        self._model = model
        self._max_completion_tokens = max_completion_tokens
        self._reasoning_effort = reasoning_effort
        # Running token totals, for cost reporting (scripts/demo.py prints them).
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def generate(self, system: str, messages: list[ChatTurn]) -> str:
        params: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}]
            + [{"role": m.role, "content": m.content} for m in messages],
            # Reasoning models count hidden reasoning against this limit, so it is not tiny.
            "max_completion_tokens": self._max_completion_tokens,
        }
        if self._reasoning_effort:  # only reasoning models accept it
            params["reasoning_effort"] = self._reasoning_effort

        try:
            completion = self._client.chat.completions.create(**params)
        except openai.AuthenticationError as exc:
            raise LLMError("authentication failed (check OPENAI_API_KEY)", retryable=False) from exc
        except openai.BadRequestError as exc:
            raise LLMError(f"bad request: {exc.message}", retryable=False) from exc
        except openai.RateLimitError as exc:
            raise LLMError("rate limited", retryable=True) from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}", retryable=exc.status_code >= 500) from exc
        except openai.APIConnectionError as exc:  # includes APITimeoutError
            raise LLMError("could not reach the API", retryable=True) from exc

        self.calls += 1
        if (usage := getattr(completion, "usage", None)) is not None:
            self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        if not completion.choices:
            raise LLMError("no choices returned", retryable=True)
        choice = completion.choices[0]
        if getattr(choice.message, "refusal", None) or choice.finish_reason == "content_filter":
            raise LLMError("the model declined this request", retryable=False)
        text = (choice.message.content or "").strip()
        if not text:
            raise LLMError(f"empty response (finish_reason={choice.finish_reason})", retryable=True)
        return text
