"""Thin wrapper over Groq's OpenAI-compatible chat API.

Every call records latency and token usage, so the eval suite can assert
non-functional budgets next to quality scores.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0

    def as_assistant_message(self) -> dict[str, Any]:
        """The assistant turn in the shape the chat API expects back in history."""
        message: dict[str, Any] = {"role": "assistant", "content": self.text or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in self.tool_calls
            ]
        return message


class LLMClient:
    """Chat client with retry and exponential backoff for free-tier rate limits."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = GROQ_BASE_URL,
        temperature: float = 0.0,
        max_attempts: int = 5,
        client: Any = None,
    ) -> None:
        self.model = model or os.getenv("APP_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.max_attempts = max_attempts
        if client is not None:
            self._client = client
        else:
            from openai import OpenAI

            key = api_key or os.getenv("GROQ_API_KEY")
            if not key:
                raise RuntimeError("GROQ_API_KEY is not set")
            # Retries are handled below so backoff stays visible and testable.
            self._client = OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=60)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.model.startswith("openai/gpt-oss"):
            # Reasoning model: low effort keeps latency and token use inside the budgets.
            kwargs["reasoning_effort"] = os.getenv("APP_REASONING_EFFORT", "low")

        start = time.perf_counter()
        completion = self._with_retry(lambda: self._client.chat.completions.create(**kwargs))
        latency_ms = (time.perf_counter() - start) * 1000

        message = completion.choices[0].message
        usage = Usage()
        if getattr(completion, "usage", None) is not None:
            usage = Usage(
                prompt_tokens=completion.usage.prompt_tokens or 0,
                completion_tokens=completion.usage.completion_tokens or 0,
            )
        tool_calls = [
            ToolCallRequest(
                id=call.id,
                name=call.function.name,
                arguments=_parse_arguments(call.function.arguments),
            )
            for call in (message.tool_calls or [])
        ]
        return LLMResponse(
            text=normalise_text(message.content or ""),
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=latency_ms,
        )

    def _with_retry(self, call):
        for attempt in range(1, self.max_attempts + 1):
            try:
                return call()
            except Exception as error:  # noqa: BLE001 - classified below
                if attempt == self.max_attempts or not _is_retryable(error):
                    raise
                delay = min(2**attempt, 30) + random.uniform(0, 1)
                time.sleep(delay)
        raise AssertionError("unreachable")


# Some models write "POL‑RET‑01" with non-breaking hyphens and "Rs. 10,000" with
# narrow no-break spaces. Plain ASCII keeps policy IDs and amounts matchable.
_UNICODE_TO_ASCII = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", " ": " ",
    "‘": "'", "’": "'", "“": '"', "”": '"',
})


def normalise_text(text: str) -> str:
    return text.translate(_UNICODE_TO_ASCII)


def _is_retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status in (408, 409, 429) or (status is not None and status >= 500):
        return True
    return type(error).__name__ in {"APIConnectionError", "APITimeoutError", "RateLimitError"}


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_raw": parsed}
