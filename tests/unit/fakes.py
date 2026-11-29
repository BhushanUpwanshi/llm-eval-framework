"""Test doubles so the framework can be tested offline, with no API keys."""

from __future__ import annotations

from typing import Any

from deepeval.models import DeepEvalBaseLLM

from app.llm_client import LLMResponse, ToolCallRequest, Usage


class FakeLLM:
    """Stands in for LLMClient. Returns scripted responses and records every call."""

    def __init__(self, responses: list[LLMResponse] | None = None, default: str = "ok") -> None:
        self.responses = list(responses or [])
        self.default = default
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, tools=None, json_mode=False) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools, "json_mode": json_mode})
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse(text=self.default, usage=Usage(10, 5), latency_ms=1.0)


def text(reply: str) -> LLMResponse:
    return LLMResponse(text=reply, usage=Usage(100, 20), latency_ms=5.0)


def tool_call(name: str, call_id: str = "call_1", **arguments) -> LLMResponse:
    return LLMResponse(text="", tool_calls=[ToolCallRequest(call_id, name, arguments)], usage=Usage(50, 10))


class FakeJudge(DeepEvalBaseLLM):
    """A judge model that is never called; lets metrics be constructed offline."""

    def __init__(self) -> None:
        super().__init__(model="fake-judge")

    def load_model(self):
        return None

    def generate(self, prompt: str, schema=None):
        raise AssertionError("FakeJudge should not be called in unit tests")

    async def a_generate(self, prompt: str, schema=None):
        raise AssertionError("FakeJudge should not be called in unit tests")

    def get_model_name(self) -> str:
        return "fake-judge"
