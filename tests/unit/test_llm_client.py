"""LLMClient retry and response mapping, using a fake OpenAI-style client."""

from types import SimpleNamespace

import pytest

from app import llm_client
from app.llm_client import LLMClient

pytestmark = pytest.mark.offline


class RateLimited(Exception):
    status_code = 429


class BadRequest(Exception):
    status_code = 400


def _completion(content="hi", tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    usage = SimpleNamespace(prompt_tokens=12, completion_tokens=3)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class ScriptedClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.kwargs = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)


def test_retries_rate_limit_then_succeeds():
    fake = ScriptedClient([RateLimited(), RateLimited(), _completion("done")])
    response = LLMClient(client=fake, model="m").chat([{"role": "user", "content": "x"}])
    assert response.text == "done"
    assert len(fake.kwargs) == 3
    assert response.usage.total_tokens == 15


def test_does_not_retry_client_errors():
    fake = ScriptedClient([BadRequest()])
    with pytest.raises(BadRequest):
        LLMClient(client=fake, model="m").chat([])
    assert len(fake.kwargs) == 1


def test_gives_up_after_max_attempts():
    fake = ScriptedClient([RateLimited()] * 3)
    with pytest.raises(RateLimited):
        LLMClient(client=fake, model="m", max_attempts=3).chat([])


def test_maps_tool_calls_and_json_mode():
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="get_order_status", arguments='{"order_id": "BC-1"}'))
    fake = ScriptedClient([_completion(None, [call])])
    response = LLMClient(client=fake, model="m").chat([], tools=[{"type": "function"}], json_mode=True)
    assert response.tool_calls[0].arguments == {"order_id": "BC-1"}
    assert fake.kwargs[0]["response_format"] == {"type": "json_object"}
    assert response.as_assistant_message()["tool_calls"][0]["function"]["name"] == "get_order_status"


def test_unicode_hyphens_and_spaces_become_ascii():
    fake = ScriptedClient([_completion("Rs. 10,000 (POL‑PAY‑01) isn’t allowed")])
    response = LLMClient(client=fake, model="m").chat([])
    assert response.text == "Rs. 10,000 (POL-PAY-01) isn't allowed"


def test_reasoning_effort_sent_only_to_gpt_oss_models():
    fake = ScriptedClient([_completion(), _completion()])
    LLMClient(client=fake, model="openai/gpt-oss-120b").chat([])
    LLMClient(client=fake, model="qwen/qwen3.8-27b").chat([])
    assert fake.kwargs[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in fake.kwargs[1]


def test_bad_tool_arguments_are_kept_raw():
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="x", arguments="{not json"))
    response = LLMClient(client=ScriptedClient([_completion("", [call])]), model="m").chat([])
    assert response.tool_calls[0].arguments == {"_raw": "{not json"}
