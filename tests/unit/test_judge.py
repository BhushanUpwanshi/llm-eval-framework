"""Judge hardening: 429 retry, schema-rejection fallback and JSON extraction (no network)."""

import pytest
from google.genai.errors import ClientError
from pydantic import BaseModel

from evalkit import judge as judge_module
from evalkit.judge import ThrottledGeminiJudge, extract_json, is_schema_rejection, retry_delay_seconds

pytestmark = pytest.mark.offline


class Verdicts(BaseModel):
    verdicts: dict[str, str]


def _client_error(code: int, message: str) -> ClientError:
    return ClientError(code, {"error": {"code": code, "message": message}})


def test_retry_delay_read_from_error_body():
    error = _client_error(429, "quota exceeded, 'retryDelay': '23s'")
    assert retry_delay_seconds(error) == 24
    assert retry_delay_seconds(_client_error(429, "quota exceeded")) == judge_module.DEFAULT_RETRY_S


def test_schema_rejection_detection():
    rejected = _client_error(400, 'Unknown name "additional_properties" at generation_config.response_schema')
    assert is_schema_rejection(rejected, Verdicts)
    assert not is_schema_rejection(rejected, None)
    assert not is_schema_rejection(_client_error(400, "bad prompt"), Verdicts)


@pytest.mark.parametrize(
    "reply",
    ['{"verdicts": {"a": "yes"}}', '```json\n{"verdicts": {"a": "yes"}}\n```', 'Here you go: {"verdicts": {"a": "yes"}} done'],
)
def test_extract_json(reply):
    assert Verdicts.model_validate_json(extract_json(reply)).verdicts == {"a": "yes"}


def test_extract_json_without_object_raises():
    with pytest.raises(ValueError):
        extract_json("no json here")


@pytest.fixture
def judge(monkeypatch):
    monkeypatch.setattr(judge_module.time, "sleep", lambda _: None)
    return ThrottledGeminiJudge(model="gemini-test", api_key="fake", min_interval_s=0)


def _script(monkeypatch, outcomes, seen):
    def fake_generate(self, prompt, schema=None, *args, **kwargs):
        seen.append((prompt, schema))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(judge_module.GeminiModel, "generate", fake_generate)


def test_generate_retries_429_then_succeeds(judge, monkeypatch):
    seen = []
    _script(monkeypatch, [_client_error(429, "'retryDelay': '1s'"), ("ok", 0.0)], seen)
    assert judge.generate("prompt") == ("ok", 0.0)
    assert len(seen) == 2


def test_generate_falls_back_to_plain_json_when_schema_rejected(judge, monkeypatch):
    seen = []
    rejected = _client_error(400, 'Unknown name "additional_properties" at response_schema')
    _script(monkeypatch, [rejected, ('{"verdicts": {"q1": "yes"}}', 0.0)], seen)
    parsed, cost = judge.generate("judge this", Verdicts)
    assert parsed == Verdicts(verdicts={"q1": "yes"})
    assert seen[1][1] is None and "JSON schema" in seen[1][0]


def test_other_client_errors_are_raised(judge, monkeypatch):
    _script(monkeypatch, [_client_error(403, "permission denied")], [])
    with pytest.raises(ClientError):
        judge.generate("prompt", Verdicts)
