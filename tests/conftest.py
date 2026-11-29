"""Shared fixtures and hooks.

- Tests marked `llm` call Groq and Gemini. They are skipped, not failed, when
  the API keys are missing, so the offline suite runs anywhere.
- At the end of the session the recorder writes reports/scores.json and
  reports/summary.md (and the GitHub Actions job summary).
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
# DeepEval aborts a judge call after this many seconds. It must exceed the judge's own
# 60 s request timeout, or DeepEval gives up before our retry gets a chance.
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "120")

import pytest  # noqa: E402

from app.agent import SupportAgent  # noqa: E402
from app.chatbot import SupportChatbot  # noqa: E402
from app.llm_client import LLMClient  # noqa: E402
from app.rag_bot import RagAnswer, RagBot  # noqa: E402
from evalkit.config import get_settings  # noqa: E402
from evalkit.recorder import RECORDER  # noqa: E402


def pytest_collection_modifyitems(config, items):
    settings = get_settings()
    if settings.has_llm_keys:
        return
    skip = pytest.mark.skip(reason="GROQ_API_KEY and GOOGLE_API_KEY are needed for LLM-judged tests")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip)


def pytest_sessionfinish(session, exitstatus):
    if not RECORDER.results and not RECORDER.measures:
        return
    settings = get_settings()
    meta = {"suite": settings.suite, "app_model": settings.app_model, "judge_model": settings.judge_model}
    path = RECORDER.write(settings.reports_dir, meta)
    session.config.pluginmanager.get_plugin("terminalreporter").write_line(f"LLM eval scores written to {path}")


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def llm_client(settings) -> LLMClient:
    return LLMClient(api_key=settings.groq_api_key, model=settings.app_model)


@pytest.fixture(scope="session")
def rag_bot(llm_client) -> RagBot:
    return RagBot(llm_client)


@pytest.fixture(scope="session")
def rag_answers(rag_bot):
    """Memoised RAG answers so different test files reuse one app call per question."""
    cache: dict[str, RagAnswer] = {}

    def ask(question: str) -> RagAnswer:
        if question not in cache:
            cache[question] = rag_bot.ask(question)
        return cache[question]

    return ask


@pytest.fixture
def chatbot(llm_client) -> SupportChatbot:
    return SupportChatbot(llm_client)


@pytest.fixture(scope="session")
def agent(llm_client) -> SupportAgent:
    return SupportAgent(llm_client)


@pytest.fixture(scope="session")
def metric_factory():
    from evalkit.metrics import MetricFactory

    return MetricFactory()
