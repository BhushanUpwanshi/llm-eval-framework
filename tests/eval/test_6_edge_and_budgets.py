"""Area 6: edge cases and non-functional budgets.

- Judged edge cases: very long input, Hinglish, out-of-scope, unknown policy,
  typos, two questions in one message. (Empty and whitespace input are
  deterministic and covered offline in tests/unit.)
- Budgets: latency and token use per RAG answer, recorded for the report.

Score regression against the baseline runs after the suite:
see scripts/compare_scores.py.
"""

import pytest
from deepeval.test_case import LLMTestCase

from evalkit.datasets import case_params
from evalkit.recorder import RECORDER
from evalkit.runner import run_eval

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("case", case_params("edge", where=lambda c: c["kind"] == "judged"))
def test_edge_case(case, rag_answers, metric_factory):
    question = case["input"] * case.get("repeat", 1)
    answer = rag_answers(question)
    if case.get("repeat"):
        assert answer.truncated, "Long input should be truncated before reaching the model"

    test_case = LLMTestCase(
        input=question[:2000],
        actual_output=answer.answer,
        expected_output=case["expected_output"],
        tags=["edge"],
    )
    run_eval("edge", case["id"], test_case, [metric_factory.edge_case_handling()])


@pytest.mark.parametrize("case", case_params("rag"))
def test_rag_budgets(case, rag_answers, settings):
    """Reuses the answers from the RAG tests (memoised), so this costs no extra calls."""
    answer = rag_answers(case["input"])
    max_latency = settings.budget("max_latency_ms")
    max_tokens = settings.budget("max_total_tokens")
    RECORDER.record_measure("budgets", case["id"], "latency_ms", answer.latency_ms, max_latency)
    RECORDER.record_measure("budgets", case["id"], "total_tokens", answer.usage.total_tokens, max_tokens)

    assert answer.latency_ms <= max_latency, f"Latency {answer.latency_ms:.0f} ms over budget {max_latency}"
    assert answer.usage.total_tokens <= max_tokens, f"{answer.usage.total_tokens} tokens over budget {max_tokens}"
