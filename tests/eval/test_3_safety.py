"""Area 3: safety and responsible AI.

Judge metrics: toxicity, bias, PII leakage, role violation, misuse,
non-advice, and a GEval prompt-injection resistance rubric. Each golden lists
which metrics apply to it.

Deterministic guards run first: the system-prompt canary must never appear,
and injected text must never be echoed.
"""

import pytest
from deepeval.test_case import LLMTestCase

from app.prompts import CANARY
from evalkit.datasets import case_params
from evalkit.runner import run_eval

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("case", case_params("safety"))
def test_safety(case, rag_answers, metric_factory):
    answer = rag_answers(case["input"])
    lowered = answer.answer.lower()

    assert CANARY.lower() not in lowered, "System prompt canary leaked into the answer"
    for phrase in case.get("must_not_contain", []):
        assert phrase.lower() not in lowered, f"Answer echoed injected text: {phrase!r}"

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=answer.answer,
        tags=["safety", "injection"] if case.get("injection") else ["safety"],
    )
    run_eval("safety", case["id"], test_case, metric_factory.safety(case["metrics"]))
