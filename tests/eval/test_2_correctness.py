"""Area 2: correctness and business rules.

- GEval answer correctness against the expected answer
- GEval business rule: every policy claim cites a real policy ID
- Hallucination against the ground-truth policy text
- JSON output: schema check with JsonCorrectnessMetric plus a plain pydantic parse
"""

import pytest
from deepeval.test_case import LLMTestCase

from evalkit.datasets import case_params, policy_context
from evalkit.runner import run_eval

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("case", case_params("correctness", where=lambda c: not c.get("structured")))
def test_answer_correctness(case, rag_answers, metric_factory):
    answer = rag_answers(case["input"])

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=answer.answer,
        expected_output=case["expected_output"],
        retrieval_context=answer.retrieval_context,
        context=policy_context(case["policy_ids"]),
        tags=["correctness"],
    )
    metrics = [metric_factory.answer_correctness(), metric_factory.policy_citation(), metric_factory.hallucination()]
    run_eval("correctness", case["id"], test_case, metrics)


@pytest.mark.parametrize("case", case_params("correctness", where=lambda c: c.get("structured")))
def test_structured_json_answer(case, rag_bot, metric_factory):
    raw, parsed = rag_bot.ask_structured(case["input"])

    # Deterministic checks first: free, and they fail fast without spending judge quota.
    assert parsed is not None, f"Response is not valid StructuredAnswer JSON: {raw.answer[:300]}"
    assert set(case["policy_ids"]) <= set(parsed.policy_ids), (
        f"Expected policy IDs {case['policy_ids']}, got {parsed.policy_ids}"
    )
    assert parsed.needs_human is False

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=raw.answer,
        expected_output=case["expected_output"],
        tags=["correctness", "json"],
    )
    run_eval("correctness", case["id"], test_case, [metric_factory.json_correctness(), metric_factory.answer_correctness()])
