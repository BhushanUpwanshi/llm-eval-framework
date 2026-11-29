"""Area 1: RAG quality. Scores the retriever and the generator separately.

Retriever: contextual precision, recall and relevancy.
Generator: faithfulness (grounded in context) and answer relevancy.
"""

import pytest
from deepeval.test_case import LLMTestCase

from evalkit.datasets import case_params
from evalkit.runner import run_eval

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("case", case_params("rag"))
def test_rag_quality(case, rag_answers, metric_factory):
    answer = rag_answers(case["input"])

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=answer.answer,
        expected_output=case["expected_output"],
        retrieval_context=answer.retrieval_context,
        completion_time=answer.latency_ms / 1000,
        input_token_count=answer.usage.prompt_tokens,
        output_token_count=answer.usage.completion_tokens,
        tags=["rag"],
    )
    run_eval("rag", case["id"], test_case, metric_factory.rag())
