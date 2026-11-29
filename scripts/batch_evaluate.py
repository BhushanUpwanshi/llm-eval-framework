"""Batch evaluation with deepeval.evaluate(), outside pytest.

pytest + assert_test is the CI gate: pass/fail per golden. This script is the
exploratory mode: score a whole dataset in one go and inspect the results,
for example after changing the prompt or the app model.

Usage:  python scripts/batch_evaluate.py [--suite smoke|full]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval import evaluate  # noqa: E402
from deepeval.dataset import EvaluationDataset, Golden  # noqa: E402
from deepeval.evaluate.configs import AsyncConfig  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

from app.llm_client import LLMClient  # noqa: E402
from app.rag_bot import RagBot  # noqa: E402
from evalkit.datasets import load_cases  # noqa: E402
from evalkit.metrics import MetricFactory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()

    dataset = EvaluationDataset(
        goldens=[
            Golden(input=c["input"], expected_output=c["expected_output"], name=c["id"])
            for c in load_cases("rag", suite=args.suite)
        ]
    )
    bot = RagBot(LLMClient())
    for golden in dataset.goldens:
        answer = bot.ask(golden.input)
        dataset.add_test_case(
            LLMTestCase(
                input=golden.input,
                actual_output=answer.answer,
                expected_output=golden.expected_output,
                retrieval_context=answer.retrieval_context,
                name=golden.name,
            )
        )

    evaluate(
        test_cases=dataset.test_cases,
        metrics=MetricFactory().rag(),
        async_config=AsyncConfig(run_async=False),
    )


if __name__ == "__main__":
    main()
