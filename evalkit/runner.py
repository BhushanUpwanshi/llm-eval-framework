"""One entry point for every LLM-judged assertion in the suite."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deepeval import assert_test

from evalkit.config import get_settings
from evalkit.recorder import RECORDER


def run_eval(area: str, case_id: str, test_case: Any, metrics: Sequence[Any]) -> None:
    """Run DeepEval's assert_test and record every score, pass or fail.

    Scores are recorded in `finally` so failing cases still reach the report
    and the regression baseline.
    """
    try:
        assert_test(test_case=test_case, metrics=list(metrics), run_async=get_settings().async_mode)
    finally:
        RECORDER.record_metrics(area, case_id, metrics)
