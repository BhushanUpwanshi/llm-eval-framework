"""One entry point for every LLM-judged assertion in the suite."""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from typing import Any

from deepeval import assert_test

from evalkit.config import get_settings
from evalkit.recorder import RECORDER


def _progress(line: str) -> None:
    # sys.__stdout__ bypasses pytest's output capture, so CI logs show progress live.
    stream = sys.__stdout__ or sys.stdout
    stream.write(line + "\n")
    stream.flush()


def run_eval(area: str, case_id: str, test_case: Any, metrics: Sequence[Any]) -> None:
    """Run DeepEval's assert_test and record every score, pass or fail.

    Scores are recorded in `finally` so failing cases still reach the report
    and the regression baseline.
    """
    _progress(f"[eval] {area}/{case_id}: judging {len(metrics)} metric(s)...")
    start = time.monotonic()
    try:
        assert_test(test_case=test_case, metrics=list(metrics), run_async=get_settings().async_mode)
    finally:
        RECORDER.record_metrics(area, case_id, metrics)
        scores = ", ".join(
            f"{getattr(m, '__name__', type(m).__name__)}={'n/a' if m.score is None else f'{m.score:.2f}'}"
            for m in metrics
        )
        _progress(f"[eval] {area}/{case_id}: {scores} ({time.monotonic() - start:.0f}s)")
