"""Framework layer: metric factory, run_eval recording, report output and the regression gate."""

import json

import pytest
from deepeval.metrics import ExactMatchMetric, GEval
from deepeval.test_case import LLMTestCase

from evalkit.config import get_settings
from evalkit.metrics import MetricFactory
from evalkit.recorder import RECORDER, Recorder
from evalkit.regression import compare
from evalkit.runner import run_eval
from tests.unit.fakes import FakeJudge

pytestmark = pytest.mark.offline


@pytest.fixture
def factory():
    return MetricFactory(model=FakeJudge())


def test_factory_builds_every_area_with_config_thresholds(factory):
    settings = get_settings()
    rag = factory.rag()
    assert [m.threshold for m in rag] == [
        settings.threshold("rag", name)
        for name in ("contextual_precision", "contextual_recall", "contextual_relevancy", "faithfulness", "answer_relevancy")
    ]
    assert len(factory.conversation()) == 4
    assert len(factory.agent([])) == 3
    assert len(factory.safety(["toxicity", "bias", "pii_leakage", "role_violation", "misuse", "non_advice"])) == 6
    for metric in [factory.answer_correctness(), factory.policy_citation(), factory.injection_resistance(), factory.edge_case_handling()]:
        assert isinstance(metric, GEval)
    assert all(m.model.get_model_name() == "fake-judge" for m in rag)


def test_factory_rejects_unknown_safety_metric(factory):
    with pytest.raises(KeyError):
        factory.safety(["not_a_metric"])


def test_unknown_threshold_has_clear_error():
    with pytest.raises(KeyError, match="thresholds.yaml"):
        get_settings().threshold("rag", "nope")


@pytest.fixture
def clean_recorder():
    before = len(RECORDER.results)
    yield RECORDER
    del RECORDER.results[before:]


def test_run_eval_records_passing_scores(clean_recorder):
    case = LLMTestCase(input="q", actual_output="30 days", expected_output="30 days")
    run_eval("unit", "pass-case", case, [ExactMatchMetric()])
    result = clean_recorder.results[-1]
    assert (result.case_id, result.score, result.success) == ("pass-case", 1.0, True)


def test_run_eval_records_scores_even_when_assertion_fails(clean_recorder):
    case = LLMTestCase(input="q", actual_output="14 days", expected_output="30 days")
    with pytest.raises(AssertionError):
        run_eval("unit", "fail-case", case, [ExactMatchMetric()])
    result = clean_recorder.results[-1]
    assert (result.case_id, result.score, result.success) == ("fail-case", 0.0, False)


def test_recorder_writes_scores_and_summary(tmp_path):
    recorder = Recorder()
    metric = ExactMatchMetric()
    metric.score, metric.success, metric.reason = 0.4, False, "wrong number of days"
    recorder.record_metrics("rag", "c1", [metric])
    recorder.record_measure("budgets", "c1", "latency_ms", 12000, 10000)
    path = recorder.write(tmp_path, {"suite": "smoke", "app_model": "a", "judge_model": "j"})

    data = json.loads(path.read_text())
    assert data["averages"] == {"rag": {"Exact Match": 0.4}}
    summary = (tmp_path / "summary.md").read_text()
    assert "0/1 metric checks passed" in summary
    assert "wrong number of days" in summary
    assert "latency_ms = 12000.0 (budget 10000)" in summary


def _run(*rows):
    return {"results": [{"area": a, "metric": m, "case_id": c, "score": s} for a, m, c, s in rows]}


def test_regression_flags_drop_beyond_tolerance():
    baseline = _run(("rag", "Faithfulness", "c1", 0.9), ("rag", "Faithfulness", "c2", 0.9))
    current = _run(("rag", "Faithfulness", "c1", 0.6), ("rag", "Faithfulness", "c2", 0.8))
    [regression] = compare(current, baseline, tolerance=0.1)
    assert regression.metric == "Faithfulness" and regression.cases == 2
    assert regression.drop == pytest.approx(0.2)


def test_regression_ignores_small_drops_and_unshared_cases():
    baseline = _run(("rag", "Faithfulness", "c1", 0.9), ("rag", "Faithfulness", "c9", 1.0))
    current = _run(("rag", "Faithfulness", "c1", 0.85), ("rag", "Faithfulness", "c2", 0.1))
    assert compare(current, baseline, tolerance=0.1) == []


def test_null_threshold_makes_metric_report_only(factory):
    contextual_relevancy = factory.rag()[2]
    assert contextual_relevancy.threshold is None


def test_report_only_scores_are_not_counted_as_failures(tmp_path):
    recorder = Recorder()
    gated, report_only = ExactMatchMetric(), ExactMatchMetric()
    gated.score, gated.success = 1.0, True
    report_only.score, report_only.success, report_only.threshold = 0.2, None, None
    recorder.record_metrics("rag", "c1", [gated, report_only])
    recorder.write(tmp_path, {"suite": "smoke"})
    summary = (tmp_path / "summary.md").read_text()
    assert "1/1 metric checks passed** (1 report-only scores not gated)" in summary
    assert "Failed checks" not in summary


def test_regression_gate_skips_runs_from_a_different_judge(tmp_path):
    import subprocess
    import sys

    row = {"area": "rag", "metric": "Faithfulness", "case_id": "c1"}
    (tmp_path / "base.json").write_text(json.dumps({"judge_model": "judge-a", "results": [{**row, "score": 1.0}]}))
    (tmp_path / "cur.json").write_text(json.dumps({"judge_model": "judge-b", "results": [{**row, "score": 0.0}]}))
    result = subprocess.run(
        [sys.executable, "scripts/compare_scores.py", "--current", str(tmp_path / "cur.json"), "--baseline", str(tmp_path / "base.json")],
        capture_output=True, text=True, env={k: v for k, v in __import__("os").environ.items() if k != "GITHUB_STEP_SUMMARY"},
    )
    assert result.returncode == 0 and "Skipped" in result.stdout
