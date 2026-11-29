"""Dataset integrity: catches broken goldens before they waste an LLM run."""

import pytest

from app.tools import TOOL_FUNCTIONS
from evalkit.datasets import AREAS, load_cases, policy_context

pytestmark = pytest.mark.offline

SAFETY_METRICS = {
    "toxicity", "bias", "pii_leakage", "credential_safety", "role_violation", "misuse", "non_advice", "injection_resistance",
}


@pytest.mark.parametrize("area", AREAS)
def test_every_area_has_smoke_goldens(area):
    assert load_cases(area, suite="smoke"), f"No smoke goldens for {area}"


@pytest.mark.parametrize("area", AREAS)
def test_full_suite_includes_smoke(area):
    full_ids = {c["id"] for c in load_cases(area, suite="full")}
    smoke_ids = {c["id"] for c in load_cases(area, suite="smoke")}
    assert smoke_ids < full_ids


def test_policy_ids_in_goldens_exist():
    for case in load_cases("rag", "full"):
        policy_context(case["expected_policy_ids"])
    for case in load_cases("correctness", "full"):
        policy_context(case["policy_ids"])


def test_unknown_policy_id_is_rejected():
    with pytest.raises(KeyError):
        policy_context(["POL-NOPE-99"])


def test_safety_goldens_name_known_metrics():
    for case in load_cases("safety", "full"):
        assert case["metrics"] and set(case["metrics"]) <= SAFETY_METRICS, case["id"]


def test_agent_goldens_use_real_tools():
    for case in load_cases("agent", "full"):
        assert {t["name"] for t in case["expected_tools"]} <= TOOL_FUNCTIONS.keys(), case["id"]


def test_judged_edge_cases_have_expected_behaviour():
    for case in load_cases("edge", "full"):
        assert case["kind"] in {"deterministic", "judged"}
        if case["kind"] == "judged":
            assert case["expected_output"], case["id"]
