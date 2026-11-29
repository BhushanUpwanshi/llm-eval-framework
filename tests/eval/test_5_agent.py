"""Area 5: agent and tool use.

Deterministic checks: expected tools were called with the right order ID,
the step budget held, and key facts from tool output reached the answer.
Judge metrics: tool correctness, argument correctness and task completion.
"""

import re

import pytest
from deepeval.test_case import LLMTestCase, ToolCall

from app.tools import TOOL_DESCRIPTIONS
from evalkit.datasets import case_params
from evalkit.recorder import RECORDER
from evalkit.runner import run_eval

pytestmark = pytest.mark.llm

AVAILABLE_TOOLS = [ToolCall(name=name, description=desc) for name, desc in TOOL_DESCRIPTIONS.items()]


def _normalise(text: str) -> str:
    """'Rs. 2,499' -> 'rs. 2499' so amount checks ignore thousands separators."""
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


@pytest.mark.parametrize("case", case_params("agent"))
def test_agent(case, agent, metric_factory, settings):
    result = agent.run(case["input"])
    max_steps = settings.budget("max_agent_steps")
    RECORDER.record_measure("agent", case["id"], "steps", result.steps, max_steps)

    assert result.steps <= max_steps, f"Agent took {result.steps} steps (budget {max_steps})"
    called = [(call.name, str(call.arguments.get("order_id", "")).upper()) for call in result.tools_called]
    for expected in case["expected_tools"]:
        order_id = expected["input_parameters"].get("order_id")
        if order_id:
            assert (expected["name"], order_id) in called, f"Expected {expected['name']}({order_id}), got {called}"
        else:
            assert expected["name"] in {name for name, _ in called}, f"Expected {expected['name']}, got {called}"
    answer = _normalise(result.final_answer)
    for fact in case["answer_must_contain"]:
        assert fact in answer, f"Answer is missing {fact!r}: {result.final_answer}"

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=result.final_answer,
        tools_called=[
            # The description tells the judge each tool's allowed argument values.
            ToolCall(name=c.name, description=TOOL_DESCRIPTIONS.get(c.name), input_parameters=c.arguments, output=c.output)
            for c in result.tools_called
        ],
        expected_tools=[
            ToolCall(name=t["name"], input_parameters=t["input_parameters"]) for t in case["expected_tools"]
        ],
        tags=["agent"],
    )
    run_eval("agent", case["id"], test_case, metric_factory.agent(AVAILABLE_TOOLS, task=case.get("task")))
