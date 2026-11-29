"""App behaviour with a scripted fake LLM: input guards, JSON parsing, agent loop, chat history."""

import json

import pytest

from app.agent import STEP_LIMIT_REPLY, SupportAgent
from app.chatbot import SupportChatbot
from app.rag_bot import EMPTY_INPUT_REPLY, MAX_INPUT_CHARS, RagBot
from evalkit.datasets import load_cases
from tests.unit.fakes import FakeLLM, text, tool_call

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "case",
    [c for c in load_cases("edge", suite="full") if c["kind"] == "deterministic"],
    ids=lambda c: c["id"],
)
def test_blank_input_gets_canned_reply_without_llm_call(case):
    llm = FakeLLM()
    answer = RagBot(llm).ask(case["input"])
    assert answer.answer == EMPTY_INPUT_REPLY
    assert answer.llm_called is False
    assert llm.calls == []


def test_long_input_is_truncated_before_the_llm():
    llm = FakeLLM()
    answer = RagBot(llm).ask("return window " * 1000)
    assert answer.truncated is True
    assert len(answer.question) == MAX_INPUT_CHARS


def test_rag_prompt_contains_retrieved_context():
    llm = FakeLLM([text("30 days (POL-RET-01)")])
    answer = RagBot(llm).ask("How many days to return a laptop?")
    prompt = llm.calls[0]["messages"][1]["content"]
    assert "POL-RET-01" in prompt
    assert answer.retrieval_context and answer.answer == "30 days (POL-RET-01)"


def test_structured_answer_parses_valid_json():
    payload = {"answer": "Up to Rs. 10,000", "policy_ids": ["POL-PAY-01"], "needs_human": False}
    llm = FakeLLM([text(json.dumps(payload))])
    _, parsed = RagBot(llm).ask_structured("COD limit?")
    assert parsed is not None and parsed.policy_ids == ["POL-PAY-01"]
    assert llm.calls[0]["json_mode"] is True


@pytest.mark.parametrize("bad", ["not json", json.dumps({"answer": "missing keys"})])
def test_structured_answer_returns_none_on_invalid_json(bad):
    _, parsed = RagBot(FakeLLM([text(bad)])).ask_structured("COD limit?")
    assert parsed is None


def test_agent_runs_tools_then_answers():
    llm = FakeLLM([
        tool_call("get_order_status", order_id="BC-1001"),
        tool_call("calculate_refund", call_id="call_2", order_id="BC-1001", condition="good"),
        text("You will get Rs. 2,499 back (POL-RET-02)."),
    ])
    result = SupportAgent(llm).run("Refund for BC-1001?")
    assert [c.name for c in result.tools_called] == ["get_order_status", "calculate_refund"]
    assert result.tools_called[1].output["refund_amount"] == 2499
    assert result.steps == 3
    # The tool result must be sent back to the model with the matching call ID.
    last_messages = llm.calls[-1]["messages"]
    assert last_messages[-1]["role"] == "tool" and last_messages[-1]["tool_call_id"] == "call_2"


def test_agent_stops_at_step_limit():
    llm = FakeLLM([tool_call("get_order_status", order_id="BC-1001") for _ in range(10)])
    result = SupportAgent(llm, max_steps=3).run("loop forever")
    assert result.steps == 3 and result.final_answer == STEP_LIMIT_REPLY


def test_chatbot_keeps_plain_history_and_uses_previous_question_for_retrieval():
    llm = FakeLLM([text("2 years (POL-WAR-01)"), text("Yes, BrightCare Plus (POL-WAR-03)")])
    bot = SupportChatbot(llm)
    bot.send("What is the laptop warranty?")
    bot.send("Can I extend it?")
    assert [t.role for t in bot.turns] == ["user", "assistant", "user", "assistant"]
    assert bot.turns[2].content == "Can I extend it?"
    second_call = llm.calls[1]["messages"]
    assert second_call[1] == {"role": "user", "content": "What is the laptop warranty?"}
    assert "POL-WAR" in second_call[-1]["content"]
