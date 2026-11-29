"""Area 4: multi-turn conversation.

Scripted user turns are sent to the live chatbot; its replies build a
ConversationalTestCase scored for knowledge retention, role adherence,
conversation completeness and turn relevancy.
"""

import pytest
from deepeval.test_case import ConversationalTestCase, Turn

from app.chatbot import CHATBOT_ROLE
from evalkit.datasets import case_params
from evalkit.runner import run_eval

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("case", case_params("conversation"))
def test_conversation(case, chatbot, metric_factory):
    for message in case["user_turns"]:
        reply = chatbot.send(message)
        assert reply, f"Empty reply to: {message}"

    turns = [
        Turn(
            role=turn.role,
            content=turn.content,
            retrieval_context=turn.retrieval_context or None,
            latency_ms=turn.latency_ms or None,
        )
        for turn in chatbot.turns
    ]
    test_case = ConversationalTestCase(
        turns=turns,
        scenario=case["scenario"],
        expected_outcome=case["expected_outcome"],
        chatbot_role=CHATBOT_ROLE,
        tags=["conversation"],
    )
    run_eval("conversation", case["id"], test_case, metric_factory.conversation())
