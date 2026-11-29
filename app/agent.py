"""Tool-calling support agent: loops model -> tools -> model until it answers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.llm_client import LLMClient, Usage
from app.prompts import AGENT_SYSTEM_PROMPT
from app.tools import TOOL_SCHEMAS, run_tool

MAX_STEPS = 6
STEP_LIMIT_REPLY = "Sorry, I couldn't finish that request. Let me connect you to a human agent."


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    output: dict[str, Any]


@dataclass
class AgentResult:
    task: str
    final_answer: str
    tools_called: list[ToolCallRecord] = field(default_factory=list)
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0


class SupportAgent:
    def __init__(self, llm: LLMClient, max_steps: int = MAX_STEPS) -> None:
        self.llm = llm
        self.max_steps = max_steps

    def run(self, task: str) -> AgentResult:
        result = AgentResult(task=task, final_answer="")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        for _ in range(self.max_steps):
            response = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            result.steps += 1
            result.usage.add(response.usage)
            result.latency_ms += response.latency_ms

            if not response.tool_calls:
                result.final_answer = response.text.strip()
                return result

            messages.append(response.as_assistant_message())
            for call in response.tool_calls:
                output = run_tool(call.name, call.arguments)
                result.tools_called.append(ToolCallRecord(call.name, call.arguments, output))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})

        result.final_answer = STEP_LIMIT_REPLY
        return result
