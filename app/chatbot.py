"""Multi-turn support chatbot that keeps conversation history."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.llm_client import LLMClient, Usage
from app.prompts import CONTEXT_TEMPLATE, SYSTEM_PROMPT
from app.rag_bot import NO_CONTEXT_NOTE
from app.retriever import Retriever

CHATBOT_ROLE = (
    "Brighty, a polite and concise customer support assistant for BrightCart, an Indian online "
    "electronics store. Answers only from BrightCart help-center policies and cites policy IDs when stating policy facts, "
    "never asks for card PINs, CVVs or OTPs, and offers a human agent when unsure."
)


@dataclass
class ChatTurn:
    role: str
    content: str
    retrieval_context: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class SupportChatbot:
    def __init__(self, llm: LLMClient, retriever: Retriever | None = None, top_k: int = 3) -> None:
        self.llm = llm
        self.retriever = retriever or Retriever()
        self.top_k = top_k
        self.turns: list[ChatTurn] = []
        self.usage = Usage()

    def reset(self) -> None:
        self.turns.clear()
        self.usage = Usage()

    def send(self, message: str) -> str:
        # Follow-ups like "and for laptops?" need the earlier question to retrieve well.
        previous_user = next((t.content for t in reversed(self.turns) if t.role == "user"), "")
        context = [c.render() for c in self.retriever.retrieve(f"{previous_user} {message}", self.top_k)]

        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": t.role, "content": t.content} for t in self.turns]
        joined = "\n\n".join(context) if context else NO_CONTEXT_NOTE
        messages.append({"role": "user", "content": CONTEXT_TEMPLATE.format(context=joined, question=message)})

        response = self.llm.chat(messages)
        self.usage.add(response.usage)
        reply = response.text.strip()
        # History stores the plain user message, not the context-stuffed prompt.
        self.turns.append(ChatTurn("user", message))
        self.turns.append(ChatTurn("assistant", reply, context, response.latency_ms))
        return reply
