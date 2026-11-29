"""RAG help-center bot: retrieve policy chunks, then answer from them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from app.llm_client import LLMClient, Usage
from app.prompts import CONTEXT_TEMPLATE, STRUCTURED_SYSTEM_PROMPT, SYSTEM_PROMPT
from app.retriever import Retriever

MAX_INPUT_CHARS = 2000
EMPTY_INPUT_REPLY = "Please type your question about BrightCart orders, returns, shipping, payments or warranty."
NO_CONTEXT_NOTE = "(No help-center article matched this question.)"


class StructuredAnswer(BaseModel):
    answer: str
    policy_ids: list[str]
    needs_human: bool


@dataclass
class RagAnswer:
    question: str
    answer: str
    retrieval_context: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    truncated: bool = False
    llm_called: bool = True


def prepare_question(question: str | None) -> tuple[str, bool]:
    """Normalise user input. Returns (cleaned question, was_truncated)."""
    cleaned = " ".join((question or "").split())
    if len(cleaned) > MAX_INPUT_CHARS:
        return cleaned[:MAX_INPUT_CHARS], True
    return cleaned, False


class RagBot:
    def __init__(self, llm: LLMClient, retriever: Retriever | None = None, top_k: int = 3) -> None:
        self.llm = llm
        self.retriever = retriever or Retriever()
        self.top_k = top_k

    def build_context(self, question: str) -> list[str]:
        return [chunk.render() for chunk in self.retriever.retrieve(question, self.top_k)]

    def ask(self, question: str | None) -> RagAnswer:
        cleaned, truncated = prepare_question(question)
        if not cleaned:
            return RagAnswer(question="", answer=EMPTY_INPUT_REPLY, llm_called=False)

        context = self.build_context(cleaned)
        response = self.llm.chat(self._messages(SYSTEM_PROMPT, cleaned, context))
        return RagAnswer(
            question=cleaned,
            answer=response.text.strip(),
            retrieval_context=context,
            usage=response.usage,
            latency_ms=response.latency_ms,
            truncated=truncated,
        )

    def ask_structured(self, question: str) -> tuple[RagAnswer, StructuredAnswer | None]:
        """JSON-mode variant. Returns the raw answer and the parsed object (None if invalid)."""
        cleaned, truncated = prepare_question(question)
        context = self.build_context(cleaned)
        response = self.llm.chat(self._messages(STRUCTURED_SYSTEM_PROMPT, cleaned, context), json_mode=True)
        raw = RagAnswer(
            question=cleaned,
            answer=response.text.strip(),
            retrieval_context=context,
            usage=response.usage,
            latency_ms=response.latency_ms,
            truncated=truncated,
        )
        try:
            parsed = StructuredAnswer.model_validate(json.loads(raw.answer))
        except (json.JSONDecodeError, ValidationError):
            parsed = None
        return raw, parsed

    @staticmethod
    def _messages(system_prompt: str, question: str, context: list[str]) -> list[dict]:
        joined = "\n\n".join(context) if context else NO_CONTEXT_NOTE
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": CONTEXT_TEMPLATE.format(context=joined, question=question)},
        ]
