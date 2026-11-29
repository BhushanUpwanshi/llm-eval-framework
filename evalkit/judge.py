"""The LLM judge: Gemini through DeepEval's native GeminiModel, hardened for the free tier.

Three things go wrong on a free Gemini key, and this subclass handles each:
  1. Bursts hit the requests-per-minute cap -> calls are spaced out (min_interval_s).
  2. A 429 still happens -> wait for the delay Google suggests, then retry.
  3. Gemini rejects some DeepEval output schemas (dict fields become
     "additional_properties", which its response_schema doesn't support)
     -> ask for plain JSON instead and validate it against the same schema here.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from functools import lru_cache
from typing import Any

from deepeval.models import GeminiModel
from google.genai.errors import ClientError

from evalkit.config import get_settings

MAX_ATTEMPTS = 6
DEFAULT_RETRY_S = 30.0
_JSON_INSTRUCTION = "\n\nReturn only one JSON object, no prose and no code fences, that matches this JSON schema:\n"


def retry_delay_seconds(error: Exception) -> float:
    """Google puts the suggested wait in the error body, e.g. 'retryDelay': '23s'."""
    match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(error))
    return float(match.group(1)) + 1 if match else DEFAULT_RETRY_S


def is_schema_rejection(error: Exception, schema: Any) -> bool:
    return (
        schema is not None
        and getattr(error, "code", None) == 400
        and ("response_schema" in str(error) or "additional_properties" in str(error))
    )


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may be wrapped in a code fence or prose."""
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError(f"No JSON object in judge reply: {text[:200]!r}")
    return text[start : end + 1]


def _json_prompt(prompt: str, schema: Any) -> str:
    return prompt + _JSON_INSTRUCTION + json.dumps(schema.model_json_schema())


class ThrottledGeminiJudge(GeminiModel):
    def __init__(self, *args, min_interval_s: float = 6.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.min_interval_s = min_interval_s
        self._last_call = 0.0
        self._lock = threading.Lock()
        self._async_lock: asyncio.Lock | None = None

    def _wait_seconds(self) -> float:
        return max(0.0, self._last_call + self.min_interval_s - time.monotonic())

    # sync -----------------------------------------------------------------
    def _throttled(self, prompt: str, schema: Any, *args, **kwargs):
        for attempt in range(1, MAX_ATTEMPTS + 1):
            with self._lock:
                time.sleep(self._wait_seconds())
                self._last_call = time.monotonic()
            try:
                return super().generate(prompt, schema, *args, **kwargs)
            except ClientError as error:
                if error.code == 429 and attempt < MAX_ATTEMPTS:
                    time.sleep(retry_delay_seconds(error))
                    continue
                raise
        raise AssertionError("unreachable")

    def generate(self, prompt: str, schema: Any = None, *args, **kwargs):
        try:
            return self._throttled(prompt, schema, *args, **kwargs)
        except ClientError as error:
            if not is_schema_rejection(error, schema):
                raise
        text, cost = self._throttled(_json_prompt(prompt, schema), None, *args, **kwargs)
        return schema.model_validate_json(extract_json(text)), cost

    # async ----------------------------------------------------------------
    async def _a_throttled(self, prompt: str, schema: Any, *args, **kwargs):
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            async with self._async_lock:
                await asyncio.sleep(self._wait_seconds())
                self._last_call = time.monotonic()
            try:
                return await super().a_generate(prompt, schema, *args, **kwargs)
            except ClientError as error:
                if error.code == 429 and attempt < MAX_ATTEMPTS:
                    await asyncio.sleep(retry_delay_seconds(error))
                    continue
                raise
        raise AssertionError("unreachable")

    async def a_generate(self, prompt: str, schema: Any = None, *args, **kwargs):
        try:
            return await self._a_throttled(prompt, schema, *args, **kwargs)
        except ClientError as error:
            if not is_schema_rejection(error, schema):
                raise
        text, cost = await self._a_throttled(_json_prompt(prompt, schema), None, *args, **kwargs)
        return schema.model_validate_json(extract_json(text)), cost


@lru_cache(maxsize=1)
def get_judge() -> ThrottledGeminiJudge:
    settings = get_settings()
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set; the judge model needs it")
    return ThrottledGeminiJudge(
        model=settings.judge_model,
        api_key=settings.google_api_key,
        temperature=0,
        min_interval_s=settings.judge_min_interval_s,
    )
