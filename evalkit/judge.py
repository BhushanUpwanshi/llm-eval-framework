"""The LLM judge: Gemini through DeepEval's native GeminiModel, with throttling.

DeepEval already retries Gemini errors. On the free tier the real problem is
requests per minute, so this subclass spaces calls out instead of bursting
and hitting 429s.
"""

from __future__ import annotations

import asyncio
import threading
import time
from functools import lru_cache

from deepeval.models import GeminiModel

from evalkit.config import get_settings


class ThrottledGeminiJudge(GeminiModel):
    def __init__(self, *args, min_interval_s: float = 6.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.min_interval_s = min_interval_s
        self._last_call = 0.0
        self._lock = threading.Lock()
        self._async_lock: asyncio.Lock | None = None

    def _wait_seconds(self) -> float:
        return max(0.0, self._last_call + self.min_interval_s - time.monotonic())

    def generate(self, *args, **kwargs):
        with self._lock:
            time.sleep(self._wait_seconds())
            self._last_call = time.monotonic()
        return super().generate(*args, **kwargs)

    async def a_generate(self, *args, **kwargs):
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        async with self._async_lock:
            await asyncio.sleep(self._wait_seconds())
            self._last_call = time.monotonic()
        return await super().a_generate(*args, **kwargs)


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
