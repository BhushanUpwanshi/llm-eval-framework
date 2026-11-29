"""Settings from environment variables plus thresholds from config/thresholds.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS_FILE = ROOT / "config" / "thresholds.yaml"

SUITES = ("smoke", "full")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None
    groq_api_key: str | None
    judge_model: str
    app_model: str
    suite: str
    judge_min_interval_s: float
    async_mode: bool
    reports_dir: Path
    thresholds: dict[str, Any] = field(repr=False)

    @property
    def has_llm_keys(self) -> bool:
        return bool(self.google_api_key and self.groq_api_key)

    def threshold(self, area: str, metric: str) -> float | None:
        """Pass threshold, or None for a report-only metric."""
        try:
            value = self.thresholds[area][metric]
        except KeyError as error:
            raise KeyError(f"No threshold for {area}.{metric} in {THRESHOLDS_FILE.name}") from error
        return None if value is None else float(value)

    def budget(self, name: str) -> float:
        return float(self.thresholds["budgets"][name])


def load_thresholds(path: Path = THRESHOLDS_FILE) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    suite = os.getenv("EVAL_SUITE", "smoke").strip().lower()
    if suite not in SUITES:
        raise ValueError(f"EVAL_SUITE must be one of {SUITES}, got {suite!r}")
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        judge_model=os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite"),
        app_model=os.getenv("APP_MODEL", "openai/gpt-oss-120b"),
        suite=suite,
        # Free-tier Gemini allows only a handful of requests per minute.
        judge_min_interval_s=float(os.getenv("JUDGE_MIN_INTERVAL_S", "6")),
        # Sync mode sends one judge call at a time, which keeps free-tier rate limits happy.
        async_mode=_env_bool("EVAL_ASYNC", False),
        reports_dir=Path(os.getenv("REPORTS_DIR", ROOT / "reports")),
        thresholds=load_thresholds(),
    )
