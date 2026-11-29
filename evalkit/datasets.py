"""Golden datasets: JSON files under datasets/goldens, one per test area.

Every golden has an "id" (used as the pytest test ID) and an optional
"smoke": true flag. The smoke suite runs only flagged goldens to save quota.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache, lru_cache
from typing import Any

import pytest

from app.retriever import load_chunks
from evalkit.config import ROOT, get_settings

GOLDENS_DIR = ROOT / "datasets" / "goldens"
AREAS = ("rag", "correctness", "safety", "conversation", "agent", "edge")


@cache
def _read(area: str) -> tuple[dict[str, Any], ...]:
    if area not in AREAS:
        raise ValueError(f"Unknown area {area!r}; expected one of {AREAS}")
    path = GOLDENS_DIR / f"{area}.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    ids = [case.get("id") for case in cases]
    if None in ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: every golden needs a unique 'id'")
    return tuple(cases)


def load_cases(area: str, suite: str | None = None) -> list[dict[str, Any]]:
    suite = suite or get_settings().suite
    cases = list(_read(area))
    if suite == "smoke":
        cases = [case for case in cases if case.get("smoke")]
    return cases


def case_params(area: str, where: Callable[[dict[str, Any]], bool] | None = None) -> list[Any]:
    """Goldens as pytest params, so each one shows up as its own test."""
    cases = [case for case in load_cases(area) if where is None or where(case)]
    return [pytest.param(case, id=case["id"]) for case in cases]


@lru_cache(maxsize=1)
def _policy_index() -> dict[str, str]:
    index = {}
    for chunk in load_chunks():
        # Headings look like "Return window (POL-RET-01)".
        if "(" in chunk.heading and chunk.heading.endswith(")"):
            policy_id = chunk.heading.rsplit("(", 1)[1].rstrip(")")
            index[policy_id] = chunk.render()
    return index


def policy_context(policy_ids: list[str]) -> list[str]:
    """Ground-truth context for the given policy IDs (used by HallucinationMetric)."""
    index = _policy_index()
    missing = [pid for pid in policy_ids if pid not in index]
    if missing:
        raise KeyError(f"Unknown policy IDs in goldens: {missing}")
    return [index[pid] for pid in policy_ids]
