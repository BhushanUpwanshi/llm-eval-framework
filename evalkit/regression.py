"""Regression gate: compare a run's metric scores with a saved baseline.

Only cases present in both runs are compared, so a smoke run can be checked
against a full-suite baseline. Scores are averaged per (area, metric) over
those shared cases, which smooths out single-case judge noise.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass
class Regression:
    area: str
    metric: str
    baseline: float
    current: float
    cases: int

    @property
    def drop(self) -> float:
        return round(self.baseline - self.current, 4)

    def __str__(self) -> str:
        return (
            f"{self.area}/{self.metric}: {self.baseline:.2f} -> {self.current:.2f} "
            f"(drop {self.drop:.2f} over {self.cases} shared cases)"
        )


def _scores(run: dict[str, Any]) -> dict[tuple[str, str, str], float]:
    return {
        (r["area"], r["metric"], r["case_id"]): r["score"]
        for r in run.get("results", [])
        if r.get("score") is not None
    }


def compare(current: dict[str, Any], baseline: dict[str, Any], tolerance: float) -> list[Regression]:
    """Return (area, metric) pairs whose average over shared cases fell by more than `tolerance`."""
    now, base = _scores(current), _scores(baseline)
    pairs: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for key in now.keys() & base.keys():
        area, metric, _ = key
        pairs[(area, metric)].append((base[key], now[key]))

    regressions = []
    for (area, metric), values in sorted(pairs.items()):
        base_avg = sum(b for b, _ in values) / len(values)
        now_avg = sum(n for _, n in values) / len(values)
        if base_avg - now_avg > tolerance:
            regressions.append(Regression(area, metric, round(base_avg, 4), round(now_avg, 4), len(values)))
    return regressions
