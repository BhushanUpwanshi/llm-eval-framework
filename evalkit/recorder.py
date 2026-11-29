"""Collects metric scores and non-functional measures, then writes reports.

Outputs, under reports/:
  scores.json  - every metric score with reason, plus per-area averages (input to the regression gate)
  summary.md   - readable table, also appended to the GitHub Actions job summary
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class MetricResult:
    area: str
    case_id: str
    metric: str
    score: float | None
    threshold: float | None
    success: bool | None
    reason: str | None
    error: str | None = None


@dataclass
class Measure:
    area: str
    case_id: str
    name: str
    value: float
    budget: float | None


class Recorder:
    def __init__(self) -> None:
        self.results: list[MetricResult] = []
        self.measures: list[Measure] = []

    def record_metrics(self, area: str, case_id: str, metrics: Iterable[Any]) -> None:
        for metric in metrics:
            name = getattr(metric, "__name__", type(metric).__name__)
            score = getattr(metric, "score", None)
            self.results.append(
                MetricResult(
                    area=area,
                    case_id=case_id,
                    metric=str(name),
                    score=None if score is None else round(float(score), 4),
                    threshold=getattr(metric, "threshold", None),
                    success=getattr(metric, "success", None),
                    reason=getattr(metric, "reason", None),
                    error=getattr(metric, "error", None),
                )
            )

    def record_measure(self, area: str, case_id: str, name: str, value: float, budget: float | None = None) -> None:
        self.measures.append(Measure(area, case_id, name, round(float(value), 2), budget))

    def averages(self) -> dict[str, dict[str, float]]:
        buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
        for result in self.results:
            if result.score is not None:
                buckets[(result.area, result.metric)].append(result.score)
        averages: dict[str, dict[str, float]] = defaultdict(dict)
        for (area, metric), scores in sorted(buckets.items()):
            averages[area][metric] = round(sum(scores) / len(scores), 4)
        return dict(averages)

    def to_dict(self, meta: dict[str, Any]) -> dict[str, Any]:
        return {
            **meta,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "averages": self.averages(),
            "results": [asdict(r) for r in self.results],
            "measures": [asdict(m) for m in self.measures],
        }

    def summary_markdown(self, meta: dict[str, Any]) -> str:
        lines = [
            "## LLM eval results",
            "",
            f"Suite: `{meta.get('suite')}` | App model: `{meta.get('app_model')}` | Judge: `{meta.get('judge_model')}`",
            "",
        ]
        if not self.results and not self.measures:
            return "\n".join(lines + ["No LLM evaluations ran (missing API keys or no tests selected)."]) + "\n"

        gated = [r for r in self.results if r.threshold is not None]
        passed = sum(1 for r in gated if r.success)
        report_only = len(self.results) - len(gated)
        note = f" ({report_only} report-only scores not gated)" if report_only else ""
        lines += [f"**{passed}/{len(gated)} metric checks passed**{note}", ""]
        lines += ["| Area | Metric | Avg score | Checks | Failed |", "|---|---|---|---|---|"]
        for area, metrics in self.averages().items():
            for metric, avg in metrics.items():
                rows = [r for r in self.results if r.area == area and r.metric == metric]
                failed = sum(1 for r in rows if r.success is False)
                lines.append(f"| {area} | {metric} | {avg:.2f} | {len(rows)} | {failed} |")

        failures = [r for r in self.results if r.success is False]
        if failures:
            lines += ["", "### Failed checks", ""]
            for r in failures:
                reason = (r.error or r.reason or "").replace("\n", " ")[:300]
                score = "n/a" if r.score is None else f"{r.score:.2f}"
                lines.append(f"- `{r.area}/{r.case_id}` **{r.metric}** {score} (threshold {r.threshold}): {reason}")

        over_budget = [m for m in self.measures if m.budget is not None and m.value > m.budget]
        if self.measures:
            lines += ["", f"### Budgets: {len(self.measures) - len(over_budget)}/{len(self.measures)} within limit"]
            for m in over_budget:
                lines.append(f"- `{m.area}/{m.case_id}` {m.name} = {m.value} (budget {m.budget})")
        return "\n".join(lines) + "\n"

    def write(self, reports_dir: Path, meta: dict[str, Any]) -> Path:
        reports_dir.mkdir(parents=True, exist_ok=True)
        scores_path = reports_dir / "scores.json"
        scores_path.write_text(json.dumps(self.to_dict(meta), indent=2), encoding="utf-8")
        summary = self.summary_markdown(meta)
        (reports_dir / "summary.md").write_text(summary, encoding="utf-8")
        step_summary = os.getenv("GITHUB_STEP_SUMMARY")
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as handle:
                handle.write(summary)
        return scores_path


RECORDER = Recorder()
