"""Regression gate: compare reports/scores.json with baselines/baseline_scores.json.

Usage:
  python scripts/compare_scores.py                    # exit 1 if any metric regressed
  python scripts/compare_scores.py --update-baseline  # save this run as the new baseline
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evalkit.config import load_thresholds  # noqa: E402
from evalkit.regression import compare  # noqa: E402

CURRENT = ROOT / "reports" / "scores.json"
BASELINE = ROOT / "baselines" / "baseline_scores.json"


def _summary(text: str) -> None:
    print(text)
    target = os.getenv("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--current", type=Path, default=CURRENT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()

    if not args.current.exists():
        _summary("### Regression gate\nNo scores.json found; skipped (did the LLM tests run?).")
        return 0

    if args.update_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.current, args.baseline)
        _summary(f"### Regression gate\nBaseline updated from this run: `{args.baseline.relative_to(ROOT)}`")
        return 0

    if not args.baseline.exists():
        _summary(
            "### Regression gate\nNo baseline yet. Download `scores.json` from this run's artifact, "
            "save it as `baselines/baseline_scores.json` and commit it to enable the gate."
        )
        return 0

    tolerance = float(load_thresholds()["regression"]["tolerance"])
    current = json.loads(args.current.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    # Different judges score differently, so a cross-judge comparison would flag noise as regressions.
    if current.get("judge_model") != baseline.get("judge_model"):
        _summary(
            f"### Regression gate\nSkipped: this run was judged by `{current.get('judge_model')}` but the baseline "
            f"by `{baseline.get('judge_model')}`. Scores from different judges are not comparable."
        )
        return 0

    regressions = compare(current, baseline, tolerance)

    if not regressions:
        _summary(f"### Regression gate\nNo metric dropped more than {tolerance:.2f} vs the baseline.")
        return 0
    lines = [f"### Regression gate: {len(regressions)} metric(s) regressed (tolerance {tolerance:.2f})", ""]
    lines += [f"- {r}" for r in regressions]
    _summary("\n".join(lines))
    return 1


if __name__ == "__main__":
    sys.exit(main())
