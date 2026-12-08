"""Paths and metadata for saved racing-line plans."""

import json
from pathlib import Path

PLAN_FORMAT = "ai_racing.plan.v1"
PLAN_CSV = "racing_line.csv"
PLAN_SUMMARY = "summary.json"


def plan_csv_path(path: Path) -> Path:
    return path / PLAN_CSV if path.is_dir() else path


def read_plan_summary(csv_path: Path) -> dict | None:
    summary_path = csv_path.with_name(PLAN_SUMMARY)
    if csv_path.name != PLAN_CSV or not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary if summary.get("format") == PLAN_FORMAT else None
