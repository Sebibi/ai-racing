"""Paths and metadata for saved racing-line plans."""

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

PLAN_FORMAT = "ai_racing.plan.v1"
PLAN_CSV = "racing_line.csv"
PLAN_SUMMARY = "summary.json"
_RESET_COLUMNS = ("x_m", "y_m", "speed_mps", "track_station_m", "yaw_rad")


def plan_csv_path(path: Path) -> Path:
    return path / PLAN_CSV if path.is_dir() else path


def read_plan_summary(csv_path: Path) -> dict | None:
    summary_path = csv_path.with_name(PLAN_SUMMARY)
    if csv_path.name != PLAN_CSV or not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary if summary.get("format") == PLAN_FORMAT else None


def read_plan_speed_profile(csv_path: Path) -> NDArray[np.float64] | None:
    """Read the centerline stations and speeds from a plan when both are available."""
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        fields = [field.strip() for field in file.readline().strip().removeprefix("#").split(",")]
        names = ("track_station_m", "speed_mps")
        if not set(names).issubset(fields):
            return None
        return np.loadtxt(file, delimiter=",", usecols=[fields.index(name) for name in names], ndmin=2)


def read_plan_reset_samples(csv_path: Path) -> NDArray[np.float64]:
    """Read position, speed, centerline station, and heading from a planned lap."""
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        fields = [field.strip() for field in file.readline().strip().removeprefix("#").split(",")]
        missing = [name for name in _RESET_COLUMNS if name not in fields]
        if missing:
            raise ValueError(f"Reference lap {csv_path} is missing reset columns: {', '.join(missing)}.")
        columns = [fields.index(name) for name in _RESET_COLUMNS]
        return np.loadtxt(file, delimiter=",", usecols=columns, ndmin=2)
