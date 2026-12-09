"""Build and save fixed track phases for a planned lap."""

import csv
import math
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from ai_racing.planning.artifacts import PLAN_CSV
from ai_racing.simulation import CenterlineReference
from ai_racing.tracks import Track

TRACK_PHASES = "track_phases.csv"
PHASE_NAMES = ("straight", "corner_entry", "mid_corner", "corner_exit")
DEFAULT_BRAKING_LEAD_PERCENT = 20.0
DEFAULT_MAX_BRAKING_LEAD_M = 50.0
_COLUMNS = ("start_station_m", "end_station_m", "phase", "braking", "planned_braking")


def track_phases_path(plan_csv: Path) -> Path:
    filename = TRACK_PHASES if plan_csv.name == PLAN_CSV else f"{plan_csv.stem}_{TRACK_PHASES}"
    return plan_csv.with_name(filename)


@dataclass(frozen=True)
class TrackPhases:
    edges: NDArray[np.float64]
    phase_ids: NDArray[np.int64]
    braking: NDArray[np.bool_]
    planned_braking: NDArray[np.bool_] | None = None

    @property
    def planned_braking_starts(self) -> NDArray[np.float64]:
        mask = self.braking if self.planned_braking is None else self.planned_braking
        return self.edges[:-1][mask & ~np.roll(mask, 1)]

    def save(self, path: Path) -> None:
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / path.name
            with staged.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(_COLUMNS)
                planned = self.braking if self.planned_braking is None else self.planned_braking
                for start, end, phase, braking, planned_braking in zip(
                    self.edges[:-1], self.edges[1:], self.phase_ids, self.braking, planned, strict=True,
                ):
                    writer.writerow((start, end, PHASE_NAMES[phase], int(braking), int(planned_braking)))
            staged.replace(path)

    @classmethod
    def load(cls, path: Path) -> "TrackPhases":
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        try:
            starts = np.array([float(row["start_station_m"]) for row in rows])
            ends = np.array([float(row["end_station_m"]) for row in rows])
            phase_ids = np.array([PHASE_NAMES.index(row["phase"]) for row in rows], dtype=np.int64)
            braking = np.array([("0", "1").index(row["braking"]) for row in rows], dtype=bool)
            planned_braking = np.array([
                ("0", "1").index(row.get("planned_braking", row["braking"])) for row in rows
            ], dtype=bool)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid track phases in {path}.") from exc
        if not (
            starts.size and starts[0] == 0 and np.array_equal(starts[1:], ends[:-1])
            and np.isfinite(ends).all() and (ends > starts).all()
        ):
            raise ValueError(f"Track phases in {path} must cover one contiguous lap starting at zero.")
        return cls(np.r_[starts, ends[-1]], phase_ids, braking, planned_braking)


def build_track_phases(
    track: Track, plan_csv: Path | None = None, *,
    braking_lead_percent: float = DEFAULT_BRAKING_LEAD_PERCENT,
    max_braking_lead_m: float = DEFAULT_MAX_BRAKING_LEAD_M,
) -> TrackPhases:
    """Label corner phases and braking windows along the planned lap."""
    if not all(math.isfinite(value) and value >= 0 for value in (braking_lead_percent, max_braking_lead_m)):
        raise ValueError("Braking lead percent and maximum distance must be finite and nonnegative.")
    lap_length = track.lap_length.item()
    count = max(64, math.ceil(lap_length))
    edges = np.linspace(0, lap_length, count + 1)
    stations = (edges[:-1] + edges[1:]) / 2
    step = lap_length / count
    smoothing_distance = min(5.0, lap_length / 150)
    curvature = CenterlineReference(track, 1.0).sample(track.lap_length.new_tensor(stations))["curvature"]
    curvature = gaussian_filter1d(curvature.detach().cpu().numpy(), smoothing_distance / step, mode="wrap")

    # The relative threshold separates the shallow sections of an oval from its turns.
    magnitude = np.abs(curvature)
    shoulder = max(0.0015, min(1.5 * np.percentile(magnitude, 10), 0.25 * magnitude.max()))
    direction = _turn_directions(curvature, shoulder, math.floor(4 * smoothing_distance / step))
    phases = np.zeros(count, dtype=np.int64)
    for indices in _periodic_runs(direction):
        heading_change = magnitude[indices] * step
        if direction[indices[0]] == 0 or heading_change.sum() < math.radians(10) or heading_change.max() < 0.003 * step:
            continue
        if len(indices) == count:
            phases[indices] = 2
            continue
        fraction = (heading_change.cumsum() - heading_change / 2) / heading_change.sum()
        phases[indices] = np.select([fraction < 0.25, fraction >= 0.75], [1, 3], default=2)

    planned_braking = np.zeros(count, dtype=bool)
    lead_windows = []
    if plan_csv is not None:
        acceleration = _planned_acceleration(plan_csv, stations, lap_length, step)
        active = acceleration <= -1.0
        for indices in _periodic_runs(active):
            zone_length = len(indices) * step
            if not active[indices[0]] or zone_length < min(3.0, lap_length / 50):
                continue
            planned_braking[indices] = True
            start = edges[indices[0]]
            lead = min(zone_length * (braking_lead_percent / 100), max_braking_lead_m, lap_length)
            if lead > 0:
                if start < lead:
                    lead_windows.extend(((start - lead + lap_length, lap_length), (0.0, start)))
                else:
                    lead_windows.append((start - lead, start))

    if lead_windows:
        # Add the exact lead-in boundaries, even when they fall between grid samples.
        refined_edges = np.union1d(edges, lead_windows)
        original_bins = np.searchsorted(edges[1:-1], refined_edges[:-1], side="right")
        phases = phases[original_bins]
        planned_braking = planned_braking[original_bins]
        edges = refined_edges
    braking = planned_braking.copy()
    if lead_windows:
        for start, end in np.searchsorted(edges, lead_windows):
            braking[start:end] = True

    changes = (
        (phases[1:] != phases[:-1]) | (braking[1:] != braking[:-1])
        | (planned_braking[1:] != planned_braking[:-1])
    )
    starts = np.r_[0, np.flatnonzero(changes) + 1]
    return TrackPhases(edges[np.r_[starts, len(phases)]], phases[starts], braking[starts], planned_braking[starts])


def _turn_directions(curvature: NDArray, shoulder: float, max_gap_samples: int) -> NDArray:
    direction = np.where(np.abs(curvature) >= shoulder, np.sign(curvature), 0)
    # Fill brief dips that are still curving in the same direction across the gap.
    for gap in _periodic_runs(direction):
        if direction[gap[0]] or len(gap) > max_gap_samples:
            continue
        before = direction[gap[0] - 1]
        after = direction[(gap[-1] + 1) % direction.size]
        if before == after and before and np.all(before * curvature[gap] >= shoulder / 4):
            direction[gap] = before
    return direction


def _periodic_runs(values: NDArray) -> Iterator[NDArray[np.int64]]:
    starts = np.flatnonzero(values != np.roll(values, 1))
    if starts.size == 0:
        yield np.arange(values.size)
    for start, stop in zip(starts, np.r_[starts[1:], starts[:1] + values.size], strict=True):
        yield np.arange(start, stop) % values.size


def _planned_acceleration(
    path: Path, stations: NDArray[np.float64], lap_length: float, step: float,
) -> NDArray[np.float64]:
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1, encoding="utf-8-sig")
    fields = data.dtype.names or ()
    if "track_station_m" not in fields or not {"speed_mps", "ax_mps2"}.intersection(fields) or len(data) < 2:
        return np.zeros_like(stations)
    station = data["track_station_m"]
    field = "ax_mps2" if "ax_mps2" in fields else "speed_mps"
    if not (np.isfinite(station).all() and np.isfinite(data[field]).all()):
        raise ValueError(f"Plan {path} contains non-finite stations or {field} values.")
    profile = np.interp(stations, station, data[field], period=lap_length)
    if field == "ax_mps2":
        return profile
    # Older plans can estimate longitudinal acceleration from the periodic speed profile.
    speed_squared = profile**2
    return (np.roll(speed_squared, -1) - np.roll(speed_squared, 1)) / (4 * step)
