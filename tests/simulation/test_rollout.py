from math import pi
from pathlib import Path

import pytest
import torch

from ai_racing.controllers import StanleyController
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.simulation.rollout import record_rollout
from ai_racing.tracks import circle, load_csv, load_racing_line


def test_records_lap_time_from_progress_crossing() -> None:
    track = circle(radius=10, track_width=4)
    vehicle = PointMass()
    controller = StanleyController(mass=vehicle.mass)
    simulation = CenterlineSimulation(vehicle, controller, CenterlineReference(track, 7))
    metrics = record_rollout(simulation, 10).metrics()

    assert metrics["completed_laps"] == 1
    assert metrics["lap_times_s"] == pytest.approx([2 * pi * 10 / 7], abs=0.1)
    assert metrics["max_cross_track_error_m"] < 0.05


def test_bundled_optimized_line_changes_the_rollout_reference() -> None:
    data = Path(__file__).resolve().parents[2] / "data" / "tracks"
    track = load_csv(data / "spielberg.csv")
    line = load_racing_line(data / "racelines" / "spielberg.csv")
    vehicle = PointMass()
    controller = StanleyController(mass=vehicle.mass)
    reference = CenterlineReference(track, 18, racing_line=line)
    simulation = CenterlineSimulation(vehicle, controller, reference)
    rollout = record_rollout(simulation, 1)

    torch.testing.assert_close(
        torch.from_numpy(rollout.position[0]), torch.tensor([0.072962, -5.735922], dtype=torch.float64)
    )
    assert rollout.metrics()["reference_lap_length_m"] == line.lap_length.item()
    assert rollout.metrics()["max_cross_track_error_m"] < 0.1
