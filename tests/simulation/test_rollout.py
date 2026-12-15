from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDictBase
from torch import Tensor

from ai_racing.controllers import StanleyController
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.simulation.rollout import record_rollout, save_rollout_csv
from ai_racing.tracks import circle, load_csv, load_racing_line


class ConstantForceController(StanleyController):
    def step(self, observation: TensorDictBase) -> Tensor:
        position = observation["position"]
        return position.new_tensor([12000, -24000]).expand_as(position)


def test_rollout_records_applied_acceleration_in_the_vehicle_frame() -> None:
    track = circle(radius=30)
    vehicle = PointMass()
    controller = ConstantForceController(mass=vehicle.mass)
    simulation = CenterlineSimulation(vehicle, controller, CenterlineReference(track, 7))
    rollout = record_rollout(simulation, 0.3)

    assert rollout.acceleration.shape == (len(rollout.time) - 1, 2)
    expected = torch.tensor([15.0, -30.0], dtype=torch.float64) / sqrt(2)
    applied = torch.from_numpy(rollout.acceleration)
    torch.testing.assert_close(applied, expected.expand_as(applied))


def test_control_trace_records_ticks_between_physics_samples(tmp_path: Path) -> None:
    track = circle(radius=30)
    vehicle = PointMass(dt=0.04)
    controller = ConstantForceController(mass=vehicle.mass)
    simulation = CenterlineSimulation(vehicle, controller, CenterlineReference(track, 7), controller_dt=0.03)
    rollout = record_rollout(simulation, 0.16, record_controls=True)

    assert rollout.control is not None
    assert rollout.control.time == pytest.approx([0, .03, .06, .09, .12, .15])
    positions = rollout.control.observations["position"]
    torch.testing.assert_close(positions[[0, 4]], torch.from_numpy(rollout.position[[0, 3]]))
    control_distance = (positions[1] - positions[0]).norm()
    physics_distance = (torch.from_numpy(rollout.position[1]) - positions[0]).norm()
    assert 0 < control_distance < physics_distance

    save_rollout_csv(tmp_path, rollout)
    telemetry = np.genfromtxt(tmp_path / "telemetry.csv", delimiter=",", names=True)
    controls = np.genfromtxt(tmp_path / "controls.csv", delimiter=",", names=True)
    np.testing.assert_allclose(telemetry["time_s"], [0, .04, .08, .12, .16])
    np.testing.assert_allclose(telemetry["ax_mps2"][:-1], rollout.acceleration[:, 0])
    assert np.isnan(telemetry["ax_mps2"][-1])
    assert np.isnan(telemetry["ay_mps2"][-1])
    np.testing.assert_allclose(controls["time_s"], [0, .03, .06, .09, .12, .15])
    np.testing.assert_allclose(controls["requested_fx_n"], 12000)
    np.testing.assert_allclose(controls["requested_fy_n"], -24000)
    np.testing.assert_allclose(controls["applied_fx_n"], 12000 / sqrt(2))
    np.testing.assert_allclose(controls["applied_fy_n"], -24000 / sqrt(2))


def test_records_lap_time_from_progress_crossing() -> None:
    track = circle(radius=10, track_width=4)
    vehicle = PointMass()
    controller = StanleyController(mass=vehicle.mass)
    simulation = CenterlineSimulation(vehicle, controller, CenterlineReference(track, 7))
    metrics = record_rollout(simulation, 10).metrics()

    assert metrics["completed_laps"] == 1
    assert metrics["lap_times_s"] == pytest.approx(
        [2 * pi * 10 / metrics["mean_speed_mps"]], abs=0.05
    )
    assert metrics["clean_laps"] == 1
    assert metrics["clean_lap_times_s"] == metrics["lap_times_s"]
    assert metrics["first_off_track_s"] is None
    assert metrics["max_cross_track_error_m"] < 0.05


@pytest.mark.parametrize("exit_at_finish", [False, True])
def test_playback_station_crossing_after_leaving_the_track_is_not_a_clean_lap(
    monkeypatch: pytest.MonkeyPatch, exit_at_finish: bool,
) -> None:
    track = circle(radius=10, track_width=4)
    vehicle = PointMass()
    controller = StanleyController(mass=vehicle.mass)
    simulation = CenterlineSimulation(vehicle, controller, CenterlineReference(track, 7))

    def step(state, **_):
        station = state["station"] + 0.6 * track.lap_length
        frame = track.sample_frame(station)
        off_track = bool(station >= track.lap_length) == exit_at_finish
        position = frame.center + frame.left * (frame.left_width + 0.5) * off_track
        return state.clone().update({"station": station, "position": position})

    monkeypatch.setattr(simulation, "step", step)
    metrics = record_rollout(simulation, 0.2).metrics()
    assert metrics["completed_laps"] == 1
    assert metrics["clean_laps"] == 0
    assert metrics["clean_lap_times_s"] == []
    assert metrics["first_off_track_s"] == pytest.approx(0.2 if exit_at_finish else 0.1)


def test_lap_rollout_ends_at_the_first_sample_past_the_finish() -> None:
    track = circle(radius=10, track_width=4).to(dtype=torch.float32)
    vehicle = PointMass()
    controller = StanleyController(mass=vehicle.mass)
    simulation = CenterlineSimulation(vehicle, controller, CenterlineReference(track, 7), controller_dt=0.07)

    rollout = record_rollout(simulation, num_laps=2, record_controls=True)

    finish = 2 * rollout.lap_length
    assert rollout.progress[-2] < finish <= rollout.progress[-1]
    metrics = rollout.metrics()
    assert metrics["completed_laps"] == 2
    assert 0 <= rollout.time[-1] - sum(metrics["lap_times_s"]) < vehicle.dt
    assert len(rollout.acceleration) == len(rollout.time) - 1
    assert rollout.control is not None
    assert rollout.control.time[-1] < rollout.time[-1]


def test_lap_rollout_is_bounded_when_the_car_stalls(monkeypatch: pytest.MonkeyPatch) -> None:
    track = circle(radius=10, track_width=4)
    vehicle = PointMass()
    controller = StanleyController(mass=vehicle.mass)
    reference = CenterlineReference(track, 7)
    simulation = CenterlineSimulation(vehicle, controller, reference)
    monkeypatch.setattr(simulation, "step", lambda state, **_: state)

    metrics = record_rollout(simulation, num_laps=1).metrics()

    assert metrics["completed_laps"] == 0
    assert 0 <= metrics["duration_s"] - 3 * reference.nominal_lap_time < vehicle.dt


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
    assert rollout.metrics()["first_off_track_s"] is None
