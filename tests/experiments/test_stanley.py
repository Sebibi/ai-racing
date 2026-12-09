import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import train
import tune_stanley
from ai_racing.controllers import StanleyController
from ai_racing.experiments.stanley import evaluate_batch
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.simulation.rollout import record_rollout
from ai_racing.tracks import circle


def test_batched_metrics_match_individual_rollouts_through_finish_or_timeout() -> None:
    track = circle(radius=15).to(dtype=torch.float64)
    reference = CenterlineReference(track, 12)
    vehicle = PointMass(dt=0.125)
    controller_dt = 0.2
    start_speed = 5.0
    speeds = [2.0, 0.25, 0.0078125]
    cross_track_gains = [1.0, 4.0, 2.0]
    batched_controller = StanleyController(
        mass=vehicle.mass, speed_gain=torch.tensor(speeds), cross_track_gain=torch.tensor(cross_track_gains),
    )
    batched = CenterlineSimulation(
        vehicle, batched_controller, reference, controller_dt=controller_dt, start_speed=start_speed,
    )
    max_steps = 128
    metrics = evaluate_batch(batched, len(speeds), max_steps)

    assert metrics[0].lap_time_s < metrics[1].lap_time_s < max_steps * vehicle.dt
    assert metrics[2].lap_time_s is None
    for actual, speed_gain, cross_track_gain in zip(metrics, speeds, cross_track_gains, strict=True):
        controller = StanleyController(mass=vehicle.mass, speed_gain=speed_gain, cross_track_gain=cross_track_gain)
        simulation = CenterlineSimulation(
            vehicle, controller, reference, controller_dt=controller_dt, start_speed=start_speed,
        )
        duration = {"seconds": max_steps * vehicle.dt} if actual.lap_time_s is None else {"num_laps": 1}
        rollout = record_rollout(simulation, record_controls=True, **duration)
        expected = rollout.metrics()
        assert actual.lap_time_s == pytest.approx(next(iter(expected["lap_times_s"]), None))
        assert actual.rms_cross_track_error_m == pytest.approx(expected["rms_cross_track_error_m"])
        assert actual.max_cross_track_error_m == pytest.approx(expected["max_cross_track_error_m"])
        assert actual.progress_m == pytest.approx(rollout.progress.max())
        assert rollout.control is not None
        finish_time = actual.lap_time_s if actual.lap_time_s is not None else rollout.time[-1]
        forces = rollout.control.applied_force[rollout.control.time < finish_time] / [vehicle.max_fx, vehicle.max_fy]
        expected_slew_cost = np.square(np.diff(forces, axis=0)).sum() / controller_dt
        assert actual.control_slew_cost_per_s == pytest.approx(expected_slew_cost)


@pytest.mark.parametrize(("use_train", "timeout", "control_smoothing"), [(True, False, 0.5), (False, False, 0), (False, True, 0.5)])
def test_tuning_cli_saves_trial_metrics_and_qualifies_finishers(
    use_train: bool, timeout: bool, control_smoothing: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "stanley.yaml"
    config.write_text(
        "shared:\n  track: circle\n  mass: 900\n"
        "train:\n  controller: ppo\n  updates: 2\n"
        "tune:\n  trials: 3\n  batch_size: 2\n  control_smoothing: 0.5\n  output_dir: tuning\n",
        encoding="utf-8",
    )
    argv = ["train.py", "--controller", "stanley"] if use_train else ["tune_stanley.py"]
    argv.extend(["--config", str(config), "--device", "cpu"])
    if control_smoothing == 0:
        argv.extend(["--control-smoothing", "0"])
    if timeout:
        argv.extend(["--max-seconds", "0.1"])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)

    assert (train.main() if use_train else tune_stanley.main()) == int(timeout)

    output = tmp_path / "tuning"
    summary = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    with (output / "trials.csv").open(newline="", encoding="utf-8") as file:
        trials = list(csv.DictReader(file))
    assert len(trials) == 3
    assert summary["control_smoothing_s2"] == control_smoothing
    assert float(trials[0]["speed_gain"]) == StanleyController(mass=900).speed_gain
    checkpoint = output / "best_controller.json"
    if timeout:
        assert summary["completed_trials"] == 0
        assert summary["best"] is None
        assert all(trial["state"] == "PRUNED" and not trial["lap_time_s"] for trial in trials)
        assert all(float(trial["progress_m"]) > 0 for trial in trials)
        assert not checkpoint.exists()
    else:
        best = summary["best"]
        assert best["score"] == min(float(trial["score"]) for trial in trials if trial["state"] == "COMPLETE")
        assert best["control_slew_cost_per_s"] > 0
        assert best["score"] == pytest.approx(
            best["lap_time_s"] + 3 * best["rms_cross_track_error_m"]
            + control_smoothing * best["control_slew_cost_per_s"],
        )
        controller = StanleyController(mass=800)
        controller.load(checkpoint)
        assert controller.mass == 900
        assert controller.cross_track_gain == best["cross_track_gain"]
