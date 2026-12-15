import csv
from bisect import bisect_left
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from tensordict import TensorDictBase
from tqdm import tqdm

from .centerline import CenterlineSimulation, nearest_station_hint, project_station

_LAP_TIME_LIMIT_FACTOR = 3
_ROLLOUT_BLOCK_STEPS = 64


def cross_track_error(position: torch.Tensor, reference: TensorDictBase) -> torch.Tensor:
    """Measure signed lateral offset from the sampled trajectory in meters."""
    yaw = reference["yaw"]
    left = torch.stack((-yaw.sin(), yaw.cos()), dim=-1)
    return ((position - reference["position"]) * left).sum(dim=-1)


@dataclass(frozen=True)
class ControlTrace:
    """Observations and forces at actual control ticks, including ticks between physics samples."""

    time: NDArray
    observations: TensorDictBase
    requested_force: NDArray
    applied_force: NDArray


@dataclass(frozen=True)
class Rollout:
    """Telemetry for one vehicle, including the initial sample at time zero.

    Each acceleration sample describes the interval between adjacent state
    samples, in the forward/left frame at the start of that interval.
    """

    time: NDArray
    position: NDArray
    speed: NDArray
    progress: NDArray
    cross_track_error: NDArray
    target_speed: float | NDArray
    lap_length: float
    yaw: NDArray
    acceleration: NDArray
    control: ControlTrace | None = None
    first_off_track_s: float | None = None

    @property
    def target_speeds(self) -> NDArray:
        """Return one target speed per telemetry sample."""
        return np.broadcast_to(self.target_speed, self.time.shape)

    def metrics(self) -> dict:
        """Summarize tracking and interpolate times at completed lap stations."""
        speed_error = self.speed - self.target_speed
        furthest = np.maximum.accumulate(self.progress)
        lap_count = int(float(furthest[-1]) / self.lap_length)
        lap_stations = self.lap_length * np.arange(1, lap_count + 1)
        arrivals = np.searchsorted(furthest, lap_stations)
        fraction = (lap_stations - self.progress[arrivals - 1]) / (
            self.progress[arrivals] - self.progress[arrivals - 1]
        )
        crossings = self.time[arrivals - 1] + fraction * (self.time[arrivals] - self.time[arrivals - 1])
        lap_times = np.diff(crossings, prepend=0.0)
        clean_laps = len(crossings)
        if self.first_off_track_s is not None:
            clean_laps = int(np.searchsorted(self.time[arrivals], self.first_off_track_s))
        min_target = float(np.min(self.target_speed))
        max_target = float(np.max(self.target_speed))
        return {
            "duration_s": float(self.time[-1]),
            "reference_lap_length_m": self.lap_length,
            "progress_m": float(self.progress[-1]),
            "completed_laps": len(crossings),
            "lap_times_s": lap_times.tolist(),
            "clean_laps": clean_laps,
            "clean_lap_times_s": lap_times[:clean_laps].tolist(),
            "first_off_track_s": self.first_off_track_s,
            "target_speed_mps": min_target if min_target == max_target else None,
            "min_target_speed_mps": min_target,
            "max_target_speed_mps": max_target,
            "mean_speed_mps": float(self.speed.mean()),
            "max_speed_mps": float(self.speed.max()),
            "rms_speed_error_mps": float(np.sqrt(np.mean(speed_error**2))),
            "max_speed_error_mps": float(np.abs(speed_error).max()),
            "rms_cross_track_error_m": float(np.sqrt(np.mean(self.cross_track_error**2))),
            "max_cross_track_error_m": float(np.abs(self.cross_track_error).max()),
        }


def save_rollout_csv(directory: Path, rollout: Rollout) -> None:
    """Export the physics samples and control ticks on their respective time grids."""
    samples = np.column_stack((
        rollout.time, rollout.progress, rollout.position, rollout.yaw, rollout.speed,
        rollout.target_speeds, rollout.cross_track_error,
    ))
    with (directory / "telemetry.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "time_s", "progress_m", "x_m", "y_m", "yaw_rad", "speed_mps",
            "reference_speed_mps", "cross_track_error_m", "ax_mps2", "ay_mps2",
        ))
        writer.writerows((*sample, *acceleration) for sample, acceleration in zip(
            samples[:-1], rollout.acceleration, strict=True,
        ))
        writer.writerow((*samples[-1], "", ""))

    if rollout.control is not None:
        control = rollout.control
        station = control.observations["station"].numpy()
        speed = control.observations["velocity"].norm(dim=-1).numpy()
        with (directory / "controls.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow((
                "time_s", "progress_m", "speed_mps",
                "requested_fx_n", "requested_fy_n", "applied_fx_n", "applied_fy_n",
            ))
            writer.writerows(np.column_stack((
                control.time, station, speed, control.requested_force, control.applied_force,
            )))


@torch.no_grad()
def record_rollout(
    simulation: CenterlineSimulation, seconds: float | None = None, *,
    num_laps: int | None = None, record_controls: bool = False,
) -> Rollout:
    """Record one vehicle for a duration or until it crosses the requested lap station."""
    if (seconds is None) == (num_laps is None):
        raise ValueError("Specify either a rollout duration or a lap count.")
    reference = simulation.reference
    length = reference.path.lap_length
    lap_length = length.item()
    finish_station = None
    if num_laps is not None:
        if type(num_laps) is not int or num_laps < 1:
            raise ValueError("Rollout lap count must be a positive integer.")
        finish_station = lap_length * num_laps
        seconds = _LAP_TIME_LIMIT_FACTOR * num_laps * reference.nominal_lap_time
    if seconds is None or not isfinite(seconds) or seconds <= 0:
        raise ValueError("Rollout duration must be finite and positive.")
    dt = simulation.vehicle.dt
    max_steps = ceil(seconds / dt)
    state = simulation.reset(length.new_zeros(()))
    history = [state]
    control_times = []
    observations = []

    def record_control(offset: float, observation: TensorDictBase) -> None:
        control_times.append(step * dt + offset)
        observations.append(observation)

    on_control = record_control if record_controls else None
    total = max_steps if finish_station is None else None
    with tqdm(total=total, colour="green", desc="Rollout", unit="step", ncols=80) as progress_bar:
        for start in range(0, max_steps, _ROLLOUT_BLOCK_STEPS):
            stop = min(start + _ROLLOUT_BLOCK_STEPS, max_steps)
            for step in range(start, stop):
                state = simulation.step(state, on_control=on_control)
                history.append(state)
            if finish_station is not None:
                # Check a block together to avoid synchronizing the device at each physics step.
                stations = torch.stack([sample["station"] for sample in history[start + 1:]])
                crossings = np.flatnonzero(stations.cpu().numpy().astype(np.float64) >= finish_station)
                if crossings.size:
                    stop = start + int(crossings[0]) + 1
                    del history[stop + 1:]
                    progress_bar.update(stop - start)
                    break
            progress_bar.update(stop - start)

    steps = len(history) - 1
    control_end = bisect_left(control_times, steps * dt)

    position, velocity, station, yaw = (
        torch.stack([state[key] for state in history])
        for key in ("position", "velocity", "station", "yaw")
    )
    desired = reference.sample(station)
    offset = cross_track_error(position, desired)
    speed = velocity.norm(dim=-1)
    target_speed = desired["speed"]
    ax_world, ay_world = (velocity.diff(dim=0) / dt).unbind(dim=-1)
    cos_yaw, sin_yaw = yaw[:-1].cos(), yaw[:-1].sin()
    acceleration = torch.stack(
        (cos_yaw * ax_world + sin_yaw * ay_world, -sin_yaw * ax_world + cos_yaw * ay_world),
        dim=-1,
    )
    signals = (position, speed, station, offset, target_speed, yaw, acceleration)
    control = None
    if record_controls:
        control_observations = torch.stack(observations[:control_end])
        requested_force = control_observations.pop("requested_force")
        applied_force = simulation.vehicle.limit_force(requested_force)
        signals += (requested_force, applied_force)
        control = ControlTrace(
            np.asarray(control_times[:control_end]), control_observations.cpu(),
            requested_force.cpu().numpy(), applied_force.cpu().numpy(),
        )
    if not all(torch.isfinite(tensor).all() for tensor in signals):
        raise ValueError("Rollout produced non-finite telemetry.")
    track = reference.track
    track_station = station
    if reference.path is not track:
        # Start the projection near the followed line, even when the car is far off track.
        hint = nearest_station_hint(track, desired["position"])
        track_station = project_station(track, position, hint)
    relative_offset = track.sample_frame(track_station).relative_offset(position)
    off_track = np.flatnonzero((relative_offset.abs() > 1).cpu().numpy())
    return Rollout(
        time=np.arange(steps + 1) * dt,
        position=position.cpu().numpy(),
        speed=speed.cpu().numpy(),
        progress=station.cpu().numpy(),
        cross_track_error=offset.cpu().numpy(),
        target_speed=reference.speed if reference.speed is not None else target_speed.cpu().numpy(),
        lap_length=lap_length,
        yaw=yaw.cpu().numpy(),
        acceleration=acceleration.cpu().numpy(),
        control=control,
        first_off_track_s=float(off_track[0] * dt) if off_track.size else None,
    )
