from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np
import torch
from numpy.typing import NDArray
from tensordict import TensorDictBase
from tqdm import tqdm

from .centerline import CenterlineSimulation


@dataclass(frozen=True)
class ControlTrace:
    """Observations at actual control ticks, including ticks between physics samples."""

    time: NDArray
    observations: TensorDictBase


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
        min_target = float(np.min(self.target_speed))
        max_target = float(np.max(self.target_speed))
        return {
            "duration_s": float(self.time[-1]),
            "reference_lap_length_m": self.lap_length,
            "progress_m": float(self.progress[-1]),
            "completed_laps": len(crossings),
            "lap_times_s": np.diff(crossings, prepend=0.0).tolist(),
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


@torch.no_grad()
def record_rollout(simulation: CenterlineSimulation, seconds: float, *, record_controls: bool = False) -> Rollout:
    """Record one vehicle without transferring data during integration."""
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Rollout duration must be finite and positive.")
    reference = simulation.reference
    length = reference.path.lap_length
    dt = simulation.vehicle.dt
    steps = ceil(seconds / dt)
    state = simulation.reset(length.new_zeros(()))
    history = [state]
    control_times = []
    observations = []

    def record_control(offset: float, observation: TensorDictBase) -> None:
        control_times.append(step * dt + offset)
        observations.append(observation)

    for step in tqdm(range(steps), colour="green", desc="Rollout", unit="step", ncols=80):
        state = simulation.step(state, on_control=record_control if record_controls else None)
        history.append(state)

    position, velocity, station, yaw = (
        torch.stack([state[key] for state in history])
        for key in ("position", "velocity", "station", "yaw")
    )
    desired = reference.sample(station)
    reference_yaw = desired["yaw"]
    left = torch.stack((-reference_yaw.sin(), reference_yaw.cos()), dim=-1)
    offset = ((position - desired["position"]) * left).sum(dim=-1)
    speed = velocity.norm(dim=-1)
    target_speed = desired["speed"]
    ax_world, ay_world = (velocity.diff(dim=0) / dt).unbind(dim=-1)
    cos_yaw, sin_yaw = yaw[:-1].cos(), yaw[:-1].sin()
    acceleration = torch.stack(
        (cos_yaw * ax_world + sin_yaw * ay_world, -sin_yaw * ax_world + cos_yaw * ay_world),
        dim=-1,
    )
    signals = (position, speed, station, offset, target_speed, yaw, acceleration)
    if not all(torch.isfinite(tensor).all() for tensor in signals):
        raise ValueError("Rollout produced non-finite telemetry.")
    return Rollout(
        time=np.arange(steps + 1) * dt,
        position=position.cpu().numpy(),
        speed=speed.cpu().numpy(),
        progress=station.cpu().numpy(),
        cross_track_error=offset.cpu().numpy(),
        target_speed=reference.speed if reference.speed is not None else target_speed.cpu().numpy(),
        lap_length=length.item(),
        yaw=yaw.cpu().numpy(),
        acceleration=acceleration.cpu().numpy(),
        control=ControlTrace(np.asarray(control_times), torch.stack(observations).cpu()) if record_controls else None,
    )
