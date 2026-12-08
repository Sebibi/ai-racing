from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np
import torch
from numpy.typing import NDArray

from .centerline import CenterlineSimulation


@dataclass(frozen=True)
class Rollout:
    """Telemetry for one vehicle, including the initial sample at time zero."""

    time: NDArray
    position: NDArray
    speed: NDArray
    progress: NDArray
    cross_track_error: NDArray
    target_speed: float
    lap_length: float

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
        return {
            "duration_s": float(self.time[-1]),
            "reference_lap_length_m": self.lap_length,
            "progress_m": float(self.progress[-1]),
            "completed_laps": len(crossings),
            "lap_times_s": np.diff(crossings, prepend=0.0).tolist(),
            "target_speed_mps": self.target_speed,
            "mean_speed_mps": float(self.speed.mean()),
            "max_speed_mps": float(self.speed.max()),
            "rms_speed_error_mps": float(np.sqrt(np.mean(speed_error**2))),
            "max_speed_error_mps": float(np.abs(speed_error).max()),
            "rms_cross_track_error_m": float(np.sqrt(np.mean(self.cross_track_error**2))),
            "max_cross_track_error_m": float(np.abs(self.cross_track_error).max()),
        }


@torch.no_grad()
def record_rollout(simulation: CenterlineSimulation, seconds: float) -> Rollout:
    """Record one vehicle without transferring data during integration."""
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Rollout duration must be finite and positive.")
    reference = simulation.reference
    length = reference.path.lap_length
    dt = simulation.vehicle.dt
    steps = ceil(seconds / dt)
    state = simulation.reset(length.new_zeros(()))
    history = [state]
    for _ in range(steps):
        state = simulation.step(state)
        history.append(state)

    position, velocity, station = (
        torch.stack([state[key] for state in history])
        for key in ("position", "velocity", "station")
    )
    desired = reference.sample(station)
    yaw = desired["yaw"]
    left = torch.stack((-yaw.sin(), yaw.cos()), dim=-1)
    offset = ((position - desired["position"]) * left).sum(dim=-1)
    speed = velocity.norm(dim=-1)
    if not all(torch.isfinite(tensor).all() for tensor in (position, speed, station, offset)):
        raise ValueError("Rollout produced non-finite telemetry.")
    return Rollout(
        np.arange(steps + 1) * dt,
        position.cpu().numpy(),
        speed.cpu().numpy(),
        station.cpu().numpy(),
        offset.cpu().numpy(),
        reference.speed,
        length.item(),
    )
