import math

import torch
from tensordict import TensorDict, TensorDictBase
from torch import Tensor

from ai_racing.controllers import Controller
from ai_racing.tracks import RacingLine, Track

from .point_mass import PointMass


class CenterlineReference:
    """Spatial reference trajectory at a constant target speed."""

    def __init__(
        self, track: Track, speed: float, *, racing_line: RacingLine | None = None
    ) -> None:
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Reference speed must be finite and positive.")
        self.track = track
        self.path = track if racing_line is None else racing_line
        self.speed = speed

    def sample(self, station: Tensor) -> TensorDict:
        """Return position, yaw, curvature, speed, and yaw rate at each station."""
        position = self.path.sample_center(station)
        tangent = self.path.sample_center(station, derivative=1)
        second = self.path.sample_center(station, derivative=2)
        dx, dy = tangent.unbind(dim=-1)
        ddx, ddy = second.unbind(dim=-1)
        tangent_norm = torch.linalg.vector_norm(tangent, dim=-1)
        curvature = (dx * ddy - dy * ddx) / tangent_norm.clamp_min(1e-6).pow(3)
        speed = torch.full_like(curvature, self.speed)
        return TensorDict(
            {
                "position": position,
                "yaw": torch.atan2(dy, dx),
                "curvature": curvature,
                "speed": speed,
                "yaw_rate": speed * curvature,
            },
            batch_size=position.shape[:-1],
            device=position.device,
        )

    def project(self, position: Tensor, station: Tensor) -> Tensor:
        """Refine a nearby station hint while preserving unwrapped lap progress."""
        # Locally minimize squared distance using the centerline tangent.
        for _ in range(2):
            center = self.path.sample_center(station)
            tangent = self.path.sample_center(station, derivative=1)
            residual = position - center
            step = (residual * tangent).sum(dim=-1) / tangent.square().sum(dim=-1).clamp_min(1e-6)
            station = station + step
        return station


class CenterlineSimulation:
    """Run independent vehicles that share a model, controller, and reference."""

    def __init__(
        self, vehicle: PointMass, controller: Controller, reference: CenterlineReference
    ) -> None:
        self.vehicle = vehicle
        self.controller = controller
        self.reference = reference

    def reset(self, station: Tensor) -> TensorDict:
        """Initialize each vehicle on the reference line at reference speed."""
        reference = self.reference.sample(station)
        yaw = reference["yaw"]
        heading = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
        self.controller.reset()
        return TensorDict(
            {
                "position": reference["position"],
                "yaw": yaw,
                "velocity": reference["speed"][..., None] * heading,
                "station": station.to(yaw),
            },
            batch_size=reference.batch_size,
            device=reference.device,
        )

    def step(self, state: TensorDictBase) -> TensorDict:
        """Advance one time step, including the reference query for each vehicle."""
        reference = self.reference.sample(state["station"])
        observation = state.clone(recurse=False).set("reference", reference)
        force = self.controller.step(observation)
        next_state = self.vehicle.step(state, force)
        station = self.reference.project(next_state["position"], state["station"])
        return next_state.set("station", station)
