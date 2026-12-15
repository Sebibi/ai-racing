import math
from collections.abc import Callable, Iterator
from fractions import Fraction

import torch
from scipy.spatial import cKDTree
from tensordict import TensorDict, TensorDictBase
from torch import Tensor

from ai_racing.controllers import Controller
from ai_racing.tracks import RacingLine, Track

from .point_mass import PointMass


def period_ticks(outer_dt: float, inner_dt: float) -> tuple[int, int]:
    # An integer clock keeps coincident ticks aligned over long rollouts.
    ratio = Fraction(str(outer_dt)) / Fraction(str(inner_dt))
    return ratio.numerator, ratio.denominator


def split_ticks(remaining: int, period: int, phase: int) -> Iterator[tuple[int, int]]:
    while remaining:
        ticks = min(remaining, period - phase)
        yield ticks, phase
        remaining -= ticks
        phase = (phase + ticks) % period


def nearest_station_hint(path: Track | RacingLine, position: Tensor) -> Tensor:
    """Seed a local projection from nearby spline samples outside the dynamics loop."""
    length = path.lap_length
    grid = torch.arange(0, length.item(), 2, device=length.device, dtype=length.dtype)
    stations = torch.cat((path.knot_stations[:-1], grid))
    tree = cKDTree(path.sample_center(stations).detach().cpu().numpy())
    _, indices = tree.query(position.detach().cpu().numpy())
    return stations[torch.as_tensor(indices, device=length.device)]


def project_station(path: Track | RacingLine, position: Tensor, station: Tensor) -> Tensor:
    """Refine a nearby station hint while preserving unwrapped lap progress."""
    for _ in range(2):
        center = path.sample_center(station)
        tangent = path.sample_center(station, derivative=1)
        residual = position - center
        step = (residual * tangent).sum(dim=-1) / tangent.square().sum(dim=-1).clamp_min(1e-6)
        station = station + step
    return station


class CenterlineReference:
    """Spatial reference with a constant target speed or a saved speed profile."""

    def __init__(
        self, track: Track, speed: float | None, *, racing_line: RacingLine | None = None
    ) -> None:
        if speed is None:
            if racing_line is None or not racing_line.has_speed_profile:
                raise ValueError("A constant speed or a racing line with a speed profile is required.")
        elif not math.isfinite(speed) or speed <= 0:
            raise ValueError("Reference speed must be finite and positive.")
        self.track = track
        self.path = track if racing_line is None else racing_line
        self.speed = speed

    @property
    def nominal_lap_time(self) -> float:
        if self.speed is None:
            return self.path.profile_lap_time().item()
        return self.path.lap_length.item() / self.speed

    def sample(self, station: Tensor) -> TensorDict:
        """Return position, yaw, curvature, speed, yaw rate, and acceleration."""
        position = self.path.sample_center(station)
        tangent = self.path.sample_center(station, derivative=1)
        second = self.path.sample_center(station, derivative=2)
        dx, dy = tangent.unbind(dim=-1)
        ddx, ddy = second.unbind(dim=-1)
        tangent_norm = torch.linalg.vector_norm(tangent, dim=-1)
        curvature = (dx * ddy - dy * ddx) / tangent_norm.clamp_min(1e-6).pow(3)
        if self.speed is None:
            speed, speed_rate = self.path.sample_speed(station)
            ax = speed * speed_rate / tangent_norm.clamp_min(1e-6)
        else:
            speed = torch.full_like(curvature, self.speed)
            ax = torch.zeros_like(speed)
        return TensorDict(
            {
                "position": position,
                "yaw": torch.atan2(dy, dx),
                "curvature": curvature,
                "speed": speed,
                "yaw_rate": speed * curvature,
                "longitudinal_acceleration": ax,
            },
            batch_size=position.shape[:-1],
            device=position.device,
        )

    def project(self, position: Tensor, station: Tensor) -> Tensor:
        """Refine a nearby station hint while preserving unwrapped lap progress."""
        return project_station(self.path, position, station)

    def initial_state(self, station: Tensor, *, start_speed: float | None = None) -> TensorDict:
        reference = self.sample(station)
        yaw = reference["yaw"]
        heading = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        speed = reference["speed"][..., None] if start_speed is None else start_speed
        return TensorDict(
            {
                "position": reference["position"],
                "yaw": yaw,
                "velocity": speed * heading,
                "local_acceleration": torch.zeros_like(heading),
                "station": station.to(yaw),
            },
            batch_size=reference.batch_size,
            device=reference.device,
        )

    def advance(
        self, vehicle: PointMass, state: TensorDictBase, force: Tensor, *, dt: float | None = None
    ) -> TensorDict:
        next_state = vehicle.step(state, force, dt=dt)
        station = self.project(next_state["position"], state["station"])
        return next_state.set("station", station)


class CenterlineSimulation:
    """Run independent vehicles that share a model, controller, and reference."""

    DEFAULT_CONTROLLER_DT = 0.1

    def __init__(
        self,
        vehicle: PointMass,
        controller: Controller,
        reference: CenterlineReference,
        *,
        controller_dt: float = DEFAULT_CONTROLLER_DT,
        start_speed: float | None = None,
    ) -> None:
        if not math.isfinite(controller_dt) or controller_dt <= 0:
            raise ValueError("controller_dt must be finite and positive.")
        if start_speed is not None and (not math.isfinite(start_speed) or start_speed < 0):
            raise ValueError("Starting speed must be finite and nonnegative.")
        self.vehicle = vehicle
        self.controller = controller
        self.reference = reference
        self.controller_dt = controller_dt
        self.start_speed = start_speed
        self._physics_ticks, self._control_ticks = period_ticks(vehicle.dt, controller_dt)

    def reset(self, station: Tensor) -> TensorDict:
        """Initialize each vehicle at the configured starting speed or the local reference speed."""
        state = self.reference.initial_state(station, start_speed=self.start_speed)
        self.controller.reset()
        return state

    def step(
        self, state: TensorDictBase, *, on_control: Callable[[float, TensorDictBase], None] | None = None,
    ) -> TensorDict:
        """Advance one physics period and report observations and requested forces at control ticks."""
        force = state.get("_held_force")
        if self._physics_ticks == self._control_ticks:
            force = self._control(state, on_control, 0.0, previous_force=force)
            return self.reference.advance(self.vehicle, state, force).set("_held_force", force)

        phase = state.get_non_tensor("_control_phase", 0)
        elapsed_ticks = 0
        for ticks, segment_phase in split_ticks(self._physics_ticks, self._control_ticks, phase):
            if segment_phase == 0:
                offset = self.vehicle.dt * (elapsed_ticks / self._physics_ticks)
                force = self._control(state, on_control, offset, previous_force=force)
            assert force is not None
            dt = self.vehicle.dt * (ticks / self._physics_ticks)
            state = self.reference.advance(self.vehicle, state, force, dt=dt)
            elapsed_ticks += ticks

        phase = (phase + self._physics_ticks) % self._control_ticks
        return state.set("_held_force", force).set_non_tensor("_control_phase", phase)

    def _control(
        self, state: TensorDictBase, on_control: Callable[[float, TensorDictBase], None] | None, offset: float,
        *, previous_force: Tensor | None,
    ) -> Tensor:
        reference = self.reference.sample(state["station"])
        if previous_force is None:
            previous_force = torch.zeros_like(state["position"])
        observation = state.exclude("_held_force", "_control_phase").set("reference", reference)
        observation.set("previous_force", previous_force)
        force = self.controller.step(observation)
        if on_control is not None:
            on_control(offset, observation.set("requested_force", force))
        return force
