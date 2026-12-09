import math

import torch
from tensordict import TensorDict, TensorDictBase
from torch import Tensor


class PointMass:
    """Planar point mass with a longitudinal/lateral force ellipse."""

    traction_hessian_lower_bound = 0.0  # Lower bound on Hessian eigenvalues in normalized coordinates.

    def __init__(
        self,
        *,
        mass: float = 800.0,
        max_fx: float = 12_000.0,
        min_fx: float | None = None,
        max_fy: float = 24_000.0,
        dt: float = 0.1,
    ) -> None:
        """Set mass in kg, signed force limits in N, and time step in seconds."""
        for name, value in (("mass", mass), ("max_fx", max_fx), ("max_fy", max_fy), ("dt", dt)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if min_fx is None:
            min_fx = -max_fx
        if not math.isfinite(min_fx) or min_fx >= 0:
            raise ValueError("min_fx must be finite and negative.")
        self.mass = mass
        self.max_fx = max_fx
        self.min_fx = min_fx
        self.max_fy = max_fy
        self.dt = dt

    def _normalize_force(self, force: Tensor) -> tuple[Tensor, Tensor]:
        fx, fy = force.unbind(dim=-1)
        return fx / self._longitudinal_limit(fx), fy / self.max_fy

    def _longitudinal_limit(self, fx: Tensor) -> float | Tensor:
        if self.min_fx == -self.max_fx:
            return self.max_fx
        return torch.where(fx < 0, fx.new_full((), -self.min_fx), self.max_fx)

    def limit_force(self, force: Tensor) -> Tensor:
        """Project a force onto the ellipse by scaling both components together."""
        fx, fy = self._normalize_force(force)
        utilization_sq = self.traction_utilization(fx, fy)
        scale = utilization_sq.clamp_min(1).rsqrt()
        return force * scale[..., None]

    def traction_utilization(self, fx, fy):
        """Evaluate the unit traction bound on normalized Torch or CasADi forces."""
        return fx**2 + fy**2

    def acceleration_envelope(self, angles: Tensor) -> Tensor:
        """Sample the acceleration boundary along normalized force directions."""
        fx, fy = angles.cos(), angles.sin()
        forces = 2 * torch.stack((fx * self._longitudinal_limit(fx), fy * self.max_fy), dim=-1)
        return self.limit_force(forces) / self.mass

    def step(
        self, state: TensorDictBase, force: Tensor, *, dt: float | None = None
    ) -> TensorDict:
        """Advance a batch using local forces ordered forward, left.

        State contains world XY position and velocity and a yaw angle in radians.
        State and force tensors share a floating-point dtype and device.
        The local force is rotated by the current yaw and held in world
        coordinates for the step. The next yaw follows the next velocity.
        The returned local acceleration uses the vehicle frame at step start.
        An explicit duration allows the simulator to split a physics step.
        """
        if dt is None:
            dt = self.dt
        elif not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive.")
        position, velocity, yaw = state["position"], state["velocity"], state["yaw"]
        vector_shape = (*state.batch_size, 2)
        if (
            position.shape != vector_shape
            or velocity.shape != vector_shape
            or force.shape != vector_shape
            or yaw.shape != state.batch_size
        ):
            raise ValueError("Position, velocity, force, and yaw must match the state batch shape.")
        if not position.is_floating_point() or any(
            tensor.dtype != position.dtype or tensor.device != position.device
            for tensor in (velocity, yaw, force)
        ):
            raise ValueError("State and force tensors must share a floating-point dtype and device.")

        applied_force = self.limit_force(force)
        fx, fy = applied_force.unbind(dim=-1)
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        acceleration = torch.stack(
            (cos_yaw * fx - sin_yaw * fy, sin_yaw * fx + cos_yaw * fy), dim=-1
        ) / self.mass
        delta_velocity = acceleration * dt
        next_velocity = velocity + delta_velocity
        moving = (next_velocity != 0).any(dim=-1)
        heading = torch.stack((cos_yaw, sin_yaw), dim=-1)
        direction = torch.where(moving[..., None], next_velocity, heading)
        next_yaw = torch.atan2(direction[..., 1], direction[..., 0])
        return TensorDict(
            {
                "position": position + (velocity + 0.5 * delta_velocity) * dt,
                "velocity": next_velocity,
                "yaw": torch.where(moving, next_yaw, yaw),
                "local_acceleration": applied_force / self.mass,
            },
            batch_size=state.batch_size,
            device=state.device,
        )


class RealisticPointMass(PointMass):
    """Point mass with a rounded L0.5 traction envelope."""

    _smoothing = 0.02  # As a fraction of each axis's force limit.
    # _smoothing = 0.2  # As a fraction of each axis's force limit.
    _root_at_zero = math.sqrt(_smoothing)
    _root_span = (1 + _smoothing**2)**0.25 - _root_at_zero
    # Each normalized component reaches its minimum second derivative at
    # a magnitude of sqrt(6) * smoothing. There are no mixed derivatives.
    traction_hessian_lower_bound = -1 / (_root_span * _smoothing**1.5 * 7**1.75)

    def traction_utilization(self, fx, fy):
        """Round the square-root cusps and keep the pure-axis limits at 1."""
        fx_root = (fx**2 + self._smoothing**2)**0.25 - self._root_at_zero
        fy_root = (fy**2 + self._smoothing**2)**0.25 - self._root_at_zero
        return (fx_root + fy_root) / self._root_span

    def limit_force(self, force: Tensor) -> Tensor:
        """Scale infeasible forces along their ray to the traction boundary."""
        fx, fy = self._normalize_force(force)
        feasible = self.traction_utilization(fx, fy) <= 1
        axis_scale = torch.maximum(fx.abs(), fy.abs()).clamp_min(1).reciprocal()
        fx, fy = fx * axis_scale, fy * axis_scale

        # Utilization increases along each ray, but smoothing removes homogeneity.
        lower, upper = torch.zeros_like(fx), torch.ones_like(fx)
        for _ in range(53 if force.dtype == torch.float64 else 24):
            mid = (lower + upper) / 2
            inside = self.traction_utilization(fx * mid, fy * mid) <= 1
            lower = torch.where(inside, mid, lower)
            upper = torch.where(inside, upper, mid)

        # Recover the slope of the boundary scale for PyTorch autograd. The
        # bisection comparisons alone only identify a feasible scale value.
        if force.requires_grad:
            scale = lower + (upper - lower) / 2
            x, y = fx * scale, fy * scale
            slope = (
                x * fx * (x**2 + self._smoothing**2)**-0.75
                + y * fy * (y**2 + self._smoothing**2)**-0.75
            ) / (2 * self._root_span)
            slope = torch.where(feasible, 1, slope)
            correction = (1 - self.traction_utilization(x, y)) / slope.detach()
            lower = lower + (correction - correction.detach())
        scale = torch.where(feasible, 1, axis_scale * lower)
        return force * scale[..., None]


POINT_MASS_MODELS = {"point_mass": PointMass, "realistic_point_mass": RealisticPointMass}
