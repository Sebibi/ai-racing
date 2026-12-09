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
    """Point mass with a radially scalable, rounded Lp traction envelope."""

    def __init__(
        self, *, p: float = 0.5, smoothing: float | None = 0.1, **kwargs
    ) -> None:
        """Set the exponent and smoothing relative to the normalized force magnitude.

        Powers below 2 require positive smoothing for finite derivatives on
        the axes. Smoothing defaults to 0.02 for p < 2 and zero otherwise.
        """
        super().__init__(**kwargs)
        if not math.isfinite(p) or p <= 0:
            raise ValueError("p must be finite and positive.")
        if smoothing is None:
            smoothing = 0.02 if p < 2 else 0.0
        if not math.isfinite(smoothing) or smoothing < 0:
            raise ValueError("smoothing must be finite and nonnegative.")
        if p < 2 and smoothing == 0:
            raise ValueError("smoothing must be positive when p is below 2.")

        self._p = p
        q = self._half_power = p / 2
        self._smoothing_sq = smoothing**2 if p != 2 else 0.0
        axis_power = self._smoothing_sq**q
        self._power_limit = (1 + self._smoothing_sq)**q + axis_power
        if self._smoothing_sq and p < 4:
            # Both squared components are at least smoothing² on the boundary.
            self._power_at_zero = axis_power * (1 - q + q * (q - 1) / 2)
            self._power_span = self._power_limit - 2 * self._power_at_zero
            if p < 1:
                # The minimum curvature of each continued power occurs at
                # the cutoff. The two quadratic forms sum to (1 + 2s²)I.
                self.traction_hessian_lower_bound = (
                    p * (p - 1) * (axis_power / self._smoothing_sq)
                    * (1 + 2 * self._smoothing_sq) / self._power_span
                )

    def _squared_components(self, fx, fy):
        fx_sq, fy_sq = fx**2, fy**2
        rounding = self._smoothing_sq * (fx_sq + fy_sq)
        return fx_sq + rounding, fy_sq + rounding

    def _continued_power(self, squared):
        """Use a quadratic Taylor continuation below the boundary's minimum."""
        distance = squared - self._smoothing_sq
        # Write max(squared, smoothing²) with operators shared by Torch and CasADi.
        base = self._smoothing_sq + (distance + abs(distance)) / 2
        offset = (squared - base) / base
        q = self._half_power
        return base**q * (1 + q * offset * (1 + (q - 1) * offset / 2))

    def traction_utilization(self, fx, fy):
        """Evaluate the unit traction bound with finite second derivatives."""
        if self._p == 2:
            return super().traction_utilization(fx, fy)
        if not self._smoothing_sq:
            return abs(fx)**self._p + abs(fy)**self._p

        x, y = self._squared_components(fx, fy)
        if self._p < 4:
            total = self._continued_power(x) + self._continued_power(y)
            return (total - 2 * self._power_at_zero) / self._power_span
        return (x**self._half_power + y**self._half_power) / self._power_limit

    def limit_force(self, force: Tensor) -> Tensor:
        """Clip along the force direction using the radius in normalized coordinates."""
        if self._p == 2:
            return super().limit_force(force)
        fx, fy = self._normalize_force(force)
        axis_scale = torch.maximum(fx.abs(), fy.abs()).clamp_min(1)
        fx, fy = fx / axis_scale, fy / axis_scale
        if self._smoothing_sq:
            x, y = self._squared_components(fx, fy)
            # Flooring these terms only affects interior forces. It keeps
            # gradients finite at zero without changing the projection.
            x = x.clamp_min(self._smoothing_sq).pow(self._half_power)
            y = y.clamp_min(self._smoothing_sq).pow(self._half_power)
            radius_power = (x + y) / self._power_limit
        else:
            radius_power = self.traction_utilization(fx, fy)
        scale = radius_power.clamp_min(1).pow(-1 / self._p) / axis_scale
        return force * scale[..., None]


POINT_MASS_MODELS = {"point_mass": PointMass, "realistic_point_mass": RealisticPointMass}
