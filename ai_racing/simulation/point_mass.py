import math

import torch
from tensordict import TensorDict, TensorDictBase
from torch import Tensor


class PointMass:
    """Planar point mass with a longitudinal/lateral force ellipse."""

    def __init__(
        self,
        *,
        mass: float = 800.0,
        max_fx: float = 12_000.0,
        max_fy: float = 24_000.0,
        dt: float = 0.02,
    ) -> None:
        """Set mass in kg, force limits in N, and time step in seconds."""
        for name, value in (("mass", mass), ("max_fx", max_fx), ("max_fy", max_fy), ("dt", dt)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        self.mass = mass
        self.max_fx = max_fx
        self.max_fy = max_fy
        self.dt = dt

    def limit_force(self, force: Tensor) -> Tensor:
        """Project a force onto the ellipse by scaling both components together."""
        fx, fy = force.unbind(dim=-1)
        utilization_sq = (fx / self.max_fx).square() + (fy / self.max_fy).square()
        scale = utilization_sq.clamp_min(1).rsqrt()
        return force * scale[..., None]

    def step(self, state: TensorDictBase, force: Tensor) -> TensorDict:
        """Advance a batch using local forces ordered forward, left.

        State contains world XY position and velocity and a yaw angle in radians.
        State and force tensors share a floating-point dtype and device.
        The local force is rotated by the current yaw and held in world
        coordinates for the step. The next yaw follows the next velocity.
        """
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

        fx, fy = self.limit_force(force).unbind(dim=-1)
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        acceleration = torch.stack(
            (cos_yaw * fx - sin_yaw * fy, sin_yaw * fx + cos_yaw * fy), dim=-1
        ) / self.mass
        delta_velocity = acceleration * self.dt
        next_velocity = velocity + delta_velocity
        moving = (next_velocity != 0).any(dim=-1)
        heading = torch.stack((cos_yaw, sin_yaw), dim=-1)
        direction = torch.where(moving[..., None], next_velocity, heading)
        next_yaw = torch.atan2(direction[..., 1], direction[..., 0])
        return TensorDict(
            {
                "position": position + (velocity + 0.5 * delta_velocity) * self.dt,
                "velocity": next_velocity,
                "yaw": torch.where(moving, next_yaw, yaw),
            },
            batch_size=state.batch_size,
            device=state.device,
        )
