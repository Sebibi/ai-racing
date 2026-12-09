import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from tensordict import TensorDictBase
from torch import Tensor

from .base import Controller


@dataclass
class StanleyController(Controller):
    """Stanley tracking with scalar parameters or tensors broadcastable to the vehicle batch."""

    mass: float
    wheelbase: float | Tensor = 5.774247728149583
    cross_track_gain: float | Tensor = 1.218046074634458
    speed_gain: float | Tensor = 6.738446964319992
    soft_speed: float | Tensor = 6.010922777662757
    # wheelbase: float | Tensor = 7.000745862722461
    # cross_track_gain: float | Tensor = 5.738419779897185
    # speed_gain: float | Tensor = 7.483697199042691
    # soft_speed: float | Tensor = 6.997791438924471

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                valid = (
                    field.name != "mass" and value.is_floating_point() and value.numel() > 0
                    and bool((value.isfinite() & (value > 0)).all())
                )
            else:
                valid = math.isfinite(value) and value > 0
            if not valid:
                raise ValueError(f"{field.name} must be finite and positive.")

    def step(self, observation: TensorDictBase) -> Tensor:
        reference = observation["reference"]
        speed = torch.linalg.vector_norm(observation["velocity"], dim=-1)
        wheelbase, cross_track_gain, speed_gain, soft_speed = (
            value.to(speed) if isinstance(value, Tensor) else value
            for value in (self.wheelbase, self.cross_track_gain, self.speed_gain, self.soft_speed)
        )
        ref_yaw = reference["yaw"]
        left = torch.stack((-torch.sin(ref_yaw), torch.cos(ref_yaw)), dim=-1)
        cross_track = ((observation["position"] - reference["position"]) * left).sum(dim=-1)
        yaw_error = ref_yaw - observation["yaw"]
        heading_error = torch.atan2(torch.sin(yaw_error), torch.cos(yaw_error))
        cross_track_correction = torch.atan2(-cross_track_gain * cross_track, speed + soft_speed)
        steering_correction = (heading_error + cross_track_correction).clamp(-0.5, 0.5)
        commanded_curvature = reference["curvature"] + steering_correction.tan() / wheelbase
        ax = reference.get("longitudinal_acceleration", 0.0)
        fx = self.mass * (ax + speed_gain * (reference["speed"] - speed))
        fy = self.mass * speed.square() * commanded_curvature
        return torch.stack((fx, fy), dim=-1)

    def save(self, path: Path) -> None:
        params = {field.name: getattr(self, field.name) for field in fields(self)}
        if any(isinstance(value, Tensor) for value in params.values()):
            raise ValueError("Save one Stanley parameter set per checkpoint.")
        path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")

    def load(self, path: Path) -> None:
        loaded = type(self)(**json.loads(path.read_text(encoding="utf-8")))
        self.__dict__.update(vars(loaded))
