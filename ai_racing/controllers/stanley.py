import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tensordict import TensorDictBase
from torch import Tensor

from .base import Controller


@dataclass
class StanleyController(Controller):
    """Stanley-style tracking with curvature feedforward and speed feedback."""

    mass: float
    wheelbase: float = 3.4
    cross_track_gain: float = 1.5
    speed_gain: float = 20.0
    soft_speed: float = 2.5

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

    def step(self, observation: TensorDictBase) -> Tensor:
        reference = observation["reference"]
        speed = torch.linalg.vector_norm(observation["velocity"], dim=-1)
        ref_yaw = reference["yaw"]
        left = torch.stack((-torch.sin(ref_yaw), torch.cos(ref_yaw)), dim=-1)
        cross_track = ((observation["position"] - reference["position"]) * left).sum(dim=-1)
        yaw_error = ref_yaw - observation["yaw"]
        heading_error = torch.atan2(torch.sin(yaw_error), torch.cos(yaw_error))
        cross_track_correction = torch.atan2(
            -self.cross_track_gain * cross_track, speed + self.soft_speed
        )
        steering_correction = (heading_error + cross_track_correction).clamp(-0.5, 0.5)
        commanded_curvature = reference["curvature"] + steering_correction.tan() / self.wheelbase
        ax = reference.get("longitudinal_acceleration", 0.0)
        fx = self.mass * (ax + self.speed_gain * (reference["speed"] - speed))
        fy = self.mass * speed.square() * commanded_curvature
        return torch.stack((fx, fy), dim=-1)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    def load(self, path: Path) -> None:
        loaded = type(self)(**json.loads(path.read_text(encoding="utf-8")))
        self.__dict__.update(vars(loaded))
