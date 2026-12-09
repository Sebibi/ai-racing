import math
import pickle
from pathlib import Path

import torch
import numpy as np
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torch.distributions import Independent, Normal, TransformedDistribution
from torchrl.modules import NormalParamExtractor, ProbabilisticActor
from torchrl.modules.distributions.continuous import SafeTanhTransform

from ai_racing.tracks import Track

from .base import Controller

def powerspace(start, stop, num, exponent=1.0):
    t = np.linspace(0, 1, num)
    return start + (stop - start) * t**exponent

PPO_RUNS = Path(__file__).resolve().parents[2] / "runs" / "training" / "ppo"
LATEST_PPO_CHECKPOINT = PPO_RUNS / "latest.pt"
DEFAULT_LONGITUDINAL_GAIN = 1.15

# _LOOKAHEAD_METERS = (2.0, 5.0, 10.0, 15.0, 25.0, 50.0, 100.0, 200.0, 400.0)
_LOOKAHEAD_METERS = powerspace(0.0, 400.0, 20, exponent=2.0)
PPO_FEATURES = 8 + 4 * len(_LOOKAHEAD_METERS)
_PPO_CHECKPOINT_VERSION = 3


def validate_longitudinal_gain(gain: float) -> None:
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("longitudinal_gain must be finite and positive.")


def map_ppo_action(action: Tensor, longitudinal_gain: float) -> Tensor:
    """Map a sampled action to the normalized command before traction limiting."""
    fx, fy = action.unbind(dim=-1)
    return torch.stack(((fx * longitudinal_gain).clamp(-1, 1), fy), dim=-1)


class _TanhNormal(TransformedDistribution):
    """Fixed unit bounds avoid per-call bound checks on the rollout device."""

    def __init__(self, loc: Tensor, scale: Tensor) -> None:
        base = Independent(Normal(loc, scale, validate_args=False), 1, validate_args=False)
        super().__init__(base, SafeTanhTransform(), validate_args=False)

    @property
    def deterministic_sample(self) -> Tensor:
        return self.transforms[0](self.base_dist.mean)


class RacingFeatures(nn.Module):
    """Track-relative inputs shared by PPO collection and playback."""

    def __init__(self, track: Track) -> None:
        super().__init__()
        self.track = track
        self.register_buffer("lookahead", track.lap_length.new_tensor(_LOOKAHEAD_METERS))

    def sample_lookahead(self, station: Tensor) -> Tensor:
        """Return world XY points with axes for distance and boundary, in left-to-right order."""
        return self.track.sample_boundaries(station[..., None] + self.lookahead)

    def forward(self, state: TensorDictBase) -> tuple[Tensor, Tensor, Tensor]:
        station = state["station"]
        center, left_edge, right_edge = self.track.sample(station)
        tangent = self.track.sample_center(station, derivative=1)
        forward = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        left = torch.stack((-forward[..., 1], forward[..., 0]), dim=-1)
        left_width = ((left_edge - center) * left).sum(dim=-1).clamp_min(0.01)
        right_width = ((center - right_edge) * left).sum(dim=-1).clamp_min(0.01)
        offset = ((state["position"] - center) * left).sum(dim=-1)
        relative_offset = offset / torch.where(offset >= 0, left_width, right_width)
        heading = state["yaw"] - torch.atan2(forward[..., 1], forward[..., 0])
        speed = state["velocity"].norm(dim=-1)
        local = torch.stack(
            (speed / 50.0, relative_offset, heading.cos(), heading.sin(),
             left_width / 10.0, right_width / 10.0),
            dim=-1,
        )
        preview = self.sample_lookahead(station) - center[..., None, None, :]
        preview_forward = (preview * forward[..., None, None, :]).sum(dim=-1) / self.lookahead[:, None]
        preview_left = (preview * left[..., None, None, :]).sum(dim=-1) / self.lookahead[:, None]
        acceleration = state.get("local_acceleration")
        if acceleration is None:
            acceleration = torch.zeros_like(state["velocity"])
        features = torch.cat(
            (local, preview_forward.flatten(-2), preview_left.flatten(-2), acceleration / 30.0), dim=-1,
        )
        return features, relative_offset, speed


def ppo_mlp(hidden_size: int, output_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(PPO_FEATURES, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, output_size),
    )


def read_ppo_checkpoint(path: Path) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(f"Invalid PPO checkpoint at {path}.") from exc
    if isinstance(checkpoint, dict) and checkpoint.get("version") in (1, 2):
        raise ValueError(
            f"PPO checkpoint at {path} uses centerline lookahead. Train a fresh policy for boundary lookahead."
        )
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("version") != _PPO_CHECKPOINT_VERSION
        or type(checkpoint.get("hidden_size")) is not int
        or checkpoint["hidden_size"] <= 0
        or not isinstance(checkpoint.get("actor"), dict)
        or not isinstance(checkpoint.get("configuration"), dict)
    ):
        raise ValueError(f"Invalid PPO checkpoint at {path}.")
    return checkpoint


class PPOController(Controller):
    """A bounded stochastic PPO actor with deterministic playback actions."""

    def __init__(
        self, track: Track, max_fx: float, max_fy: float, *, hidden_size: int = 64,
        configuration: dict | None = None,
    ) -> None:
        self.features = RacingFeatures(track)
        self.force_scale = track.lap_length.new_tensor((max_fx, max_fy))
        self.configuration = {"longitudinal_gain": DEFAULT_LONGITUDINAL_GAIN, **(configuration or {})}
        validate_longitudinal_gain(self.longitudinal_gain)
        self.hidden_size = hidden_size
        self.actor = self._make_actor(hidden_size)

    @property
    def longitudinal_gain(self) -> float:
        return self.configuration.get("longitudinal_gain", 1.0)

    def _make_actor(self, hidden_size: int) -> ProbabilisticActor:
        network = ppo_mlp(hidden_size, 4)
        nn.init.orthogonal_(network[-1].weight, gain=0.01)
        nn.init.zeros_(network[-1].bias)
        parameters = nn.Sequential(network, NormalParamExtractor(scale_mapping="biased_softplus_0.5"))
        return ProbabilisticActor(
            TensorDictModule(
                parameters.to(self.force_scale),
                in_keys=["observation"], out_keys=["loc", "scale"],
            ),
            in_keys=["loc", "scale"],
            distribution_class=_TanhNormal,
            return_log_prob=True,
        )

    @torch.no_grad()
    def step(self, observation: TensorDictBase) -> Tensor:
        features, _, _ = self.features(observation)
        inputs = TensorDict({"observation": features}, observation.batch_size, device=features.device)
        action = self.actor.get_dist(inputs).deterministic_sample
        return map_ppo_action(action, self.longitudinal_gain) * self.force_scale

    def save(self, path: Path, *, training: dict | None = None) -> None:
        checkpoint = {
            "version": _PPO_CHECKPOINT_VERSION,
            "hidden_size": self.hidden_size,
            "actor": self.actor.state_dict(),
            "configuration": self.configuration,
        }
        if training is not None:
            checkpoint["training"] = training
        torch.save(checkpoint, path)

    def restore(self, checkpoint: dict, *, configuration: dict | None = None) -> None:
        if checkpoint.get("version") != _PPO_CHECKPOINT_VERSION:
            raise ValueError("Incompatible PPO checkpoint version. Train a fresh policy for boundary lookahead.")
        configuration = checkpoint["configuration"] if configuration is None else configuration
        validate_longitudinal_gain(configuration.get("longitudinal_gain", 1.0))
        hidden_size = checkpoint["hidden_size"]
        if hidden_size != self.hidden_size:
            self.actor = self._make_actor(hidden_size)
            self.hidden_size = hidden_size
        self.actor.load_state_dict(checkpoint["actor"])
        self.configuration = dict(configuration)

    def load(self, path: Path) -> None:
        self.restore(read_ppo_checkpoint(path))
