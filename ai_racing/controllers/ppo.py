import math
import pickle
from pathlib import Path

import torch
import numpy as np
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule, TensorDictModuleBase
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
_LOOKAHEAD_METERS = powerspace(0.0, 625.0, 26, exponent=2.0)
PPO_FEATURES = 8 + 4 * len(_LOOKAHEAD_METERS)
_PPO_CHECKPOINT_VERSIONS = {"mlp": 4, "gru": 5}


def validate_longitudinal_gain(gain: float) -> None:
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("longitudinal_gain must be finite and positive.")


def map_ppo_action(action: Tensor, longitudinal_gain: float) -> Tensor:
    """Map a sampled action to the normalized command before traction limiting."""
    fx, fy = action.unbind(dim=-1)
    return torch.stack(((fx * longitudinal_gain).clamp(-1, 1), fy), dim=-1)


def ppo_force_scale(force_or_command: Tensor, forward_scale: Tensor, braking_scale: Tensor | None) -> Tensor:
    """Select the physical scale for a signed PPO force or command."""
    if braking_scale is None:
        return forward_scale
    return torch.where(force_or_command[..., :1] < 0, braking_scale, forward_scale)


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
        # Express boundary offsets at the current station in meters.
        scale = torch.where(self.lookahead > 0, self.lookahead, 1.0)
        self.register_buffer("_lookahead_scale", scale[:, None], persistent=False)

    def sample_lookahead(self, station: Tensor) -> Tensor:
        """Return world XY points with axes for distance and boundary, in left-to-right order."""
        return self.track.sample_boundaries(station[..., None] + self.lookahead)

    def forward(
        self, state: TensorDictBase, *, previous_action: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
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
        preview_forward = (preview * forward[..., None, None, :]).sum(dim=-1) / self._lookahead_scale
        # The local widths already describe the lateral offsets at the current station.
        preview_left = (preview[..., 1:, :, :] * left[..., None, None, :]).sum(dim=-1) / self._lookahead_scale[1:]
        if previous_action is None:
            previous_action = state.get("previous_action")
        if previous_action is None:
            previous_action = torch.zeros_like(state["velocity"])
        acceleration = state.get("local_acceleration")
        if acceleration is None:
            acceleration = torch.zeros_like(state["velocity"])
        features = torch.cat(
            (local, preview_forward.flatten(-2), previous_action, preview_left.flatten(-2), acceleration / 30.0),
            dim=-1,
        )
        return features, relative_offset, speed


def ppo_mlp(hidden_size: int, output_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(PPO_FEATURES, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        nn.Linear(hidden_size, output_size),
    )


def read_ppo_checkpoint(path: Path, *, architecture: str | None = None) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(f"Invalid PPO checkpoint at {path}.") from exc
    if isinstance(checkpoint, dict) and checkpoint.get("version") in (1, 2):
        raise ValueError(
            f"PPO checkpoint at {path} uses centerline lookahead. Train a fresh policy for boundary lookahead."
        )
    if isinstance(checkpoint, dict) and checkpoint.get("version") == 3:
        raise ValueError(f"PPO checkpoint at {path} predates previous-command observations. Train a fresh policy.")
    if (
        not isinstance(checkpoint, dict)
        or type(checkpoint.get("hidden_size")) is not int
        or checkpoint["hidden_size"] <= 0
        or not isinstance(checkpoint.get("actor"), dict)
        or not isinstance(checkpoint.get("configuration"), dict)
    ):
        raise ValueError(f"Invalid PPO checkpoint at {path}.")
    saved_architecture = checkpoint.get("architecture", "mlp")
    if not isinstance(saved_architecture, str) or (
        saved_architecture, checkpoint.get("version")
    ) not in _PPO_CHECKPOINT_VERSIONS.items():
        raise ValueError(f"Invalid PPO checkpoint at {path}.")
    if architecture is not None and saved_architecture != architecture:
        raise ValueError(f"PPO checkpoint at {path} uses architecture {saved_architecture!r}, expected {architecture!r}.")
    return checkpoint


def _action_parameters(network: nn.Module, output: nn.Linear, in_key: str) -> TensorDictModule:
    nn.init.orthogonal_(output.weight, gain=0.01)
    nn.init.zeros_(output.bias)
    return TensorDictModule(
        nn.Sequential(network, NormalParamExtractor(scale_mapping="biased_softplus_0.5")),
        in_keys=[in_key], out_keys=["loc", "scale"],
    )


class PPOController(Controller):
    """A bounded stochastic PPO actor with deterministic playback actions."""

    architecture = "mlp"

    def __init__(
        self, track: Track, max_fx: float, max_fy: float, *, min_fx: float | None = None, hidden_size: int = 64,
        configuration: dict | None = None,
    ) -> None:
        self.features = RacingFeatures(track)
        self.force_scale = track.lap_length.new_tensor((max_fx, max_fy))
        self._braking_scale = (
            self.force_scale.new_tensor((-min_fx, max_fy)) if min_fx is not None and min_fx != -max_fx else None
        )
        self.configuration = {"longitudinal_gain": DEFAULT_LONGITUDINAL_GAIN, **(configuration or {})}
        validate_longitudinal_gain(self.longitudinal_gain)
        self.hidden_size = hidden_size
        self.actor = self._make_actor(hidden_size)

    @property
    def longitudinal_gain(self) -> float:
        return self.configuration.get("longitudinal_gain", 1.0)

    def _make_actor(self, hidden_size: int) -> ProbabilisticActor:
        return ProbabilisticActor(
            self._actor_parameters(hidden_size).to(self.force_scale),
            in_keys=["loc", "scale"],
            distribution_class=_TanhNormal,
            return_log_prob=True,
        )

    def _actor_parameters(self, hidden_size: int) -> TensorDictModuleBase:
        network = ppo_mlp(hidden_size, 4)
        return _action_parameters(network, network[-1], "observation")

    def _deterministic_action(self, inputs: TensorDictBase) -> Tensor:
        return self.actor.get_dist(inputs).deterministic_sample

    @torch.no_grad()
    def step(self, observation: TensorDictBase) -> Tensor:
        previous_force = observation.get("previous_force")
        previous_action = (
            previous_force / ppo_force_scale(previous_force, self.force_scale, self._braking_scale)
            if previous_force is not None else None
        )
        features, _, _ = self.features(observation, previous_action=previous_action)
        inputs = TensorDict({"observation": features}, observation.batch_size, device=features.device)
        action = self._deterministic_action(inputs)
        command = map_ppo_action(action, self.longitudinal_gain)
        return command * ppo_force_scale(command, self.force_scale, self._braking_scale)

    def save(self, path: Path, *, training: dict | None = None) -> None:
        checkpoint = {
            "version": _PPO_CHECKPOINT_VERSIONS[self.architecture],
            "architecture": self.architecture,
            "hidden_size": self.hidden_size,
            "actor": self.actor.state_dict(),
            "configuration": self.configuration,
        }
        if training is not None:
            checkpoint["training"] = training
        torch.save(checkpoint, path)

    def restore(self, checkpoint: dict, *, configuration: dict | None = None) -> None:
        if checkpoint.get("architecture", "mlp") != self.architecture:
            raise ValueError(f"Expected a PPO checkpoint with architecture {self.architecture!r}.")
        if checkpoint.get("version") != _PPO_CHECKPOINT_VERSIONS[self.architecture]:
            raise ValueError("Incompatible PPO checkpoint version. Train a fresh policy for the current observations.")
        configuration = checkpoint["configuration"] if configuration is None else configuration
        validate_longitudinal_gain(configuration.get("longitudinal_gain", 1.0))
        hidden_size = checkpoint["hidden_size"]
        if hidden_size != self.hidden_size:
            self.actor = self._make_actor(hidden_size)
            self.hidden_size = hidden_size
        self.actor.load_state_dict(checkpoint["actor"])
        self.configuration = dict(configuration)
        self.reset()

    def load(self, path: Path) -> None:
        self.restore(read_ppo_checkpoint(path, architecture=self.architecture))
