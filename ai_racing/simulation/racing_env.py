import math
from collections.abc import Sequence

import torch
from tensordict import TensorDict, TensorDictBase
from torch import Tensor
from torchrl.data import Bounded, Categorical, Composite, Unbounded
from torchrl.envs import EnvBase

from ai_racing.controllers.ppo import (
    DEFAULT_LONGITUDINAL_GAIN,
    PPO_FEATURES,
    RacingFeatures,
    map_ppo_action,
    ppo_force_scale,
    validate_longitudinal_gain,
)
from ai_racing.tracks import Track

from .centerline import CenterlineReference, period_ticks, split_ticks
from .point_mass import PointMass


class RacingEnv(EnvBase):
    """Simulate independent cars as one device-local batch for TorchRL."""

    DEFAULT_COMMAND_SMOOTHING = 0.05
    DEFAULT_EPISODE_SECONDS = (270.0, 330.0)
    RESET_SPEED_REDUCTION = 0.0  # m/s

    def __init__(
        self, track: Track, vehicle: PointMass, *, num_envs: int, controller_dt: float,
        start_speed: float, episode_seconds: float | Sequence[float], command_smoothing: float = DEFAULT_COMMAND_SMOOTHING,
        reset_samples: Tensor | None = None, reset_speed_reduction: float = RESET_SPEED_REDUCTION,
        longitudinal_gain: float = DEFAULT_LONGITUDINAL_GAIN,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive.")
        if not math.isfinite(controller_dt) or controller_dt <= 0:
            raise ValueError("controller_dt must be finite and positive.")
        if isinstance(episode_seconds, Sequence):
            if len(episode_seconds) != 2:
                raise ValueError("episode_seconds requires a fixed duration or two bounds.")
            minimum, maximum = episode_seconds
        else:
            minimum = maximum = episode_seconds
        if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 < minimum <= maximum):
            raise ValueError("episode_seconds must have finite, positive bounds in ascending order.")
        min_steps, max_steps = minimum / controller_dt, maximum / controller_dt
        if max_steps >= 2**63:
            raise ValueError("episode_seconds is too large for the controller timestep.")
        if not math.isfinite(command_smoothing) or command_smoothing < 0:
            raise ValueError("command_smoothing must be finite and nonnegative.")
        if not math.isfinite(reset_speed_reduction) or reset_speed_reduction < 0:
            raise ValueError("reset_speed_reduction must be finite and nonnegative.")
        validate_longitudinal_gain(longitudinal_gain)

        length = track.lap_length
        batch_size = torch.Size([num_envs])
        super().__init__(device=length.device, batch_size=batch_size)
        self.vehicle = vehicle
        self.reference = CenterlineReference(track, start_speed)
        self.features = RacingFeatures(track)
        self.controller_dt = controller_dt
        self.command_smoothing = command_smoothing
        self.longitudinal_gain = longitudinal_gain
        self._episode_step_range = min_steps, max_steps
        self.max_steps = max(1, math.ceil(max_steps))
        self.register_buffer("lap_length", length)
        self.register_buffer("force_scale", length.new_tensor((vehicle.max_fx, vehicle.max_fy)))
        braking_scale = (
            length.new_tensor((-vehicle.min_fx, vehicle.max_fy)) if vehicle.min_fx != -vehicle.max_fx else None
        )
        self.register_buffer("_braking_scale", braking_scale, persistent=False)
        self._control_ticks, self._physics_ticks = period_ticks(controller_dt, vehicle.dt)
        self._physics_phase = 0
        self._rng: torch.Generator | None = None
        reset_states = None
        if reset_samples is not None:
            if reset_samples.ndim != 2 or reset_samples.shape[1] != 5 or reset_samples.shape[0] == 0:
                raise ValueError("Reference lap must contain reset samples with x, y, speed, station, and yaw.")
            reset_samples = reset_samples.to(length)
            if not torch.isfinite(reset_samples).all() or (reset_samples[:, 2] < 0).any():
                raise ValueError("Reference lap reset samples must be finite with nonnegative speeds.")
            position, speed, station, yaw = reset_samples.split((2, 1, 1, 1), dim=-1)
            speed = (speed - reset_speed_reduction).clamp_min(0)
            velocity = speed * torch.cat((yaw.cos(), yaw.sin()), dim=-1)
            reset_states = torch.cat((position, velocity, station.remainder(length), yaw), dim=-1)
        self.register_buffer("_reset_states", reset_states)

        def unbounded(*shape: int, dtype: torch.dtype = length.dtype) -> Unbounded:
            return Unbounded((*batch_size, *shape), device=length.device, dtype=dtype)

        self.action_spec = Bounded(-1, 1, (*batch_size, 2), device=length.device, dtype=length.dtype)
        self.reward_spec = unbounded(1)
        self.observation_spec = Composite(
            position=unbounded(2), velocity=unbounded(2), yaw=unbounded(), station=unbounded(),
            local_acceleration=unbounded(2), previous_action=self.action_spec.clone(),
            observation=unbounded(PPO_FEATURES), speed_mps=unbounded(), track_offset=unbounded(),
            reward_terms=Composite(
                progress=unbounded(), lateral_offset=unbounded(), off_track=unbounded(),
                lap_completion=unbounded(), command_smoothing=unbounded(), shape=batch_size, device=length.device,
            ),
            episode_start=unbounded(), episode_steps=unbounded(dtype=torch.int64),
            episode_step_limit=unbounded(dtype=torch.int64),
            episode_return=unbounded(),
            lap_count=unbounded(dtype=torch.int64), lap_steps=unbounded(dtype=torch.int64),
            lap_completed=Categorical(2, batch_size, dtype=torch.bool, device=length.device),
            off_track=Categorical(2, batch_size, dtype=torch.bool, device=length.device),
            shape=batch_size, device=length.device,
        )
        self.done_spec = Composite({
            key: Categorical(2, (*batch_size, 1), dtype=torch.bool, device=length.device)
            for key in ("done", "terminated", "truncated")
        }, shape=batch_size, device=length.device)

    def _set_seed(self, seed: int | None) -> None:
        self._rng = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)

    def _observe(self, state: TensorDictBase) -> tuple[TensorDictBase, Tensor]:
        features, offset, speed = self.features(state)
        state.set("observation", features).set("track_offset", offset).set("speed_mps", speed)
        return state, offset

    def _sample_episode_step_limits(self) -> Tensor:
        minimum, maximum = self._episode_step_range
        if minimum == maximum:
            return torch.full(self.batch_size, self.max_steps, dtype=torch.int64, device=self.device)
        # Draw uniformly in continuous time, then round up to the next control tick.
        draws = torch.rand(self.batch_size, dtype=self.lap_length.dtype, device=self.device, generator=self._rng)
        return (minimum + (maximum - minimum) * draws).ceil().to(torch.int64).clamp(1, self.max_steps)

    def _initial(self) -> TensorDictBase:
        if self._reset_states is None:
            stations = torch.rand(
                self.batch_size, device=self.device, dtype=self.lap_length.dtype, generator=self._rng,
            ) * self.lap_length
            state = self.reference.initial_state(stations)
        else:
            indices = torch.randint(
                self._reset_states.shape[0], self.batch_size, device=self.device, generator=self._rng,
            )
            position, velocity, station, yaw = self._reset_states[indices].split((2, 2, 1, 1), dim=-1)
            state = TensorDict({
                "position": position,
                "station": station.squeeze(-1),
                "yaw": yaw.squeeze(-1),
                "velocity": velocity,
                "local_acceleration": torch.zeros_like(position),
            }, batch_size=self.batch_size, device=self.device)
        state, _ = self._observe(state.set("previous_action", torch.zeros_like(state["position"])))
        stations = state["station"]
        flags = torch.zeros_like(stations, dtype=torch.bool)
        return state.update({
            "reward_terms": self.observation_spec["reward_terms"].zero(),
            "episode_start": stations.clone(),
            "episode_steps": torch.zeros_like(stations, dtype=torch.int64),
            "episode_step_limit": self._sample_episode_step_limits(),
            "episode_return": torch.zeros_like(stations),
            "lap_count": torch.zeros_like(stations, dtype=torch.int64),
            "lap_steps": torch.zeros_like(stations, dtype=torch.int64),
            "lap_completed": flags,
            "off_track": flags,
            "done": flags[..., None],
            "terminated": flags[..., None],
            "truncated": flags[..., None],
        })

    def _reset(self, tensordict: TensorDictBase | None = None, **kwargs) -> TensorDictBase:
        if tensordict is None or "_reset" not in tensordict:
            self._physics_phase = 0
        return self._initial()

    def maybe_reset(self, tensordict: TensorDictBase) -> TensorDictBase:
        # Use a device-side mask without checking done.any() on the host.
        initial = self._initial()
        active = ~tensordict["done"].squeeze(-1)
        return tensordict.update(tensordict.select(*initial.keys()).where(active, initial))

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        # PPO uses the sampled action from the rollout for its log-probability ratio.
        command = map_ppo_action(tensordict["action"], self.longitudinal_gain)
        force = command * ppo_force_scale(command, self.force_scale, self._braking_scale)
        state = tensordict
        for ticks, _ in split_ticks(self._control_ticks, self._physics_ticks, self._physics_phase):
            dt = self.vehicle.dt * (ticks / self._physics_ticks)
            state = self.reference.advance(self.vehicle, state, force, dt=dt)
        self._physics_phase = (self._physics_phase + self._control_ticks) % self._physics_ticks

        state, offset = self._observe(state.set("previous_action", command))
        progress = state["station"] - tensordict["station"]
        start = tensordict["episode_start"]
        steps = tensordict["episode_steps"] + 1
        off_track = offset.abs() > 1
        lap_count = tensordict["lap_count"]
        completed = (state["station"] - start >= (lap_count + 1) * self.lap_length) & ~off_track
        lap_steps = torch.where(tensordict["lap_completed"], 1, tensordict["lap_steps"] + 1)
        terminated = off_track
        step_limit = tensordict["episode_step_limit"]
        truncated = (steps >= step_limit) & ~terminated
        progress_reward = progress / (50.0 * self.controller_dt)
        offset_penalty = 0.0 * -0.2 * offset.square()
        off_track_penalty = -20.0 * off_track.to(progress.dtype)
        lap_bonus = 0.0 * 10.0 * completed.to(progress.dtype)
        command_change = (command - tensordict["previous_action"]).square().sum(dim=-1)
        smoothing_penalty = -self.command_smoothing * command_change * (steps > 1)
        reward = progress_reward + offset_penalty + off_track_penalty + lap_bonus + smoothing_penalty
        return state.update({
            "reward": reward[..., None],
            "reward_terms": {
                "progress": progress_reward,
                "lateral_offset": offset_penalty,
                "off_track": off_track_penalty,
                "lap_completion": lap_bonus,
                "command_smoothing": smoothing_penalty,
            },
            "episode_start": start,
            "episode_steps": steps,
            "episode_step_limit": step_limit,
            "episode_return": tensordict["episode_return"] + reward,
            "lap_count": lap_count + completed,
            "lap_steps": lap_steps,
            "lap_completed": completed,
            "off_track": off_track,
            "done": (terminated | truncated)[..., None],
            "terminated": terminated[..., None],
            "truncated": truncated[..., None],
        })
