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
from ai_racing.tracks import RacingLine, Track

from .centerline import CenterlineReference, nearest_station_hint, period_ticks, split_ticks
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
        longitudinal_gain: float = DEFAULT_LONGITUDINAL_GAIN, racing_line: RacingLine | None = None,
        reset_racing_line: RacingLine | None = None, progress_racing_line: RacingLine | None = None,
        reset_from_buffer: bool = False, eval_start_fraction: float = 0.0, eval_init_speed: float = 0.0,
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
        if not 0 <= eval_start_fraction <= 1:
            raise ValueError("eval_start_fraction must be between 0 and 1.")
        if not math.isfinite(eval_init_speed) or eval_init_speed < 0:
            raise ValueError("eval_init_speed must be finite and nonnegative.")
        validate_longitudinal_gain(longitudinal_gain)

        length = track.lap_length
        batch_size = torch.Size([num_envs])
        super().__init__(device=length.device, batch_size=batch_size)
        self.vehicle = vehicle
        self.reference = CenterlineReference(track, start_speed)
        reset_racing_line = reset_racing_line if reset_racing_line is not None else racing_line
        progress_racing_line = progress_racing_line if progress_racing_line is not None else racing_line
        self.racing_line = progress_racing_line.to(length) if progress_racing_line is not None else None
        self.features = RacingFeatures(track)
        self.controller_dt = controller_dt
        self.command_smoothing = command_smoothing
        self.longitudinal_gain = longitudinal_gain
        self.reset_from_buffer = reset_from_buffer
        self.eval_start_fraction = eval_start_fraction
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
        self._recurrent_size: int | None = None
        self._rng: torch.Generator | None = None
        reset_states = None
        racing_stations = None
        if reset_racing_line is not None and reset_samples is None:
            reset_racing_line = reset_racing_line.to(length)
            reset_stations = reset_racing_line.knot_stations[:-1]
            reference_speed = None if reset_racing_line.has_speed_profile else start_speed
            line_reference = CenterlineReference(track, reference_speed, racing_line=reset_racing_line)
            samples = line_reference.sample(reset_stations)
            position = samples["position"]
            station = self.reference.project(position, nearest_station_hint(track, position))
            reset_samples = torch.column_stack((position, samples["speed"], station, samples["yaw"]))
            if reset_racing_line is self.racing_line:
                racing_stations = reset_stations
        if reset_samples is not None:
            if reset_samples.ndim != 2 or reset_samples.shape[1] != 5 or reset_samples.shape[0] == 0:
                raise ValueError("Reference lap must contain reset samples with x, y, speed, station, and yaw.")
            reset_samples = reset_samples.to(length)
            if not torch.isfinite(reset_samples).all() or (reset_samples[:, 2] < 0).any():
                raise ValueError("Reference lap reset samples must be finite with nonnegative speeds.")
            position, speed, station, yaw = reset_samples.split((2, 1, 1, 1), dim=-1)
            speed = (speed - reset_speed_reduction).clamp_min(0)
            velocity = speed * torch.cat((yaw.cos(), yaw.sin()), dim=-1)
            if self.racing_line is not None and racing_stations is None:
                # Saved plan rows usually match the spline knots in order, even at a crossing.
                knots = self.racing_line.knot_stations[:len(position)]
                if len(knots) == len(position) and torch.equal(self.racing_line.sample_center(knots), position):
                    racing_stations = knots.remainder(self.racing_line.lap_length)
                else:
                    hint = nearest_station_hint(self.racing_line, position)
                    racing_stations = self.racing_line.project(position, hint).remainder(self.racing_line.lap_length)
            zeros = torch.zeros_like(position)
            reset_fields = (position, velocity, station.remainder(length), yaw, zeros, zeros)
            if racing_stations is not None:
                reset_fields = (*reset_fields, racing_stations)
            reset_states = torch.column_stack(reset_fields)
        self.register_buffer("_reset_states", reset_states)
        centerline_progress_hints = None
        if reset_states is None and self.racing_line is not None:
            # Seed projections from the centerline without a spatial search on every random reset.
            count = math.ceil(length.item() / 2)
            grid = torch.arange(count, device=length.device, dtype=length.dtype) * (length / count)
            centerline_progress_hints = nearest_station_hint(self.racing_line, track.sample_center(grid))
        self.register_buffer("_centerline_progress_hints", centerline_progress_hints, persistent=False)
        self.register_buffer("_rollout_reset_states", None, persistent=False)
        eval_start = None
        if eval_start_fraction > 0:
            state = self.reference.initial_state(length.new_zeros(1), start_speed=eval_init_speed)
            position = state["position"]
            state.set("previous_action", torch.zeros_like(position))
            if self.racing_line is not None:
                hint = nearest_station_hint(self.racing_line, position)
                state.set("racing_station", self.racing_line.project(position, hint))
            eval_start = self._pack_reset_states(state)
        self.register_buffer("_eval_start", eval_start, persistent=False)

        def unbounded(*shape: int, dtype: torch.dtype = length.dtype) -> Unbounded:
            return Unbounded((*batch_size, *shape), device=length.device, dtype=dtype)

        self.action_spec = Bounded(-1, 1, (*batch_size, 2), device=length.device, dtype=length.dtype)
        self.reward_spec = unbounded(1)
        observation_spec = Composite(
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
        if self.racing_line is not None:
            observation_spec["racing_station"] = unbounded()
        self.observation_spec = observation_spec
        self.done_spec = Composite({
            key: Categorical(2, (*batch_size, 1), dtype=torch.bool, device=length.device)
            for key in ("done", "terminated", "truncated")
        }, shape=batch_size, device=length.device)

    def enable_recurrence(self, hidden_size: int) -> None:
        """Carry the actor's hidden state through TorchRL's per-car reset path."""
        if hidden_size == self._recurrent_size:
            return
        spec = self.observation_spec.clone()
        spec["recurrent_state"] = Unbounded(
            (*self.batch_size, 1, hidden_size), device=self.device, dtype=self.lap_length.dtype,
        )
        spec["is_init"] = Categorical(2, (*self.batch_size, 1), dtype=torch.bool, device=self.device)
        self.observation_spec = spec
        self._recurrent_size = hidden_size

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

    @torch.no_grad()
    def update_reset_buffer(self, rollout: TensorDictBase) -> None:
        """Keep starts from the latest rollout that led to an on-track step."""
        if not self.reset_from_buffer:
            return
        rows = self._pack_reset_states(rollout)
        on_track = (rollout["track_offset"].abs() <= 1) & ~rollout["next", "off_track"]
        rows = rows[on_track.reshape(-1) & rows.isfinite().all(dim=-1)]
        if not len(rows):
            self._rollout_reset_states = None
            return
        # Add at least one configured start per nine rollout states to keep sampling the full track.
        fresh = self._sample_configured_start(torch.Size([math.ceil(len(rows) / 9)]))
        self._rollout_reset_states = torch.cat((rows, self._pack_reset_states(fresh)))

    def _pack_reset_states(self, states: TensorDictBase) -> Tensor:
        parts = (
            states["position"], states["velocity"], states["station"][..., None].remainder(self.lap_length),
            states["yaw"][..., None], states["local_acceleration"], states["previous_action"],
        )
        if self.racing_line is not None:
            parts = (*parts, states["racing_station"][..., None].remainder(self.racing_line.lap_length))
        return torch.cat(parts, dim=-1).flatten(end_dim=-2)

    def _sample_reset_states(self, rows: Tensor, batch_size: torch.Size) -> TensorDictBase:
        indices = torch.randint(len(rows), batch_size, device=self.device, generator=self._rng)
        return self._unpack_reset_states(rows[indices], batch_size)

    def _unpack_reset_states(self, rows: Tensor, batch_size: torch.Size) -> TensorDictBase:
        sizes = (2, 2, 1, 1, 2, 2, 1) if self.racing_line is not None else (2, 2, 1, 1, 2, 2)
        position, velocity, station, yaw, acceleration, previous_action, *racing_station = rows.split(sizes, dim=-1)
        state = TensorDict({
            "position": position,
            "station": station.squeeze(-1),
            "yaw": yaw.squeeze(-1),
            "velocity": velocity,
            "local_acceleration": acceleration,
            "previous_action": previous_action,
        }, batch_size=batch_size, device=self.device)
        if racing_station:
            state.set("racing_station", racing_station[0].squeeze(-1))
        return state

    def _sample_configured_start(self, batch_size: torch.Size) -> TensorDictBase:
        if self._reset_states is not None:
            return self._sample_reset_states(self._reset_states, batch_size)
        fraction = torch.rand(batch_size, device=self.device, dtype=self.lap_length.dtype, generator=self._rng)
        state = self.reference.initial_state(fraction * self.lap_length)
        if self._centerline_progress_hints is not None:
            count = len(self._centerline_progress_hints)
            indices = (fraction * count).round().long().remainder(count)
            hint = self._centerline_progress_hints[indices]
            station = self.racing_line.project(state["position"], hint)
            state.set("racing_station", station.remainder(self.racing_line.lap_length))
        return state.set("previous_action", torch.zeros_like(state["position"]))

    def _initial(self) -> TensorDictBase:
        if self._rollout_reset_states is None:
            state = self._sample_configured_start(self.batch_size)
        else:
            state = self._sample_reset_states(self._rollout_reset_states, self.batch_size)
        if self._eval_start is not None:
            draws = torch.rand(self.batch_size, dtype=self.lap_length.dtype, device=self.device, generator=self._rng)
            eval_starts = self._unpack_reset_states(self._eval_start.expand(*self.batch_size, -1), self.batch_size)
            state = eval_starts.where(draws < self.eval_start_fraction, state)
        state, _ = self._observe(state)
        stations = state["station"]
        flags = torch.zeros_like(stations, dtype=torch.bool)
        if self._recurrent_size is not None:
            state.set("recurrent_state", self.observation_spec["recurrent_state"].zero())
            state.set("is_init", ~flags[..., None])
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
            next_state = self.reference.advance(self.vehicle, state, force, dt=dt)
            if self.racing_line is not None:
                # Use centerline motion as a local hint while keeping the line's own unwrapped station.
                hint = state["racing_station"] + (next_state["station"] - state["station"])
                next_state.set("racing_station", self.racing_line.project(next_state["position"], hint))
            state = next_state
        self._physics_phase = (self._physics_phase + self._control_ticks) % self._physics_ticks

        state, offset = self._observe(state.set("previous_action", command))
        progress_key = "station" if self.racing_line is None else "racing_station"
        progress = state[progress_key] - tensordict[progress_key]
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
        if self._recurrent_size is not None:
            # TorchRL policies supply the updated memory under "next".
            hidden = tensordict.get(("next", "recurrent_state"), tensordict["recurrent_state"])
            state.set("recurrent_state", hidden)
            state.set("is_init", torch.zeros_like(tensordict["is_init"]))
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
