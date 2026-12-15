from types import SimpleNamespace

import pytest
import torch
from torchrl.envs import check_env_specs

from ai_racing.controllers import PPOController
from ai_racing.simulation import CenterlineSimulation, PointMass
from ai_racing.simulation.racing_env import RacingEnv
from ai_racing.tracks import RacingLine
from ai_racing.tracks.shapes import circle


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_batched_env_preserves_transitions_when_resetting_finished_cars(device: str) -> None:
    track = circle().to(device=device, dtype=torch.float32)
    env = RacingEnv(track, PointMass(), num_envs=4, controller_dt=0.1, start_speed=18, episode_seconds=1)
    env.set_seed(42)
    check_env_specs(env)
    state = env.reset()
    yaw = state["yaw"][0]
    state["position"][0] += 12 * torch.stack((-yaw.sin(), yaw.cos()))
    state["episode_steps"][1] = env.max_steps - 1
    state["episode_start"][1:3] -= env.lap_length
    state.set("action", torch.zeros((4, 2), device=device))

    transition, next_state = env.step_and_maybe_reset(state)
    terminal = transition["next"]
    assert terminal["off_track"].tolist() == [True, False, False, False]
    assert terminal["truncated"].flatten().tolist() == [False, True, False, False]
    assert terminal["lap_completed"].tolist() == [False, True, True, False]
    assert terminal["terminated"].flatten().tolist() == [True, False, False, False]
    terms = terminal["reward_terms"]
    assert terms["off_track"].tolist() == [-20.0, 0.0, 0.0, 0.0]
    assert terms["lap_completion"].tolist() == [0.0, 0.0, 0.0, 0.0]
    torch.testing.assert_close(terms["progress"], (terminal["station"] - state["station"]) / (50 * env.controller_dt))
    torch.testing.assert_close(sum(terms.values()), terminal["reward"].squeeze(-1))
    assert next_state["episode_steps"].tolist() == [0, 0, 1, 1]
    assert next_state["lap_count"].tolist() == [0, 0, 1, 0]
    assert not next_state["done"].any()
    torch.testing.assert_close(next_state["station"][2:], terminal["station"][2:])
    torch.testing.assert_close(next_state["track_offset"][:2], torch.zeros(2, device=device))


def test_progress_reward_uses_racing_line_spline_across_its_lap_seam() -> None:
    track = circle(radius=50, track_width=20, samples=32)
    knots = track.knot_stations[:-1]
    line = RacingLine(0.9 * track.sample_center(knots.roll(-8)))
    env = RacingEnv(track, PointMass(dt=0.04), num_envs=2, controller_dt=0.1, start_speed=18,
                    episode_seconds=0.1, racing_line=line)
    check_env_specs(env)
    state = env.reset()
    torch.testing.assert_close(state["position"], line.sample_center(state["racing_station"]))
    torch.testing.assert_close(state["speed_mps"], torch.full_like(state["speed_mps"], 18))

    # Cross the line's seam in both directions from positions between its knots and offset from the spline.
    start = knots.new_tensor([line.lap_length - 0.6, 0.6])
    delta = knots.new_tensor([1.7, -1.7])
    stations = torch.stack((start, start + delta))
    tangent = line.sample_center(stations, derivative=1)
    normal = torch.stack((-tangent[..., 1], tangent[..., 0]), dim=-1)
    position, target = line.sample_center(stations) - 2 * torch.nn.functional.normalize(normal, dim=-1)
    velocity = (target - position) / env.controller_dt
    center_station = knots[8] + start * (track.lap_length / line.lap_length)
    state.update({
        "position": position, "velocity": velocity, "yaw": torch.atan2(velocity[:, 1], velocity[:, 0]),
        "station": center_station, "episode_start": center_station, "racing_station": start,
        "action": torch.zeros_like(position),
    })

    transition, reset = env.step_and_maybe_reset(state)
    terminal = transition["next"]
    torch.testing.assert_close(terminal["racing_station"], start + delta, atol=1e-8, rtol=0)
    torch.testing.assert_close(terminal["reward_terms", "progress"], delta / (50 * env.controller_dt), atol=1e-8, rtol=0)
    assert (terminal["station"].sub(center_station).sub(delta).abs() > 0.1).all()
    assert terminal["truncated"].all()
    torch.testing.assert_close(reset["position"], line.sample_center(reset["racing_station"]))


@pytest.mark.parametrize("with_racing_line", [False, True])
def test_buffer_resets_sample_on_track_states_and_restart_episode_counters(with_racing_line: bool) -> None:
    track = circle(radius=50, track_width=20)
    line = RacingLine(0.9 * track.sample_center(track.knot_stations[:-1])) if with_racing_line else None
    env = RacingEnv(track, PointMass(), num_envs=32, controller_dt=0.1, start_speed=18, episode_seconds=1,
                    racing_line=line, reset_from_buffer=True)
    env.set_seed(42)
    state = env.reset()
    torch.testing.assert_close(state["speed_mps"], torch.full_like(state["speed_mps"], 18))
    action = torch.zeros_like(state["position"])
    action[:, 0] = torch.linspace(0.05, 0.2, len(action))
    state = env.step(state.set("action", action))["next"].exclude("reward")
    state["station"] += track.lap_length
    if line is not None:
        state["racing_station"] -= line.lap_length
    state["position"][-1] *= 1.5
    state["episode_steps"][:-2] = env.max_steps - 1
    rollout = env.step(state.set("action", action))
    next_states = rollout["next"]
    assert next_states["off_track"].nonzero().flatten().tolist() == [31]
    assert next_states["truncated"][:-2].all()

    env.update_reset_buffer(rollout.unsqueeze(-1))
    reset = env.maybe_reset(next_states.clone())

    torch.testing.assert_close(reset[-2], next_states[-2])
    restarted = reset[next_states["done"].squeeze(-1)]
    usable = rollout[~next_states["off_track"]]
    matches = (restarted["position"][:, None] == usable["position"]).all(dim=-1)
    from_rollout = matches.any(dim=1)
    assert from_rollout.any() and (~from_rollout).any()
    assert not (restarted["position"] == state["position"][-1]).all(dim=-1).any()
    fresh_speeds = restarted["speed_mps"][~from_rollout]
    torch.testing.assert_close(fresh_speeds, torch.full_like(fresh_speeds, 18))
    buffered = restarted[from_rollout]
    source = usable[matches[from_rollout].to(torch.int64).argmax(dim=1)]
    for key in ("position", "velocity", "yaw", "previous_action", "local_acceleration", "observation"):
        torch.testing.assert_close(buffered[key], source[key])
    torch.testing.assert_close(buffered["episode_start"], source["station"].remainder(track.lap_length))
    torch.testing.assert_close(restarted["station"], restarted["episode_start"])
    if line is not None:
        torch.testing.assert_close(buffered["racing_station"], source["racing_station"].remainder(line.lap_length))
    for key in ("episode_steps", "episode_return", "lap_count", "lap_steps", "done"):
        assert not restarted[key].any()


def test_buffer_clears_after_all_cars_crash_on_the_first_step() -> None:
    track = circle(radius=50)
    env = RacingEnv(track, PointMass(), num_envs=8, controller_dt=0.1, start_speed=18, episode_seconds=1,
                    reset_from_buffer=True)
    env.set_seed(42)
    state = env.reset()
    state["position"][:] = torch.tensor([50.9, 0.])
    state["velocity"][:] = torch.tensor([50., 0.])
    state["yaw"].zero_()
    state["station"].zero_()
    action = torch.zeros_like(state["position"])
    rollout = env.step(state.set("action", action))
    edge = rollout["next"]
    assert not edge["off_track"].any()

    env.update_reset_buffer(rollout)
    reset = env.reset()
    assert (reset["position"] == state["position"]).all(dim=-1).any()
    assert not (reset["position"] == edge["position"]).all(dim=-1).any()

    crash = env.step(edge.set("action", action))
    assert crash["next", "off_track"].all()
    env.update_reset_buffer(crash)
    recovered = env.reset()
    torch.testing.assert_close(recovered["speed_mps"], torch.full_like(recovered["speed_mps"], 18))
    assert not env.step(recovered.set("action", action))["next", "off_track"].any()


@pytest.mark.parametrize("from_buffer", [False, True])
def test_evaluation_starts_mix_with_training_resets(from_buffer: bool) -> None:
    track = circle(radius=50)
    line = RacingLine(0.97 * track.sample_center(track.knot_stations[:-1]))
    env = RacingEnv(track, PointMass(), num_envs=32, controller_dt=0.1, start_speed=18, episode_seconds=1,
                    progress_racing_line=line, reset_from_buffer=from_buffer, eval_start_fraction=0.5,
                    eval_init_speed=90)
    env.enable_recurrence(8)
    env.set_seed(42)
    state = env.reset()
    if from_buffer:
        rollout = env.step(state.set("action", torch.zeros_like(state["previous_action"])))
        env.update_reset_buffer(rollout)
        state = env.reset()

    at_origin = state["station"] == 0
    assert at_origin.any() and (~at_origin).any()
    starts = state[at_origin]
    torch.testing.assert_close(starts["speed_mps"], torch.full_like(starts["speed_mps"], 90))
    torch.testing.assert_close(starts["position"], track.sample_center(starts["station"]))
    racing_station = starts["racing_station"]
    distance_to_origin = torch.minimum(racing_station, line.lap_length - racing_station)
    torch.testing.assert_close(distance_to_origin, torch.zeros_like(distance_to_origin), atol=1e-8, rtol=0)
    for key in ("previous_action", "local_acceleration", "recurrent_state"):
        assert not starts[key].count_nonzero()
    assert starts["is_init"].all()


def test_random_timeouts_only_resample_for_cars_that_reset() -> None:
    env = RacingEnv(circle(), PointMass(), num_envs=64, controller_dt=0.1, start_speed=5, episode_seconds=(0.3, 0.7))
    env.set_seed(42)
    state = env.reset()
    limits = state["episode_step_limit"].clone()
    assert limits.unique().tolist() == [4, 5, 6, 7]
    env.set_seed(42)
    torch.testing.assert_close(env.reset()["episode_step_limit"], limits)

    # At the earliest deadline, only the cars that drew it should time out.
    state["episode_steps"].fill_(limits.min() - 1)
    actions = torch.zeros_like(state["previous_action"])
    transition, next_state = env.step_and_maybe_reset(state.set("action", actions))
    timed_out = limits == limits.min()
    torch.testing.assert_close(transition["next", "truncated"].squeeze(-1), timed_out)
    torch.testing.assert_close(next_state["episode_step_limit"][~timed_out], limits[~timed_out])
    assert (next_state["episode_step_limit"][timed_out] != limits[timed_out]).any()
    assert (next_state["episode_steps"][timed_out] == 0).all()


def test_laps_keep_driving_and_track_time_per_lap(monkeypatch: pytest.MonkeyPatch) -> None:
    env = RacingEnv(circle(), PointMass(), num_envs=1, controller_dt=0.1, start_speed=18, episode_seconds=0.6)
    # Recross the first lap boundary after briefly moving backwards.
    increments = iter((0.5, 0.6, -0.2, 0.2, 0.95, 0.0))

    def advance(vehicle, state, force, *, dt):
        return env.reference.initial_state(state["station"] + next(increments) * env.lap_length)

    monkeypatch.setattr(env.reference, "advance", advance)
    state = env.reset()
    completed_lap_steps = []
    for step in range(1, 7):
        transition, state = env.step_and_maybe_reset(state.set("action", torch.zeros_like(state["previous_action"])))
        result = transition["next"]
        assert result["done"].item() == (step == 6)
        assert result["truncated"].item() == (step == 6)
        assert not result["terminated"].item()
        assert state["episode_steps"].item() == (step if step < 6 else 0)
        if result["lap_completed"].item():
            completed_lap_steps.append((step, result["lap_steps"].item()))

    assert completed_lap_steps == [(2, 2), (5, 3)]
    assert state["lap_count"].item() == state["lap_steps"].item() == 0


def test_resets_sample_reference_lap_with_reduced_speed() -> None:
    track = circle()
    stations = track.lap_length * torch.tensor([0.25, 0.5], dtype=torch.float64)
    position = track.sample_center(stations) + torch.tensor([1.0, 0.5])
    yaw = torch.tensor([0.2, -0.8], dtype=torch.float64)
    samples = torch.column_stack((position, torch.tensor([32.0, 7.0]), stations, yaw))
    env = RacingEnv(
        track, PointMass(), num_envs=8, controller_dt=0.1, start_speed=18, episode_seconds=0.1,
        reset_samples=samples, reset_speed_reduction=10,
    )
    env.set_seed(42)
    state = env.reset()
    state.set("action", torch.zeros_like(state["previous_action"]))
    transition, next_state = env.step_and_maybe_reset(state)

    assert transition["next", "truncated"].all()
    heading = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
    velocity = heading * torch.tensor([[22.0], [0.0]])
    for reset in (state, next_state):
        rows = torch.searchsorted(stations, reset["station"].contiguous())
        assert rows.unique().tolist() == [0, 1]
        torch.testing.assert_close(reset["position"], position[rows])
        torch.testing.assert_close(reset["yaw"], yaw[rows])
        torch.testing.assert_close(reset["velocity"], velocity[rows])
        torch.testing.assert_close(reset["episode_start"], stations[rows])
        assert (reset["episode_steps"] == 0).all()
        assert not reset["done"].any()


def test_reset_without_a_reference_lap_starts_on_the_centerline() -> None:
    env = RacingEnv(circle(), PointMass(), num_envs=2, controller_dt=0.1, start_speed=18, episode_seconds=0.1)
    state = env.reset()
    state.set("action", torch.zeros_like(state["previous_action"]))
    terminal = env.step(state)["next"]
    assert terminal["done"].all()
    reset = env.maybe_reset(terminal.clone())

    torch.testing.assert_close(reset["position"], env.reference.track.sample_center(reset["station"]))
    torch.testing.assert_close(reset["speed_mps"], torch.full_like(reset["speed_mps"], 18))
    assert not reset["done"].any()
    assert (reset["episode_steps"] == 0).all()


def test_command_smoothing_uses_clipped_commands_and_clears_on_reset() -> None:
    vehicle = PointMass()
    env = RacingEnv(
        circle(), vehicle, num_envs=2, controller_dt=0.1, start_speed=18, episode_seconds=1,
        command_smoothing=0.2,
    )
    action_start = 6 + 2 * env.features.lookahead.numel()
    action_slice = slice(action_start, action_start + 2)
    state = env.reset()
    torch.testing.assert_close(state["observation"][..., action_slice], torch.zeros_like(state["velocity"]))
    action = state["position"].new_tensor([[0.9, 0.0], [-0.9, 0.25]])
    transition = env.step(state.set("action", action))
    state = transition["next"]
    penalty_key = ("reward_terms", "command_smoothing")
    command = action.new_tensor([[1.0, 0.0], [-1.0, 0.25]])
    torch.testing.assert_close(transition["action"], action.new_tensor([[0.9, 0.0], [-0.9, 0.25]]))
    torch.testing.assert_close(state["previous_action"], command)
    torch.testing.assert_close(state["observation"][..., action_slice], command)
    acceleration = vehicle.limit_force(command * env.force_scale) / vehicle.mass
    torch.testing.assert_close(state["local_acceleration"], acceleration)
    torch.testing.assert_close(state[penalty_key], action.new_zeros(2))

    action = action.new_tensor([[0.98, 0.0], [-0.98, 0.25]])
    state = env.step(state.set("action", action))["next"]
    torch.testing.assert_close(state[penalty_key], action.new_zeros(2))

    state["episode_steps"][0] = env.max_steps - 1
    action = action.new_tensor([[-0.9, 0.5], [-0.9, 0.25]])
    transition, state = env.step_and_maybe_reset(state.set("action", action))
    torch.testing.assert_close(transition["next", *penalty_key], action.new_tensor([-0.85, 0.0]))
    remaining_commands = action.new_tensor([[0.0, 0.0], [-1.0, 0.25]])
    torch.testing.assert_close(state["previous_action"], remaining_commands)
    torch.testing.assert_close(state["observation"][..., action_slice], remaining_commands)

    state = env.step(state.set("action", -action))["next"]
    torch.testing.assert_close(state[penalty_key], action.new_tensor([0.0, -0.85]))


def test_ppo_training_and_playback_use_the_same_asymmetric_forces(monkeypatch: pytest.MonkeyPatch) -> None:
    track = circle()
    vehicle = PointMass(max_fx=10000, min_fx=-18000)
    env = RacingEnv(track, vehicle, num_envs=2, controller_dt=0.1, start_speed=18, episode_seconds=1)
    controller = PPOController(track, vehicle.max_fx, vehicle.max_fy, min_fx=vehicle.min_fx, hidden_size=8)
    state = env.reset()
    command = state["position"].new_tensor([[1, 0], [-1, 0.25]])
    expected_force = command.new_tensor([[10000, 0], [-18000, 0.25 * vehicle.max_fy]])

    def distribution(inputs):
        torch.testing.assert_close(inputs["observation"], state["observation"])
        return SimpleNamespace(deterministic_sample=command)

    monkeypatch.setattr(controller.actor, "get_dist", distribution)
    force = controller.step(state)
    torch.testing.assert_close(force, expected_force)
    state = env.step(state.set("action", command))["next"]
    torch.testing.assert_close(state["local_acceleration"], vehicle.limit_force(expected_force) / vehicle.mass)
    playback_observation = state.exclude("previous_action").set("previous_force", force)
    torch.testing.assert_close(controller.step(playback_observation), expected_force)


@pytest.mark.parametrize(("physics_dt", "controller_dt", "control_steps", "physics_steps"), [
    (0.03, 0.03, 2, 2),
    (0.02, 0.03, 2, 3),
    (0.03, 0.02, 3, 2),
])
def test_control_steps_match_playback_with_independent_periods(
    physics_dt: float, controller_dt: float, control_steps: int, physics_steps: int,
) -> None:
    track = circle()
    vehicle = PointMass(dt=physics_dt)
    controller = PPOController(track, vehicle.max_fx, vehicle.max_fy, hidden_size=8)
    env = RacingEnv(track, vehicle, num_envs=2, controller_dt=controller_dt, start_speed=18, episode_seconds=10)
    state = env.reset()
    simulator = CenterlineSimulation(vehicle, controller, env.reference, controller_dt=controller_dt)
    playback = simulator.reset(state["station"])
    torch.testing.assert_close(state["local_acceleration"], torch.zeros((2, 2), dtype=torch.float64))

    expected_forces = []
    for _ in range(control_steps):
        action = controller.actor.get_dist(state).deterministic_sample
        force = controller.step(state)
        expected_forces.append(force)
        state = env.step(state.set("action", action))["next"]
        acceleration = vehicle.limit_force(force) / vehicle.mass
        torch.testing.assert_close(state["local_acceleration"], acceleration)
        torch.testing.assert_close(state["observation"][..., -2:], acceleration / 30)

    recorded_forces = []

    def record_control(_offset, observation):
        force = observation["requested_force"]
        previous_force = recorded_forces[-1] if recorded_forces else torch.zeros_like(force)
        torch.testing.assert_close(observation["previous_force"], previous_force)
        recorded_forces.append(force)

    for _ in range(physics_steps):
        playback = simulator.step(playback, on_control=record_control)

    torch.testing.assert_close(torch.stack(recorded_forces), torch.stack(expected_forces))
    for key in ("position", "velocity", "yaw", "station", "local_acceleration"):
        torch.testing.assert_close(state[key], playback[key])

    recorded_forces.clear()
    simulator.step(simulator.reset(state["station"]), on_control=record_control)
