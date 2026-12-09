import pytest
import torch
from torchrl.envs import check_env_specs

from ai_racing.controllers import PPOController
from ai_racing.simulation import CenterlineSimulation, PointMass
from ai_racing.simulation.racing_env import RacingEnv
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
    state["episode_start"][2] -= env.lap_length
    state.set("action", torch.zeros((4, 2), device=device))

    transition, next_state = env.step_and_maybe_reset(state)
    terminal = transition["next"]
    assert terminal["off_track"].tolist() == [True, False, False, False]
    assert terminal["truncated"].flatten().tolist() == [False, True, False, False]
    assert terminal["lap_completed"].tolist() == [False, False, True, False]
    assert terminal["terminated"].flatten().tolist() == [True, False, True, False]
    terms = terminal["reward_terms"]
    assert terms["off_track"].tolist() == [-20.0, 0.0, 0.0, 0.0]
    assert terms["lap_completion"].tolist() == [0.0, 0.0, 10.0, 0.0]
    torch.testing.assert_close(sum(terms.values()), terminal["reward"].squeeze(-1))
    assert next_state["episode_steps"].tolist() == [0, 0, 0, 1]
    assert not next_state["done"].any()
    torch.testing.assert_close(next_state["station"][3], terminal["station"][3])
    torch.testing.assert_close(next_state["track_offset"][:3], torch.zeros(3, device=device))


def test_finished_car_resets_to_a_live_state_from_the_previous_rollout() -> None:
    track = circle()
    env = RacingEnv(track, PointMass(), num_envs=2, controller_dt=0.1, start_speed=18, episode_seconds=1)
    state = env.reset()
    history = env.reference.initial_state(track.lap_length * track.lap_length.new_tensor([1.25, 0.5]))
    history["velocity"][0] *= 0.75
    history["local_acceleration"][0, 0] = 2.0
    history.set("done", torch.tensor([[False], [True]]))
    expected = history[0].clone()
    env.set_reset_history(history)
    history["position"].zero_()

    state["episode_steps"][0] = env.max_steps - 1
    state.set("action", torch.zeros_like(state["previous_action"]))
    transition, next_state = env.step_and_maybe_reset(state)

    assert transition["next", "truncated"][0].item()
    for key in ("position", "velocity", "yaw", "local_acceleration"):
        torch.testing.assert_close(next_state[key][0], expected[key])
    torch.testing.assert_close(next_state["station"][0], expected["station"].remainder(track.lap_length))
    torch.testing.assert_close(next_state["episode_start"][0], next_state["station"][0])
    assert next_state["episode_steps"].tolist() == [0, 1]
    assert next_state["episode_return"][0].item() == 0
    assert not next_state["done"].any()
    torch.testing.assert_close(next_state["position"][1], transition["next", "position"][1])


@pytest.mark.parametrize("has_history", [False, True])
def test_all_terminal_rollout_resets_cars_to_the_centerline(has_history: bool) -> None:
    env = RacingEnv(circle(), PointMass(), num_envs=2, controller_dt=0.1, start_speed=18, episode_seconds=0.1)
    state = env.reset()
    if has_history:
        history = state.clone()
        history["velocity"] *= 0.5
        env.set_reset_history(history.reshape(2, 1))

    state.set("action", torch.zeros_like(state["previous_action"]))
    terminal = env.step(state)["next"]
    assert terminal["done"].all()
    env.set_reset_history(terminal.reshape(2, 1))
    reset = env.maybe_reset(terminal.clone())

    torch.testing.assert_close(reset["position"], env.reference.track.sample_center(reset["station"]))
    torch.testing.assert_close(reset["speed_mps"], torch.full_like(reset["speed_mps"], 18))
    assert not reset["done"].any()
    assert (reset["episode_steps"] == 0).all()


def test_command_smoothing_uses_each_cars_previous_action_and_clears_on_reset() -> None:
    env = RacingEnv(
        circle(), PointMass(), num_envs=2, controller_dt=0.1, start_speed=18, episode_seconds=1,
        command_smoothing=0.2,
    )
    state = env.reset()
    action = state["position"].new_tensor([[0.5, 0.0], [0.5, 0.0]])
    state = env.step(state.set("action", action))["next"]
    penalty_key = ("reward_terms", "command_smoothing")
    torch.testing.assert_close(state[penalty_key], action.new_zeros(2))

    state["episode_steps"][0] = env.max_steps - 1
    action = action.new_tensor([[-0.5, 0.5], [0.5, 0.0]])
    transition, state = env.step_and_maybe_reset(state.set("action", action))
    torch.testing.assert_close(transition["next", *penalty_key], action.new_tensor([-0.25, 0.0]))
    torch.testing.assert_close(state["previous_action"], action.new_tensor([[0.0, 0.0], [0.5, 0.0]]))

    state = env.step(state.set("action", -action))["next"]
    torch.testing.assert_close(state[penalty_key], action.new_tensor([0.0, -0.2]))


def test_control_steps_match_playback_with_independent_periods() -> None:
    track = circle()
    vehicle = PointMass(dt=0.02)
    controller = PPOController(track, vehicle.max_fx, vehicle.max_fy, hidden_size=8)
    env = RacingEnv(track, vehicle, num_envs=2, controller_dt=0.03, start_speed=18, episode_seconds=10)
    state = env.reset()
    simulator = CenterlineSimulation(vehicle, controller, env.reference, controller_dt=0.03)
    playback = simulator.reset(state["station"])
    torch.testing.assert_close(state["local_acceleration"], torch.zeros((2, 2), dtype=torch.float64))

    for _ in range(2):
        force = controller.step(state)
        state = env.step(state.set("action", force / controller.force_scale))["next"]
        acceleration = vehicle.limit_force(force) / vehicle.mass
        torch.testing.assert_close(state["local_acceleration"], acceleration)
        torch.testing.assert_close(state["observation"][..., -2:], acceleration / 30)
    for _ in range(3):
        playback = simulator.step(playback)

    for key in ("position", "velocity", "yaw", "station", "local_acceleration"):
        torch.testing.assert_close(state[key], playback[key])
