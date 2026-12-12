import pytest
import torch
from torchrl.objectives import ClipPPOLoss

from ai_racing.controllers import PPORNNController
from ai_racing.experiments.ppo import PPOTraining, train_ppo
from ai_racing.simulation import PointMass
from ai_racing.simulation.racing_env import RacingEnv
from ai_racing.tracks import circle


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_recurrent_ppo_replays_collected_policy_across_resets_and_batches(
    monkeypatch: pytest.MonkeyPatch, device: str,
) -> None:
    track = circle().to(device=device, dtype=torch.float32)
    vehicle = PointMass()
    env = RacingEnv(track, vehicle, num_envs=2, controller_dt=0.1, start_speed=10, episode_seconds=2)
    monkeypatch.setattr(env, "_sample_episode_step_limits", lambda: torch.tensor([2, 20], device=env.device))
    env.set_seed(42)
    controller = PPORNNController(track, vehicle.max_fx, vehicle.max_fy, hidden_size=8)
    settings = PPOTraining(updates=2, rollout_steps=4, num_mini_batches=1, ppo_epochs=1, eval_interval=0)
    loss_forward = ClipPPOLoss.forward
    inspected = 0

    def inspect_sequences(loss, batch):
        nonlocal inspected
        assert batch.batch_size == (2, 4)
        is_init = batch["is_init"].squeeze(-1)
        short_episode = batch["episode_step_limit"][:, 0] == 2
        assert is_init[short_episode].tolist() == [[True, False, True, False]]
        assert is_init[~short_episode].tolist() == [[inspected == 0, False, False, False]]
        hidden = batch["recurrent_state"]
        assert not hidden[is_init].count_nonzero()
        if inspected:
            assert hidden[~short_episode, 0].norm() > 0
        with torch.no_grad():
            distribution = controller.actor.get_dist(batch.select(*controller.actor.in_keys))
            torch.testing.assert_close(distribution.log_prob(batch["action"]), batch["action_log_prob"])
        inspected += 1
        return loss_forward(loss, batch)

    monkeypatch.setattr(ClipPPOLoss, "forward", inspect_sequences)
    metrics = []
    training = train_ppo(controller, env, settings, lambda logged, frames: metrics.append((logged, frames)))

    assert inspected == 2
    assert training["frames"] == 16
    assert [frames for _, frames in metrics] == [8, 16]
    assert all(logged["ppo/ESS"] == pytest.approx(1.0) for logged, _ in metrics)
    recurrent_weight = next(p for name, p in controller.actor.named_parameters() if name.endswith("weight_hh_l0"))
    assert recurrent_weight.grad.norm() > 0
