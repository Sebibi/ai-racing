import pytest
import torch
from torch.distributions import Independent, Normal, kl_divergence
from torchrl.modules import GRUModule

from ai_racing.controllers import PPORNNController
from ai_racing.experiments.ppo import PPOTraining, _ClipPPOLossWithKL, _adapt_learning_rate, train_ppo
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
    torch.manual_seed(42)
    controller = PPORNNController(track, vehicle.max_fx, vehicle.max_fy, hidden_size=8)
    settings = PPOTraining(updates=2, rollout_steps=4, num_mini_batches=1, ppo_epochs=2, eval_interval=0)
    loss_forward = _ClipPPOLossWithKL.forward
    inspected = 0
    forwards = 0
    expected_kls = []
    expected_ess = []

    def count_forward(gru, *_):
        nonlocal forwards
        forwards += int(gru.recurrent_mode)

    def inspect_sequences(loss, batch):
        nonlocal inspected
        assert batch.batch_size == (2, 4)
        is_init = batch["is_init"].squeeze(-1)
        short_episode = batch["episode_step_limit"][:, 0] == 2
        assert is_init[short_episode].tolist() == [[True, False, True, False]]
        assert is_init[~short_episode].tolist() == [[inspected < settings.ppo_epochs, False, False, False]]
        hidden = batch["recurrent_state"]
        assert not hidden[is_init].count_nonzero()
        if inspected >= settings.ppo_epochs:
            assert hidden[~short_episode, 0].norm() > 0
        with torch.no_grad():
            distribution = controller.actor.get_dist(batch.select(*controller.actor.in_keys))
            if inspected % settings.ppo_epochs == 0:
                torch.testing.assert_close(distribution.log_prob(batch["action"]), batch["action_log_prob"])
            old = Independent(Normal(batch["loc"], batch["scale"]), 1)
            expected_kl = kl_divergence(old, distribution.base_dist).mean()
        result = loss_forward(loss, batch)
        torch.testing.assert_close(loss.kl, expected_kl)
        expected_kls.append(expected_kl.item())
        expected_ess.append(result["ESS"].mean().item())
        inspected += 1
        return result

    monkeypatch.setattr(_ClipPPOLossWithKL, "forward", inspect_sequences)
    metrics = []
    gru = next(module for module in controller.actor.modules() if isinstance(module, GRUModule))
    with gru.register_forward_hook(count_forward):
        training = train_ppo(controller, env, settings, lambda logged, frames: metrics.append((logged, frames)))

    assert inspected == 4
    assert forwards == 2 * inspected  # One reference replay and one loss forward per minibatch.
    assert training["frames"] == 16
    assert [frames for _, frames in metrics] == [8, 16]
    assert expected_kls[1] > 0 and expected_kls[3] > 0
    rate = settings.learning_rate
    for index, (logged, _) in enumerate(metrics):
        start = index * settings.ppo_epochs
        stop = start + settings.ppo_epochs
        kls = expected_kls[start:stop]
        for kl in kls:
            rate = _adapt_learning_rate(rate, kl, settings.desired_kl)
        assert logged["ppo/learning_rate"] == pytest.approx(rate)
        assert logged["ppo/kl"] == pytest.approx(sum(kls) / settings.ppo_epochs)
        assert logged["ppo/ESS_per_timestep"] == pytest.approx(sum(expected_ess[start:stop]) / settings.ppo_epochs)
        assert "ppo/ESS" not in logged
    recurrent_weight = next(p for name, p in controller.actor.named_parameters() if name.endswith("weight_hh_l0"))
    assert recurrent_weight.grad.norm() > 0
