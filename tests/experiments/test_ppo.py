import json
import sys
from pathlib import Path

import pytest
import torch

import play
import train
from ai_racing.controllers import PPOController
from ai_racing.controllers.ppo import read_ppo_checkpoint
from ai_racing.experiments.ppo import _adapt_learning_rate
from ai_racing.simulation import CenterlineReference
from ai_racing.tracks.catalog import load_track


@pytest.mark.parametrize(("rate", "kl", "expected"), [
    (0.001, 0.003, 0.0015),
    (0.001, 0.03, 0.001 / 1.5),
    (0.001, 0.01, 0.001),
    (0.001, 0.0, 0.001),
    (0.009, 0.003, 0.01),
    (1.1e-5, 0.03, 1e-5),
])
def test_adaptive_learning_rate(rate: float, kl: float, expected: float) -> None:
    assert _adapt_learning_rate(rate, kl, 0.01) == pytest.approx(expected)


def test_training_publishes_policy_and_playback_uses_saved_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    latest = tmp_path / "latest.pt"
    config = tmp_path / "config.yaml"
    config.write_text("shared:\n  track: oval\ntrain:\n  hidden_size: 8\n  command_smoothing: 0.2\n", encoding="utf-8")
    monkeypatch.setattr(train, "LATEST_PPO_CHECKPOINT", latest)
    monkeypatch.setattr(play, "LATEST_PPO_CHECKPOINT", latest)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    initial_weights = {}
    logged_metrics = []
    train_ppo = train.train_ppo

    def capture_initial_weights(controller, env, settings, log_metrics, *, resume=None):
        initial_weights.update({key: param.clone() for key, param in controller.actor.state_dict().items()})

        def capture_metrics(metrics, frames):
            logged_metrics.append(metrics)
            log_metrics(metrics, frames)

        return train_ppo(controller, env, settings, capture_metrics, resume=resume)

    monkeypatch.setattr(train, "train_ppo", capture_initial_weights)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", str(config), "--vehicle", "realistic_point_mass", "--mass", "750",
        "--physics-dt", ".02", "--controller-dt", ".03", "--num-envs", "2", "--rollout-steps", "4",
        "--updates", "1", "--ppo-epochs", "1", "--num-mini-batches", "2",
        "--wandb-mode", "disabled", "--output-dir", str(tmp_path / "train"),
    ])
    assert train.main() == 0
    metrics, = logged_metrics
    terms = [metrics[f"reward/{name}"] for name in (
        "progress", "lateral_offset", "off_track", "lap_completion", "command_smoothing",
    )]
    assert metrics["reward/command_smoothing"] < 0
    assert sum(terms) == pytest.approx(metrics["rollout/reward"], abs=1e-6)
    assert latest.read_bytes() == (tmp_path / "train" / "policy.pt").read_bytes()

    track = load_track("oval").to(dtype=torch.float32)
    controller = PPOController(track, 12000, 24000)
    saved = read_ppo_checkpoint(latest)
    assert metrics["ppo/desired_kl"] == 0.01
    assert metrics["ppo/kl"] > 0
    assert metrics["ppo/learning_rate"] == saved["training"]["optimizer"]["param_groups"][0]["lr"]
    assert saved["configuration"]["num_mini_batches"] == 2
    assert saved["configuration"]["command_smoothing"] == 0.2
    assert any(not torch.equal(param, saved["actor"][key]) for key, param in initial_weights.items())
    controller.load(latest)
    assert controller.hidden_size == 8
    reference = CenterlineReference(track, 18)
    observations = reference.initial_state(torch.zeros((2, 3)))
    force = controller.step(observations)
    assert force.shape == (2, 3, 2)
    assert (force.abs() <= controller.force_scale).all()
    torch.testing.assert_close(force, controller.step(observations), atol=0, rtol=0)

    monkeypatch.setattr(sys, "argv", [
        "play.py", "--controller", "ppo", "--seconds", ".12", "--no-render",
        "--output-dir", str(tmp_path / "play"),
    ])
    assert play.main() == 0
    settings = json.loads((tmp_path / "play" / "metrics.json").read_text())["configuration"]
    assert settings["checkpoint"] == str(latest)
    assert settings["track"] == "oval"
    assert settings["vehicle"] == "realistic_point_mass"
    assert settings["vehicle_mass_kg"] == 750
    assert settings["physics_dt_s"] == 0.02
    assert settings["controller_dt_s"] == 0.03

    legacy = tmp_path / "legacy.pt"
    controller.configuration.pop("num_mini_batches")
    controller.configuration["minibatch_size"] = 4
    controller.save(legacy)
    for name, options, mass in (
        ("resumed", ["--resume"], 750),
        ("selected", ["--checkpoint", str(legacy), "--mass", "800"], 800),
    ):
        monkeypatch.setattr(sys, "argv", [
            "train.py", *options, "--updates", "1", "--learning-rate", "0.0001", "--desired-kl", "0",
            "--wandb-mode", "disabled", "--output-dir", str(tmp_path / name),
        ])
        assert train.main() == 0
        continued = read_ppo_checkpoint(latest)
        assert all(torch.equal(param, initial_weights[key]) for key, param in saved["actor"].items())
        assert any(not torch.equal(param, initial_weights[key]) for key, param in continued["actor"].items())
        assert continued["configuration"]["track"] == "oval"
        assert continued["configuration"]["mass"] == mass
        assert continued["configuration"]["num_mini_batches"] == 2
        assert continued["training"]["frames"] == 16
        optimizer = continued["training"]["optimizer"]
        assert optimizer["param_groups"][0]["lr"] == 0.0001
        expected_steps = 4 if name == "resumed" else 2
        assert all(state["step"].item() == expected_steps for state in optimizer["state"].values())
