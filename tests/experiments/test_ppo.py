import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torchrl.objectives import ClipPPOLoss

import play
import train
from ai_racing.controllers import PPOController
from ai_racing.controllers.ppo import read_ppo_checkpoint
from ai_racing.experiments.ppo import _ClipPPOLossWithKL, _adapt_learning_rate, _evaluate_policy, _rollout_metrics
from ai_racing.planning.artifacts import PLAN_FORMAT
from ai_racing.planning.track_phases import PHASE_NAMES, TRACK_PHASES, TrackPhases
from ai_racing.simulation import CenterlineReference, PointMass
from ai_racing.simulation.racing_env import RacingEnv
from ai_racing.tracks import circle, oval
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


@pytest.mark.parametrize(("rate", "kl", "expected"), [
    (0.001, 0.003, 0.002),
    (0.001, 0.03, 0.0005),
    (0.002, 0.003, 0.003),
    (0.0006, 0.03, 0.0004),
    (0.004, 0.01, 0.003),
])
def test_adaptive_learning_rate_with_custom_settings(rate: float, kl: float, expected: float) -> None:
    assert _adapt_learning_rate(
        rate, kl, 0.01, lr_update_ratio=2.0, min_lr=0.0004, max_lr=0.003,
    ) == pytest.approx(expected)


def test_episode_metrics_average_per_step_values_across_finished_episodes() -> None:
    env = RacingEnv(circle(), PointMass(), num_envs=3, controller_dt=0.1, start_speed=18, episode_seconds=1)
    state = env.reset()
    state.update({
        "reward": state["speed_mps"].new_zeros((3, 1)),
        "done": torch.tensor([[True], [True], [False]]),
        "episode_steps": torch.tensor([2, 10, 0]),
        "episode_return": state["speed_mps"].new_tensor([8, 30, 900]),
        "station": state["episode_start"] + state["station"].new_tensor([12, 20, 900]),
    })

    metrics = _rollout_metrics(state, env.controller_dt)

    assert metrics["episode/count"].item() == 2
    assert metrics["episode/reward_per_step"].item() == pytest.approx((8 / 2 + 30 / 10) / 2)
    assert metrics["episode/progress_m_per_step"].item() == pytest.approx((12 / 2 + 20 / 10) / 2)
    assert metrics["episode/length_seconds"].item() == pytest.approx(0.6)


def test_deterministic_evaluation_counts_clean_laps_and_times_finishers() -> None:
    radius, speed, dt = 10.0, 8.0, 0.1
    track = circle(radius=radius, track_width=4).to(dtype=torch.float32)
    vehicle = PointMass(dt=dt)
    env = RacingEnv(track, vehicle, num_envs=3, controller_dt=dt, start_speed=speed, episode_seconds=20)
    # Rotate the velocity by one chord per step to follow the circle at constant speed.
    angle = 2 * math.atan(speed * dt / (2 * radius))
    force = vehicle.mass * speed / dt
    follow_circle = (force * (math.cos(angle) - 1) / vehicle.max_fx, force * math.sin(angle) / vehicle.max_fy)
    actions = torch.tensor([follow_circle, follow_circle, (0.0, 0.0)])

    class FixedActions:
        def get_dist(self, observations):
            return SimpleNamespace(deterministic_sample=actions.to(observations["observation"]))

    rng_state = torch.random.get_rng_state()
    metrics = _evaluate_policy(FixedActions(), env)
    assert metrics["eval/clean_lap_rate"] == pytest.approx(2 / 3)
    assert metrics["eval/median_lap_time_seconds"] == pytest.approx(2 * math.pi * radius / speed, abs=dt)
    assert _evaluate_policy(FixedActions(), env) == metrics
    torch.testing.assert_close(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize("has_track_station", [True, False])
@pytest.mark.parametrize("explicit_checkpoint", [True, False])
def test_ppo_playback_uses_the_optimized_line_for_plots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_track_station: bool, explicit_checkpoint: bool,
) -> None:
    track = circle(radius=10, track_width=4).to(dtype=torch.float32)
    checkpoint = tmp_path / "policy.pt"
    controller = PPOController(track, 12000, 24000, hidden_size=8, configuration={"track": "circle", "start_speed": 12})
    controller.save(checkpoint)

    stations = torch.arange(64) * (track.lap_length / 64)
    section = track.sample(stations)
    phase = 2 * torch.pi * stations / track.lap_length
    positions = torch.lerp(section.center, section.left, (0.5 + 0.25 * phase.cos())[:, None])
    speeds = 32 + 8 * phase.sin()
    line = tmp_path / "racing_line.csv"
    columns = ["x_m", "y_m", "speed_mps"]
    values = [positions, speeds]
    if has_track_station:
        columns.append("track_station_m")
        values.append(stations)
    with line.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(torch.column_stack(values).tolist())
    (tmp_path / "summary.json").write_text(json.dumps({
        "format": PLAN_FORMAT, "track": "circle", "vehicle": {"mass_kg": 1500},
    }), encoding="utf-8")

    plotted = []

    def capture_plot(_output, _args, run, rollout, _ffmpeg):
        reference = run.plot_reference
        plotted.append(reference)
        run_name = tmp_path.name if explicit_checkpoint else "latest"
        assert run.label == f"ppo ({run_name})"
        assert run.simulation.controller.longitudinal_gain == 1.0
        assert rollout.speed[0] == pytest.approx(14)
        assert rollout.lap_length == pytest.approx(track.lap_length.item())
        assert rollout.cross_track_error[0] == pytest.approx(0)
        if has_track_station:
            expected = np.interp(rollout.progress, stations.numpy(), speeds.numpy(), period=rollout.lap_length)
        else:
            line_length = reference.path.lap_length
            line_stations = line_length.new_tensor(rollout.progress) * (line_length / rollout.lap_length)
            expected = reference.path.sample_speed(line_stations)[0].numpy()
        np.testing.assert_allclose(rollout.target_speeds, expected)
        assert np.ptp(rollout.target_speeds) > 0

    output = tmp_path / "play"
    monkeypatch.setattr(play, "_render", capture_plot)
    monkeypatch.setattr(play, "load_track", lambda _: track)
    monkeypatch.setattr(play.shutil, "which", lambda _: "ffmpeg")
    argv = [
        "play.py", "--controller", "ppo", "--reference", "opt",
        "--racing-line", str(tmp_path), "--speed", "14", "--longitudinal-gain", "1.0", "--output-dir", str(output),
    ]
    if explicit_checkpoint:
        argv.extend(["--checkpoint", str(checkpoint)])
    else:
        monkeypatch.setattr(play, "LATEST_PPO_CHECKPOINT", checkpoint)
    monkeypatch.setattr(sys, "argv", argv)

    assert play.main() == 0

    reference, = plotted
    sample = reference.sample(stations.new_zeros(()))
    torch.testing.assert_close(sample["position"], positions[0])
    assert sample["speed"].item() == 32
    assert reference.path.lap_length.item() < track.lap_length.item()
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["target_speed_mps"] == 12
    assert metrics["configuration"]["start_speed_mps"] == pytest.approx(14)
    assert metrics["configuration"]["reference"] == "opt"
    assert metrics["configuration"]["rollout_reference"] == "centerline"
    assert metrics["configuration"]["racing_line"] == str(line)
    assert metrics["configuration"]["vehicle_mass_kg"] == 800
    assert metrics["configuration"]["longitudinal_gain"] == 1.0
    telemetry = np.genfromtxt(output / "telemetry.csv", delimiter=",", names=True)
    assert telemetry["speed_mps"][0] == pytest.approx(14)
    assert telemetry["reference_speed_mps"][0] == pytest.approx(32)
    assert np.ptp(telemetry["reference_speed_mps"]) > 0


@pytest.mark.parametrize(("use_reset_line", "use_progress_line"), [(True, True), (True, False), (False, True)])
def test_training_selects_reset_and_progress_lines_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_reset_line: bool, use_progress_line: bool,
) -> None:
    track = circle(radius=50, track_width=20, samples=32)
    stations = track.knot_stations[:-1]
    reference = CenterlineReference(track, 27).sample(stations)
    starts = torch.column_stack((0.94 * reference["position"], reference["speed"], stations, reference["yaw"]))
    reset_path = tmp_path / "starts.csv"
    np.savetxt(reset_path, starts.numpy(), delimiter=",", comments="", header="x_m,y_m,speed_mps,track_station_m,yaw_rad")
    progress_path = tmp_path / "progress.csv"
    progress_points = 1.08 * reference["position"].roll(-8, dims=0)
    np.savetxt(progress_path, torch.column_stack((progress_points, torch.zeros_like(stations))).numpy(),
               delimiter=",", comments="", header="x_m,y_m,speed_mps")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"train": {
        "reset_racing_line": reset_path.name if use_reset_line else None,
        "progress_racing_line": progress_path.name if use_progress_line else None,
    }}), encoding="utf-8")

    def check_environment(controller, env, settings, log_metrics, **kwargs):
        before = env.reset()
        expected_speed = 27.0 if use_reset_line else 18.0
        expected_radius = 47.0 if use_reset_line else 50.0
        torch.testing.assert_close(before["speed_mps"], torch.full_like(before["speed_mps"], expected_speed))
        radius = before["position"].norm(dim=-1)
        torch.testing.assert_close(radius, torch.full_like(radius, expected_radius), atol=2e-4, rtol=0)
        after = env.step(before.set("action", torch.zeros_like(before["position"])))["next"]
        if use_progress_line:
            torch.testing.assert_close(env.racing_line.sample_center(0), progress_points[0].to(radius))
            racing_center = env.racing_line.sample_center(before["racing_station"])
            tangent = env.racing_line.sample_center(before["racing_station"], derivative=1)
            along_line = ((before["position"] - racing_center) * tangent).sum(dim=-1)
            torch.testing.assert_close(along_line, torch.zeros_like(along_line), atol=1e-4, rtol=0)
            key = "racing_station"
        else:
            assert "racing_station" not in before
            key = "station"
        expected_reward = (after[key] - before[key]) / (50 * env.controller_dt)
        torch.testing.assert_close(after["reward_terms", "progress"], expected_reward)
        return {"frames": 0}

    output = tmp_path / "training"
    monkeypatch.setattr(train, "train_ppo", check_environment)
    monkeypatch.setattr(train, "load_track", lambda _: track)
    monkeypatch.setattr(train, "LATEST_PPO_CHECKPOINT", tmp_path / "latest.pt")
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", str(config), "--num-envs", "4", "--eval-interval", "0",
        "--wandb-mode", "disabled", "--output-dir", str(output),
    ])
    assert train.main() == 0
    saved = read_ppo_checkpoint(output / "policy.pt")["configuration"]
    assert saved["reset_racing_line"] == (str(reset_path) if use_reset_line else None)
    assert saved["progress_racing_line"] == (str(progress_path) if use_progress_line else None)


def test_training_publishes_policy_and_playback_uses_saved_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    latest = tmp_path / "latest.pt"
    plan_dir = tmp_path / "plan"
    plan_dir.mkdir()
    plan_csv = plan_dir / "racing_line.csv"
    track = load_track("oval").to(dtype=torch.float32)
    stations = track.lap_length * torch.tensor([0.0, 0.25, 0.5, 0.75])
    reference = CenterlineReference(track, 32).sample(stations)
    plan_samples = torch.column_stack((reference["position"], reference["speed"], stations, reference["yaw"]))
    with plan_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("x_m", "y_m", "speed_mps", "track_station_m", "yaw_rad"))
        writer.writerows(plan_samples.tolist())
    (plan_dir / "summary.json").write_text(json.dumps({"format": PLAN_FORMAT, "track": "oval"}), encoding="utf-8")
    phase_file = plan_dir / TRACK_PHASES
    phases = TrackPhases(
        np.linspace(0, track.lap_length.item(), 5), np.arange(4), np.array([True, False, True, False]),
    )
    phases.save(phase_file)
    config = tmp_path / "config.yaml"
    config.write_text(
        "shared:\n  mass: 900\n  min_fx: -18000\ntrain:\n  racing_line: plan\n  reset_speed_reduction: 10\n"
        "  hidden_size: 8\n  command_smoothing: 0.2\n  reset_from_buffer: true\n"
        "  lr_update_ratio: 2.5\n  min_lr: 0.0002\n  max_lr: 0.0009\n"
        "  entropy_coef: 0.03\n  clip_param: 0.15\n  max_grad_norm: 0.75\n"
        "  use_clipped_value_loss: false\n  value_loss_coef: 0.6\n"
        "  eval_interval: 2\n  eval_episodes: 2\n  eval_init_speed: 12.5\n  episode_seconds: [0.9, 1.1]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(train, "LATEST_PPO_CHECKPOINT", latest)
    monkeypatch.setattr(play, "LATEST_PPO_CHECKPOINT", latest)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    initial_weights = {}
    logged_metrics = []
    train_ppo = train.train_ppo

    def capture_initial_weights(controller, env, settings, log_metrics, *, resume=None, evaluation_env=None, track_phases=None):
        initial_weights.update({key: param.clone() for key, param in controller.actor.state_dict().items()})
        state = env.reset()
        torch.testing.assert_close(state["speed_mps"], torch.full((2,), 22.0))
        if env.racing_line is not None:
            torch.testing.assert_close(state["position"], env.racing_line.sample_center(state["racing_station"]))
        else:
            assert "racing_station" not in state
        assert controller.longitudinal_gain == env.longitudinal_gain
        assert env.reset_from_buffer == controller.configuration["reset_from_buffer"]
        if evaluation_env is not None:
            assert evaluation_env is not env
            assert evaluation_env.batch_size.numel() == 1
            assert evaluation_env.racing_line is env.racing_line
            assert not evaluation_env.reset_from_buffer
            evaluation = evaluation_env.reset()
            origin = evaluation["station"].new_zeros(1)
            torch.testing.assert_close(evaluation["station"], origin)
            torch.testing.assert_close(evaluation["episode_start"], origin)
            torch.testing.assert_close(evaluation["position"], track.sample_center(origin))
            torch.testing.assert_close(evaluation["yaw"], env.reference.sample(origin)["yaw"])
            torch.testing.assert_close(evaluation["speed_mps"], origin.new_full((1,), 23.5))
            assert evaluation["episode_step_limit"].item() == math.ceil(1.1 / evaluation_env.controller_dt)
        minibatches = []
        normal_grid = torch.linspace(-8, 8, 1601, dtype=torch.float64)
        normal_weights = (-0.5 * normal_grid.square()).softmax(dim=0)

        def capture_metrics(metrics, frames):
            batch = torch.cat(minibatches)
            longitudinal, lateral = batch["scale"].mean(dim=0).tolist()
            assert metrics["ppo/mean_policy_std"] == pytest.approx((longitudinal + lateral) / 2)
            assert metrics["ppo/mean_policy_std_longitudinal"] == pytest.approx(longitudinal)
            assert metrics["ppo/mean_policy_std_lateral"] == pytest.approx(lateral)
            actions = (batch["loc"].double()[..., None] + batch["scale"].double()[..., None] * normal_grid).tanh()
            means = (actions * normal_weights).sum(dim=-1, keepdim=True)
            sample_std = ((actions - means).square() * normal_weights).sum(dim=-1).sqrt()
            std = sample_std.mean(dim=0)
            assert metrics["ppo/mean_policy_std_post_tanh"] == pytest.approx(std.mean().item(), abs=1e-6)
            assert metrics["ppo/mean_policy_std_post_tanh_longitudinal"] == pytest.approx(std[0].item(), abs=1e-6)
            assert metrics["ppo/mean_policy_std_post_tanh_lateral"] == pytest.approx(std[1].item(), abs=1e-6)
            stations = batch["station"].remainder(env.lap_length).numpy()
            segments = np.searchsorted(phases.edges[1:-1], stations, side="right")
            masks = [phases.phase_ids[segments] == index for index in range(4)] + [phases.braking[segments]]
            for phase, mask in zip((*PHASE_NAMES, "braking"), masks, strict=True):
                prefix = f"phase/{phase}"
                assert metrics[f"{prefix}/samples"] == mask.sum()
                if mask.any():
                    longitudinal_std, lateral_std = sample_std[mask].mean(dim=0).tolist()
                    assert metrics[f"{prefix}/mean_policy_std_post_tanh_longitudinal"] == pytest.approx(longitudinal_std)
                    assert metrics[f"{prefix}/mean_policy_std_post_tanh_lateral"] == pytest.approx(lateral_std)
                else:
                    assert f"{prefix}/mean_policy_std_post_tanh" not in metrics
            targets = batch["value_target"]
            residuals = targets - batch["state_value"]
            expected_variance = 1 - residuals.var(correction=0) / targets.var(correction=0)
            assert metrics["ppo/explained_variance"] == pytest.approx(expected_variance.item(), abs=1e-6)
            fx, fy = batch["next", "previous_action"].unbind(dim=-1)
            assert metrics["rollout/throttle_saturation_rate"] == pytest.approx((fx >= 0.95).float().mean().item())
            assert metrics["rollout/brake_saturation_rate"] == pytest.approx((fx <= -0.95).float().mean().item())
            assert metrics["rollout/lateral_saturation_rate"] == pytest.approx((fy.abs() >= 0.95).float().mean().item())
            assert 0 < metrics["ppo/actor_gradient_norm"] <= metrics["ppo/gradient_norm"]
            assert 0 < metrics["ppo/critic_gradient_norm"] <= metrics["ppo/gradient_norm"]
            minibatches.clear()
            logged_metrics.append(metrics)
            log_metrics(metrics, frames)

        loss_type = _ClipPPOLossWithKL if settings.desired_kl > 0 else ClipPPOLoss
        loss_forward = loss_type.forward

        def inspect_loss(loss_module, batch):
            minibatches.append(batch)
            assert loss_module.clip_epsilon.item() == pytest.approx(settings.clip_epsilon)
            if settings.use_clipped_value_loss:
                assert loss_module.clip_value.item() == pytest.approx(settings.clip_value)
            else:
                assert loss_module.clip_value is None
            return loss_forward(loss_module, batch)

        with monkeypatch.context() as loss_patch:
            loss_patch.setattr(loss_type, "forward", inspect_loss)
            return train_ppo(
                controller, env, settings, capture_metrics, resume=resume,
                evaluation_env=evaluation_env, track_phases=track_phases,
            )

    monkeypatch.setattr(train, "train_ppo", capture_initial_weights)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", str(config), "--vehicle", "realistic_point_mass", "--mass", "750",
        "--physics-dt", ".02", "--controller-dt", ".03", "--num-envs", "2", "--rollout-steps", "4",
        "--updates", "1", "--ppo-epochs", "1", "--num-mini-batches", "2", "--device", "auto",
        "--max-lr", "0.0004", "--clip-value", "1.2", "--use-clipped-value-loss", "--eval-init-speed", "23.5",
        "--wandb-mode", "disabled", "--output-dir", str(tmp_path / "train"),
    ])
    assert train.main() == 0
    metrics, = logged_metrics
    assert metrics["eval/clean_lap_rate"] == 0
    assert "eval/median_lap_time_seconds" not in metrics
    terms = [metrics[f"reward/{name}"] for name in (
        "progress", "lateral_offset", "off_track", "lap_completion", "command_smoothing",
    )]
    assert metrics["reward/command_smoothing"] < 0
    assert sum(terms) == pytest.approx(metrics["rollout/reward"], abs=1e-6)
    train_output = tmp_path / "train"
    assert latest.read_bytes() == (train_output / "policy.pt").read_bytes()
    assert (train_output / "config.yaml").read_bytes() == config.read_bytes()
    assert (train_output / TRACK_PHASES).read_bytes() == phase_file.read_bytes()
    train_settings = yaml.safe_load((train_output / "resolved_config.yaml").read_text(encoding="utf-8"))["train"]
    assert train_settings["mass"] == 750
    assert train_settings["min_fx"] == -18000
    assert train_settings["updates"] == 1
    assert train_settings["episode_seconds"] == [0.9, 1.1]
    assert train_settings["hidden_size"] == 8
    assert train_settings["device"] == "cpu"
    assert train_settings["racing_line"] == str(plan_csv)
    assert train_settings["reset_racing_line"] == train_settings["progress_racing_line"] == str(plan_csv)
    assert train_settings["phase_plan"] == str(plan_csv)
    assert train_settings["reset_speed_reduction"] == 10
    assert train_settings["reset_from_buffer"] is True
    assert train_settings["longitudinal_gain"] == 1.15
    assert "eval_episodes" not in train_settings
    ppo_settings = {
        "entropy_coef": 0.03, "clip_epsilon": 0.15, "clip_value": 1.2, "max_grad_norm": 0.75,
        "lr_update_ratio": 2.5, "min_lr": 0.0002, "max_lr": 0.0004,
        "use_clipped_value_loss": True, "value_loss_coef": 0.6, "eval_interval": 2, "eval_init_speed": 23.5,
    }
    assert {key: train_settings[key] for key in ppo_settings} == ppo_settings

    controller = PPOController(track, 12000, 24000)
    saved = read_ppo_checkpoint(latest)
    assert saved["version"] == 4
    assert metrics["ppo/desired_kl"] == 0.01
    assert metrics["ppo/kl"] > 0
    assert 0 <= metrics["ppo/value_clip_fraction"] <= 1
    assert ppo_settings["min_lr"] <= metrics["ppo/learning_rate"] <= ppo_settings["max_lr"]
    assert metrics["ppo/learning_rate"] == saved["training"]["optimizer"]["param_groups"][0]["lr"]
    assert saved["configuration"]["num_mini_batches"] == 2
    assert saved["configuration"]["min_fx"] == -18000
    assert saved["configuration"]["device"] == "cpu"
    assert saved["configuration"]["command_smoothing"] == 0.2
    assert saved["configuration"]["longitudinal_gain"] == 1.15
    assert saved["configuration"]["racing_line"] == str(plan_csv)
    assert saved["configuration"]["reset_speed_reduction"] == 10
    assert {key: saved["configuration"][key] for key in ppo_settings} == ppo_settings
    assert any(not torch.equal(param, saved["actor"][key]) for key, param in initial_weights.items())
    controller.load(latest)
    assert controller.hidden_size == 8
    reference = CenterlineReference(track, 18)
    observations = reference.initial_state(torch.zeros((2, 3)))
    force = controller.step(observations)
    assert force.shape == (2, 3, 2)
    assert (force.abs() <= controller.force_scale).all()
    torch.testing.assert_close(force, controller.step(observations), atol=0, rtol=0)

    play_config = tmp_path / "play.yaml"
    play_config.write_text("play:\n  controller: ppo\n  device: auto\n  num_laps: 2\n  render: true\n", encoding="utf-8")
    play_output = tmp_path / "play"
    monkeypatch.setattr(play, "load_track", lambda _: oval(15, 10, track_width=4))
    monkeypatch.setattr(sys, "argv", [
        "play.py", "--config", str(play_config), "--num_laps", "1", "--no-render", "--output-dir", str(play_output),
    ])
    assert play.main() == 0
    settings = json.loads((play_output / "metrics.json").read_text())["configuration"]
    assert settings["checkpoint"] == str(latest)
    assert settings["track"] == "oval"
    assert settings["vehicle"] == "realistic_point_mass"
    assert settings["vehicle_mass_kg"] == 750
    assert settings["min_fx_n"] == -18000
    assert settings["physics_dt_s"] == 0.02
    assert settings["controller_dt_s"] == 0.03
    assert settings["num_laps"] == 1
    assert settings["device"] == "cpu"
    assert (play_output / "config.yaml").read_bytes() == play_config.read_bytes()
    play_settings = yaml.safe_load((play_output / "resolved_config.yaml").read_text(encoding="utf-8"))["play"]
    assert play_settings["num_laps"] == 1
    assert play_settings["device"] == "cpu"
    assert play_settings["render"] is False
    assert play_settings["checkpoint"] == str(latest)
    assert play_settings["mass"] == 750
    assert play_settings["controller_dt"] == 0.03
    assert play_settings["longitudinal_gain"] == 1.15
    assert (play_output / "telemetry.csv").is_file()
    assert (play_output / "controls.csv").is_file()

    legacy = tmp_path / "legacy.pt"
    controller.configuration.pop("num_mini_batches")
    controller.configuration.pop("longitudinal_gain")
    controller.configuration.pop("min_fx")
    controller.configuration.pop("reset_racing_line")
    controller.configuration.pop("progress_racing_line")
    controller.configuration["clip_param"] = controller.configuration.pop("clip_epsilon")
    controller.configuration.pop("clip_value")
    controller.configuration["minibatch_size"] = 4
    controller.configuration["episode_seconds"] = 1.0
    controller.configuration["eval_episodes"] = 16
    legacy_defaults = {
        "lr_update_ratio": 1.5, "min_lr": 1e-5, "max_lr": 1e-2,
        "max_grad_norm": 1.0, "use_clipped_value_loss": True, "value_loss_coef": 1.0,
        "eval_interval": 100, "eval_init_speed": 18.0,
    }
    for name in legacy_defaults:
        controller.configuration.pop(name)
    controller.save(legacy)
    controller.load(legacy)
    assert controller.longitudinal_gain == 1.0
    for name, options, mass, overrides in (
        ("resumed", ["--resume", "--clip-epsilon", "0.25", "--no-use-clipped-value-loss"], 750,
         {"clip_epsilon": 0.25, "use_clipped_value_loss": False}),
        ("selected", ["--checkpoint", str(legacy), "--mass", "800", "--no-reset-from-buffer",
                      "--no-progress-racing-line"], 800,
         {**legacy_defaults, "clip_value": 0.15}),
    ):
        monkeypatch.setattr(sys, "argv", [
            "train.py", *options, "--updates", "1", "--learning-rate", "0.0001", "--desired-kl", "0",
            "--eval-interval", "0", "--wandb-mode", "disabled", "--output-dir", str(tmp_path / name),
        ])
        assert train.main() == 0
        output = tmp_path / name
        assert not (output / "config.yaml").exists()
        resumed_settings = yaml.safe_load((output / "resolved_config.yaml").read_text(encoding="utf-8"))["train"]
        assert resumed_settings["checkpoint"] == str(latest if name == "resumed" else legacy)
        assert resumed_settings["mass"] == mass
        assert resumed_settings["reset_from_buffer"] == (name == "resumed")
        assert resumed_settings["reset_racing_line"] == str(plan_csv)
        assert resumed_settings["progress_racing_line"] == (str(plan_csv) if name == "resumed" else None)
        continued = read_ppo_checkpoint(latest)
        assert all(torch.equal(param, initial_weights[key]) for key, param in saved["actor"].items())
        assert any(not torch.equal(param, initial_weights[key]) for key, param in continued["actor"].items())
        assert continued["configuration"]["track"] == "oval"
        assert continued["configuration"]["mass"] == mass
        assert continued["configuration"]["episode_seconds"] == ([0.9, 1.1] if name == "resumed" else 1.0)
        assert continued["configuration"]["num_mini_batches"] == 2
        assert continued["configuration"]["min_fx"] == (-18000 if name == "resumed" else -12000)
        assert continued["configuration"]["longitudinal_gain"] == (1.15 if name == "resumed" else 1.0)
        assert {key: continued["configuration"][key] for key in ppo_settings} == {
            **ppo_settings, **overrides, "eval_interval": 0,
        }
        assert "eval/clean_lap_rate" not in logged_metrics[-1]
        assert ("ppo/value_clip_fraction" in logged_metrics[-1]) == continued["configuration"]["use_clipped_value_loss"]
        assert continued["training"]["frames"] == 16
        optimizer = continued["training"]["optimizer"]
        assert optimizer["param_groups"][0]["lr"] == 0.0001
        expected_steps = 4 if name == "resumed" else 2
        assert all(state["step"].item() == expected_steps for state in optimizer["state"].values())
