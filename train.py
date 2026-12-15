"""Train a racing controller on a batch of simulated vehicles."""

import argparse
import logging
import math
import os
import shutil
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import torch

from ai_racing.config import parse_config_args, resolve_device, save_run_config
from ai_racing.controllers import PPO_CONTROLLERS, PPORNNController
from ai_racing.controllers.ppo import DEFAULT_LONGITUDINAL_GAIN, LATEST_PPO_CHECKPOINT, PPO_RUNS, read_ppo_checkpoint
from ai_racing.controllers.ppo_rnn import LATEST_PPO_RNN_CHECKPOINT, PPO_RNN_RUNS
from ai_racing.experiments.ppo import PPOTraining, train_ppo
from ai_racing.logging import configure_logging
from ai_racing.planning.artifacts import PLAN_CSV, plan_csv_path, read_plan_reset_samples, read_plan_summary
from ai_racing.planning.track_phases import TRACK_PHASES, TrackPhases, build_track_phases, track_phases_path
from ai_racing.simulation import CenterlineSimulation, PointMass
from ai_racing.simulation.point_mass import POINT_MASS_MODELS
from ai_racing.simulation.racing_env import RacingEnv
from ai_racing.tracks import load_racing_line
from ai_racing.tracks.catalog import load_track, track_csv_path

logger = logging.getLogger(__name__)


class _SharedClipParam(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        namespace.clip_epsilon = values
        namespace.clip_value = values


def main() -> int:
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--controller", choices=(*PPO_CONTROLLERS, "stanley"))
    selection, remaining = selector.parse_known_args()
    if selection.controller == "stanley":
        from tune_stanley import main as tune_stanley

        return tune_stanley(remaining)
    return _train_ppo()


def _train_ppo() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="For Stanley tuning options, run %(prog)s --controller stanley --help.",
    )
    vehicle_defaults = PointMass()
    training_defaults = asdict(PPOTraining())
    defaults = {
        "track": "spielberg", "vehicle": "point_mass", "mass": vehicle_defaults.mass,
        "max_fx": vehicle_defaults.max_fx, "min_fx": None, "max_fy": vehicle_defaults.max_fy,
        "physics_dt": vehicle_defaults.dt,
        "controller_dt": CenterlineSimulation.DEFAULT_CONTROLLER_DT, "start_speed": 18.0,
        "episode_seconds": list(RacingEnv.DEFAULT_EPISODE_SECONDS),
        "command_smoothing": RacingEnv.DEFAULT_COMMAND_SMOOTHING, "num_envs": 64, "hidden_size": 64,
        "longitudinal_gain": DEFAULT_LONGITUDINAL_GAIN,
        "reset_speed_reduction": RacingEnv.RESET_SPEED_REDUCTION,
        "reset_from_buffer": False,
        "eval_start_fraction": 0.0,
        **training_defaults,
    }
    parser.add_argument("--track", help="Preset, bundled circuit, or track CSV.")
    parser.add_argument("--controller", choices=PPO_CONTROLLERS, default="ppo")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False,
                        help="Continue training from the selected controller's latest checkpoint.")
    parser.add_argument("--checkpoint", type=Path, help="Continue training from this PPO checkpoint.")
    parser.add_argument("--vehicle", choices=POINT_MASS_MODELS)
    parser.add_argument("--mass", type=float, help="Vehicle mass in kg.")
    parser.add_argument("--max-fx", type=float, help="Forward force limit in N.")
    parser.add_argument(
        "--min-fx", type=float, help="Braking force limit in N (negative, defaults to saved value or -max-fx).",
    )
    parser.add_argument("--max-fy", type=float, help="Lateral force limit in N.")
    parser.add_argument("--physics-dt", type=float, help="Physics step in seconds.")
    parser.add_argument("--controller-dt", type=float, help="Controller update period in seconds.")
    parser.add_argument("--start-speed", type=float, help="Starting speed in m/s when no planned speed is available.")
    parser.add_argument(
        "--racing-line", type=Path, help="Use one saved plan or CSV for both episode starts and progress reward.",
    )
    parser.add_argument("--reset-racing-line", type=Path, help="Saved plan directory or CSV for episode starts.")
    parser.add_argument(
        "--no-reset-racing-line", dest="reset_racing_line", action="store_const", const=False,
        help="Sample episode starts from the centerline.",
    )
    parser.add_argument("--progress-racing-line", type=Path, help="Saved plan directory or CSV for progress reward.")
    parser.add_argument(
        "--no-progress-racing-line", dest="progress_racing_line", action="store_const", const=False,
        help="Measure progress reward along the centerline.",
    )
    parser.add_argument(
        "--phase-plan", type=Path,
        help="Saved plan for phase diagnostics. Defaults to the reset plan, progress plan, or the track's latest plan.",
    )
    parser.add_argument("--reset-speed-reduction", type=float, help="Speed to subtract from reference-lap starts in m/s.")
    parser.add_argument(
        "--reset-from-buffer", action=argparse.BooleanOptionalAction,
        help="Mix successful on-track states from the latest PPO rollout with configured training starts.",
    )
    parser.add_argument(
        "--episode-seconds", type=float, nargs="+", metavar="SECONDS",
        help="Two bounds for a uniform timeout per episode, or one value for a fixed timeout.",
    )
    parser.add_argument(
        "--longitudinal-gain", type=float,
        help="Multiplier on PPO throttle and brake before clipping (default for fresh training: 1.15).",
    )
    parser.add_argument(
        "--command-smoothing", type=float,
        help="Penalty weight on squared changes in normalized force commands after gain and clipping.",
    )
    parser.add_argument("--device", default="cpu", help="PyTorch device for physics and PPO, such as auto or cuda:0.")
    parser.add_argument("--cpu-threads", type=int, default=1, help="PyTorch thread count for CPU training.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for PPO and environment resets.")
    parser.add_argument("--num-envs", type=int, help="Number of independent cars in the device batch.")
    parser.add_argument("--hidden-size", type=int, help="Width of the actor and critic hidden layers.")
    parser.add_argument("--updates", type=int, help="Number of additional rollout and update cycles (default: 200).")
    parser.add_argument("--rollout-steps", type=int, help="Control steps per car collected before each PPO update.")
    parser.add_argument(
        "--num-mini-batches", type=int,
        help="Number of minibatches per PPO epoch. Recurrent minibatches contain whole per-car sequences.",
    )
    parser.add_argument("--ppo-epochs", type=int, help="Passes over each rollout.")
    parser.add_argument("--learning-rate", type=float, help="Initial PPO learning rate.")
    parser.add_argument("--desired-kl", type=float, help="Target PPO KL divergence. Use 0 for a fixed learning rate.")
    parser.add_argument(
        "--lr-update-ratio", type=float, help="Factor by which PPO multiplies or divides the adaptive learning rate.",
    )
    parser.add_argument("--min-lr", type=float, help="Minimum adaptive PPO learning rate.")
    parser.add_argument("--max-lr", type=float, help="Maximum adaptive PPO learning rate.")
    parser.add_argument("--gamma", type=float, help="Reward discount per control step.")
    parser.add_argument("--gae-lambda", type=float)
    parser.add_argument("--clip-epsilon", type=float, help="Clip range around 1 for actor probability ratios.")
    parser.add_argument("--clip-value", type=float, help="Clip range around rollout value predictions for the critic.")
    parser.add_argument("--clip-param", type=float, action=_SharedClipParam, default=argparse.SUPPRESS,
                        help="Legacy setting that applies the same clip range to the actor and critic.")
    parser.add_argument("--use-clipped-value-loss", action=argparse.BooleanOptionalAction,
                        help="Clip value prediction updates in the critic loss (enabled by default).")
    parser.add_argument("--value-loss-coef", type=float, help="Weight of the squared-error critic loss.")
    parser.add_argument("--entropy-coef", type=float, help="Policy entropy bonus weight. Use 0 to disable the bonus.")
    parser.add_argument("--max-grad-norm", type=float, help="Maximum gradient norm for each of the actor and critic.")
    parser.add_argument("--eval-interval", type=int, help="PPO updates between deterministic evaluations. Use 0 to disable.")
    parser.add_argument("--eval-init-speed", type=float, help="Initial speed for the evaluation lap in m/s (default: 18).")
    parser.add_argument(
        "--eval-start-fraction", type=float,
        help="Fraction of training resets that use the evaluation start position and initial speed (default: 0).",
    )
    parser.add_argument("--eval-episodes", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--wandb-project", default="ai-racing", help="Weights & Biases project name.")
    parser.add_argument("--wandb-entity", help="Weights & Biases team or user name.")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"],
                        default=os.environ.get("WANDB_MODE", "offline"))
    parser.add_argument(
        "--output-dir", type=Path, help="New run directory. Defaults to runs/training/<controller>/<run>.",
    )
    args = parse_config_args(parser, "train")
    # Accept the former evaluation count in existing command lines and YAML files.
    vars(args).pop("eval_episodes", None)

    configure_logging()
    controller_type = PPO_CONTROLLERS[args.controller]
    recurrent = controller_type is PPORNNController
    runs_dir, latest_checkpoint = (
        (PPO_RNN_RUNS, LATEST_PPO_RNN_CHECKPOINT) if recurrent else (PPO_RUNS, LATEST_PPO_CHECKPOINT)
    )
    try:
        resume_path = args.checkpoint or (latest_checkpoint if args.resume else None)
        saved = (
            read_ppo_checkpoint(resume_path.expanduser(), architecture=controller_type.architecture)
            if resume_path is not None else None
        )
        saved_settings = {"longitudinal_gain": 1.0, **saved["configuration"]} if saved is not None else {}
        resume_state = None
        if saved is not None:
            if args.hidden_size is not None and args.hidden_size != saved["hidden_size"]:
                raise ValueError(f"The checkpoint requires --hidden-size {saved['hidden_size']}.")
            args.hidden_size = saved["hidden_size"]
            resume_state = saved.get("training", {"frames": saved_settings.get("total_frames", 0)})
            shared_clip = saved_settings.get("clip_param", saved_settings.get("clip_epsilon"))
            if shared_clip is not None:
                saved_settings.setdefault("clip_epsilon", shared_clip)
                saved_settings.setdefault("clip_value", shared_clip)
            if "num_mini_batches" not in saved_settings and "minibatch_size" in saved_settings:
                size = saved_settings["minibatch_size"]
                frames = saved_settings.get("frames_per_batch")
                if frames is None:
                    frames = saved_settings.get("num_envs", defaults["num_envs"]) * saved_settings.get(
                        "rollout_steps", defaults["rollout_steps"],
                    )
                saved_settings = {**saved_settings, "num_mini_batches": (frames + size - 1) // size}
        for name in ("reset_racing_line", "progress_racing_line"):
            path = getattr(args, name)
            if path is None:
                path = args.racing_line or saved_settings.get(name, saved_settings.get("racing_line"))
            setattr(args, name, plan_csv_path(Path(path).expanduser()).resolve() if path else None)
        reset_line_path, progress_line_path = args.reset_racing_line, args.progress_racing_line
        args.racing_line = reset_line_path if reset_line_path == progress_line_path else None
        if args.track is None and saved_settings.get("track") is None:
            for path in (reset_line_path, progress_line_path):
                plan_summary = read_plan_summary(path) if path is not None else None
                if plan_summary is not None:
                    args.track = plan_summary["track"]
                    break
        reset_samples = reset_racing_line = None
        if reset_line_path is not None:
            samples = read_plan_reset_samples(reset_line_path)
            if samples is None:
                reset_racing_line = load_racing_line(reset_line_path)
            else:
                reset_samples = torch.from_numpy(samples)
        progress_racing_line = None
        if progress_line_path is not None:
            progress_racing_line = reset_racing_line if progress_line_path == reset_line_path else None
            if progress_racing_line is None:
                progress_racing_line = load_racing_line(progress_line_path, include_speed=False)
        for name, default in defaults.items():
            if getattr(args, name) is None:
                setattr(args, name, saved_settings.get(name, default) if name != "updates" else default)
        if isinstance(args.episode_seconds, list) and len(args.episode_seconds) == 1:
            args.episode_seconds = args.episode_seconds[0]
        settings = PPOTraining(**{name: getattr(args, name) for name in training_defaults})
        for name in ("num_envs", "hidden_size", "cpu_threads"):
            if getattr(args, name) < 1:
                raise ValueError(f"{name} must be positive.")
        frames_per_batch = settings.frames_per_batch(args.num_envs, recurrent=recurrent)
        device = resolve_device(args.device)
        args.device = str(device)
        if device.type == "cpu":
            torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(args.seed)

        track = load_track(args.track)
        if args.phase_plan is None and args.track == saved_settings.get("track") and saved_settings.get("phase_plan"):
            saved_phase_plan = Path(saved_settings["phase_plan"])
            if saved_phase_plan.is_file():
                args.phase_plan = saved_phase_plan
        args.phase_plan = _resolve_phase_plan(args.track, args.phase_plan, reset_line_path or progress_line_path)
        phase_path = track_phases_path(args.phase_plan) if args.phase_plan is not None else None
        if phase_path is not None and phase_path.is_file():
            phases = TrackPhases.load(phase_path)
            if not math.isclose(phases.edges[-1], track.lap_length.item(), rel_tol=1e-6, abs_tol=1e-3):
                raise ValueError(f"Track phases in {phase_path} have a different lap length from {args.track}.")
        else:
            phases = build_track_phases(track, args.phase_plan)
        track = track.to(device=device, dtype=torch.float32)
        vehicle = POINT_MASS_MODELS[args.vehicle](
            mass=args.mass, max_fx=args.max_fx, min_fx=args.min_fx, max_fy=args.max_fy, dt=args.physics_dt,
        )
        args.min_fx = vehicle.min_fx
        env_options = dict(
            controller_dt=args.controller_dt, start_speed=args.start_speed,
            command_smoothing=args.command_smoothing, progress_racing_line=progress_racing_line,
            longitudinal_gain=args.longitudinal_gain,
        )
        env = RacingEnv(
            track, vehicle, num_envs=args.num_envs, episode_seconds=args.episode_seconds,
            reset_samples=reset_samples, reset_racing_line=reset_racing_line,
            reset_speed_reduction=args.reset_speed_reduction, reset_from_buffer=args.reset_from_buffer,
            eval_start_fraction=args.eval_start_fraction, eval_init_speed=settings.eval_init_speed, **env_options,
        )
        env.set_seed(args.seed)
        evaluation_env = None
        if settings.eval_interval:
            station = track.lap_length.new_zeros(1)
            start = env.reference.sample(station)
            speed = torch.full_like(station, settings.eval_init_speed)
            eval_samples = torch.column_stack((start["position"], speed, station, start["yaw"]))
            eval_seconds = args.episode_seconds
            if isinstance(eval_seconds, (list, tuple)):
                eval_seconds = max(eval_seconds)
            evaluation_env = RacingEnv(
                track, vehicle, num_envs=1, episode_seconds=eval_seconds, reset_samples=eval_samples, **env_options,
            )
        track_path = Path(args.track)
        configuration = {
            **{
                name: value for name, value in vars(args).items()
                if name not in {"config", "output_dir", "_config_contents"}
            },
            "track": str(track_path.resolve()) if track_path.is_file() else args.track,
            "racing_line": str(args.racing_line) if args.racing_line is not None else None,
            "reset_racing_line": str(reset_line_path) if reset_line_path is not None else None,
            "progress_racing_line": str(progress_line_path) if progress_line_path is not None else None,
            "phase_plan": str(args.phase_plan) if args.phase_plan is not None else None,
            "resume": saved is not None,
            "checkpoint": str(resume_path.expanduser().resolve()) if resume_path is not None else None,
            "frames_per_batch": frames_per_batch,
            "total_frames": frames_per_batch * settings.updates + (resume_state["frames"] if resume_state else 0),
        }
        controller = controller_type(
            track, vehicle.max_fx, vehicle.max_fy, min_fx=vehicle.min_fx,
            hidden_size=args.hidden_size, configuration=configuration,
        )
        if saved is not None:
            controller.restore(saved, configuration=configuration)
            logger.info("Resuming %s from %s", args.controller, resume_path)
        if args.output_dir is None:
            runs_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            output = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=runs_dir))
        else:
            output = args.output_dir
            output.mkdir(parents=True)
        phases.save(output / TRACK_PHASES)
        save_run_config(output, "train", args, checkpoint=configuration["checkpoint"])
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))

    logger.info("Training %s on %s with %d %s vehicles", args.controller, env.device, args.num_envs, args.vehicle)
    import wandb
    from dotenv import dotenv_values

    if args.wandb_mode == "online" and not os.environ.get("WANDB_API_KEY"):
        env_file = Path(__file__).resolve().with_name(".env")
        api_key = dotenv_values(env_file, interpolate=False).get("WANDB_API_KEY")
        if api_key:
            os.environ["WANDB_API_KEY"] = api_key
    with wandb.init(
        project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode,
        name=output.name, dir=output.resolve(), config=configuration,
    ) as run:
        training = train_ppo(
            controller, env, settings, lambda metrics, frames: run.log(metrics, step=frames), resume=resume_state,
            evaluation_env=evaluation_env, track_phases=phases,
        )
    checkpoint = output / "policy.pt"
    controller.save(checkpoint, training=training)
    latest_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=latest_checkpoint.parent) as directory:
        latest = Path(directory) / latest_checkpoint.name
        shutil.copyfile(checkpoint, latest)
        latest.replace(latest_checkpoint)
    logger.info("Updated the %s playback checkpoint at %s", args.controller, latest_checkpoint)
    print(checkpoint.resolve())
    return 0


def _resolve_phase_plan(track: str, explicit: Path | None, training_plan: Path | None) -> Path | None:
    if explicit is not None:
        path = plan_csv_path(explicit.expanduser()).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Expected a saved phase plan at {path}.")
    elif training_plan is not None:
        path = training_plan
    else:
        path = PPO_RUNS.parents[1] / "planning" / f"{Path(track).stem}_latest" / PLAN_CSV
        if not path.is_file():
            return None

    summary = read_plan_summary(path)
    if summary is not None and track_csv_path(summary["track"]).resolve() != track_csv_path(track).resolve():
        if explicit is not None:
            raise ValueError(f"Phase plan {path} is for {summary['track']}, not {track}.")
        return None
    return path


if __name__ == "__main__":
    raise SystemExit(main())
