"""Run and render a single-vehicle racing simulation."""

import argparse
import json
import logging
import math
import os
import shutil
import tempfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from ai_racing.config import parse_config_args, resolve_device, save_run_config
from ai_racing.controllers import Controller, PPOController, StanleyController
from ai_racing.controllers.ppo import LATEST_PPO_CHECKPOINT, read_ppo_checkpoint
from ai_racing.logging import configure_logging
from ai_racing.planning.artifacts import plan_csv_path, read_plan_speed_profile, read_plan_summary
from ai_racing.rendering.timeline import DEFAULT_CAMERA_WIDTH_M
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.simulation.point_mass import POINT_MASS_MODELS
from ai_racing.simulation.rollout import Rollout, record_rollout, save_rollout_csv
from ai_racing.tracks import Track, load_racing_line
from ai_racing.tracks.catalog import TRACK_DATA, load_track, track_csv_path

_ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("ai_racing.play")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = PointMass()
    parser.add_argument(
        "--track", help="Preset, bundled circuit, or track CSV. Defaults to the saved track or Spielberg.",
    )
    parser.add_argument("--controller", choices=["stanley", "ppo"], default="stanley")
    parser.add_argument("--vehicle", choices=POINT_MASS_MODELS, help="Defaults to the saved model or point_mass.")
    parser.add_argument("--mass", type=float, help="Vehicle mass in kg.")
    parser.add_argument("--max-fx", type=float, help="Forward force limit in N.")
    parser.add_argument(
        "--min-fx", type=float, help="Braking force limit in N (negative, defaults to saved value or -max-fx).",
    )
    parser.add_argument("--max-fy", type=float, help="Lateral force limit in N.")
    parser.add_argument(
        "--longitudinal-gain", type=float,
        help="Override the checkpoint's PPO throttle and brake gain before clipping.",
    )
    parser.add_argument("--checkpoint", type=Path, help="Saved checkpoint. PPO defaults to the latest trained policy.")
    parser.add_argument(
        "--reference", choices=["opt", "centerline"], default="centerline",
        help="Reference line for the plots and Stanley tracking.",
    )
    parser.add_argument("--racing-line", type=Path, help="Optimized reference CSV or saved plan directory.")
    parser.add_argument("--speed", type=float, help="Starting speed in m/s.")
    parser.add_argument("--num-laps", "--num_laps", type=int, default=1, help="Number of laps to complete (default: 1).")
    parser.add_argument("--device", default="cpu", help="PyTorch rollout device, such as auto or cuda:0.")
    parser.add_argument("--physics-dt", type=float, help="Physics step in seconds.")
    parser.add_argument(
        "--controller-dt", type=float,
        help="Controller update period in seconds.",
    )
    parser.add_argument(
        "--render", action=argparse.BooleanOptionalAction, default=True,
        help="Export PNG plots and an MP4 replay.",
    )
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate.")
    parser.add_argument("--playback-rate", type=float, default=8.0, help="Video speed multiplier.")
    parser.add_argument(
        "--camera-width", type=float, default=DEFAULT_CAMERA_WIDTH_M,
        help="Width of the overhead view in meters (default: %(default)g).",
    )
    parser.add_argument("--output-dir", type=Path, help="New output directory. Defaults to a run under runs/play.")
    args = parse_config_args(parser, "play")

    for name, value in (
        ("--playback-rate", args.playback_rate),
        ("--camera-width", args.camera_width),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{name} must be finite and positive.")
    if args.num_laps <= 0:
        parser.error("--num-laps must be positive.")
    if args.fps <= 0:
        parser.error("--fps must be positive.")
    if args.racing_line is not None and args.reference != "opt":
        parser.error("--racing-line requires --reference opt.")
    if args.longitudinal_gain is not None and args.controller != "ppo":
        parser.error("--longitudinal-gain requires --controller ppo.")
    ffmpeg = shutil.which("ffmpeg") if args.render else None
    if args.render and ffmpeg is None:
        parser.error("FFmpeg is required on PATH to encode the MP4.")

    configure_logging()
    try:
        device = resolve_device(args.device)
        args.device = str(device)
        ppo_checkpoint = None
        training = {}
        if args.controller == "ppo":
            if args.checkpoint is None:
                args.checkpoint = LATEST_PPO_CHECKPOINT
                if not args.checkpoint.is_file():
                    parser.error("No latest PPO checkpoint. Run train.py or supply --checkpoint PATH.")
            ppo_checkpoint = read_ppo_checkpoint(args.checkpoint)
            training = ppo_checkpoint["configuration"]
            if args.longitudinal_gain is None:
                args.longitudinal_gain = training.get("longitudinal_gain", 1.0)
        line_file = plan_csv_path(args.racing_line) if args.racing_line is not None else None
        plan_summary = read_plan_summary(line_file) if line_file is not None else None
        args.track = args.track or training.get("track") or (plan_summary["track"] if plan_summary else "spielberg")
        if args.reference == "opt" and line_file is None:
            track_file = track_csv_path(args.track)
            if track_file.resolve().parent == TRACK_DATA:
                line_file = TRACK_DATA / "racelines" / track_file.name
            if line_file is None or not line_file.is_file():
                parser.error("This track needs --racing-line PATH for an optimized reference.")

        track = load_track(args.track)
        track.to(device=device, dtype=torch.float32)
        line = load_racing_line(line_file).to(device=device, dtype=torch.float32) if line_file else None
        tracking_line = line if ppo_checkpoint is None else None
        fallback_speed = training.get("start_speed", 18.0)
        reference_speed = None if tracking_line is not None and tracking_line.has_speed_profile else fallback_speed
        reference = CenterlineReference(track, reference_speed, racing_line=tracking_line)
        plot_reference = reference
        if ppo_checkpoint is not None and line is not None:
            plot_speed = None if line.has_speed_profile else fallback_speed
            plot_reference = CenterlineReference(track, plot_speed, racing_line=line)
        vehicle_settings = plan_summary["vehicle"] if plan_summary and tracking_line is not None else {}
        args.vehicle = args.vehicle or training.get("vehicle") or vehicle_settings.get("model", "point_mass")
        mass = training.get("mass", vehicle_settings.get("mass_kg", defaults.mass))
        if ppo_checkpoint is None:
            controller = StanleyController(mass=mass)
            if args.checkpoint is not None:
                controller.load(args.checkpoint)
            mass = controller.mass
        physics_dt = args.physics_dt if args.physics_dt is not None else training.get("physics_dt", defaults.dt)
        controller_dt = args.controller_dt if args.controller_dt is not None else training.get(
            "controller_dt", CenterlineSimulation.DEFAULT_CONTROLLER_DT,
        )
        vehicle = POINT_MASS_MODELS[args.vehicle](
            mass=args.mass if args.mass is not None else mass,
            max_fx=args.max_fx if args.max_fx is not None else training.get(
                "max_fx", vehicle_settings.get("max_fx_n", defaults.max_fx),
            ),
            min_fx=args.min_fx if args.min_fx is not None else training.get(
                "min_fx", vehicle_settings.get("min_fx_n"),
            ),
            max_fy=args.max_fy if args.max_fy is not None else training.get(
                "max_fy", vehicle_settings.get("max_fy_n", defaults.max_fy),
            ),
            dt=physics_dt,
        )
        if ppo_checkpoint is None:
            controller.mass = vehicle.mass
        else:
            controller = PPOController(
                track, vehicle.max_fx, vehicle.max_fy, min_fx=vehicle.min_fx, hidden_size=ppo_checkpoint["hidden_size"],
            )
            controller.restore(
                ppo_checkpoint, configuration={**training, "longitudinal_gain": args.longitudinal_gain},
            )
        simulation = CenterlineSimulation(
            vehicle, controller, reference, controller_dt=controller_dt, start_speed=args.speed,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.output_dir is None:
        root = _ROOT / "runs" / "play"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        track_name = Path(args.track).stem
        output = Path(tempfile.mkdtemp(prefix=f"{stamp}-{track_name}-{args.controller}-", dir=root))
    else:
        output = args.output_dir
        try:
            output.mkdir(parents=True)
        except OSError as exc:
            parser.error(str(exc))

    save_run_config(
        output, "play", args, mass=vehicle.mass, max_fx=vehicle.max_fx, min_fx=vehicle.min_fx, max_fy=vehicle.max_fy,
        physics_dt=vehicle.dt, controller_dt=simulation.controller_dt, racing_line=line_file,
    )
    logger.info(
        "Recording %d lap(s) on %s at %g Hz physics and %g Hz control",
        args.num_laps, args.device, 1 / vehicle.dt, 1 / simulation.controller_dt,
    )
    rollout = record_rollout(simulation, num_laps=args.num_laps, record_controls=True)
    metrics = rollout.metrics()
    for lap_number, lap_time in enumerate(metrics["lap_times_s"], start=1):
        logger.info("Lap %d completed in %.2f s", lap_number, lap_time)
    if metrics["completed_laps"] < args.num_laps:
        logger.warning(
            "Stopped after %.2f simulated seconds with %d of %d laps completed",
            metrics["duration_s"], metrics["completed_laps"], args.num_laps,
        )
    metrics["configuration"] = {
        "track": args.track,
        "controller": args.controller,
        "vehicle": args.vehicle,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "vehicle_mass_kg": vehicle.mass,
        "max_fx_n": vehicle.max_fx,
        "min_fx_n": vehicle.min_fx,
        "max_fy_n": vehicle.max_fy,
        "start_speed_mps": float(rollout.speed[0]),
        "longitudinal_gain": args.longitudinal_gain,
        "physics_dt_s": vehicle.dt,
        "controller_dt_s": simulation.controller_dt,
        "reference": args.reference,
        "rollout_reference": "opt" if tracking_line is not None else "centerline",
        "racing_line": str(line_file) if line_file else None,
        "num_laps": args.num_laps,
        "device": args.device,
        "render": args.render,
        "video_fps": args.fps,
        "playback_rate": args.playback_rate,
        "camera_width_m": args.camera_width,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    plot_rollout = rollout
    if ppo_checkpoint is not None and line is not None and line.has_speed_profile:
        speed_profile = read_plan_speed_profile(line_file)
        if speed_profile is not None:
            stations, speeds = speed_profile.T
            plot_speeds = np.interp(rollout.progress, stations, speeds, period=rollout.lap_length)
        else:
            length = line.lap_length
            stations = length.new_tensor(rollout.progress) * (length / rollout.lap_length)
            plot_speeds = line.sample_speed(stations)[0].cpu().numpy()
        plot_rollout = replace(rollout, target_speed=plot_speeds)
    save_rollout_csv(output, plot_rollout)

    if ffmpeg is not None:
        _render(output, track, plot_reference, vehicle, controller, plot_rollout, args, ffmpeg)

    logger.info(
        "%d laps, peak cross-track error %.3f m, peak speed error %.3f m/s",
        metrics["completed_laps"], metrics["max_cross_track_error_m"], metrics["max_speed_error_mps"],
    )
    print(output.resolve())
    return 0


def _render(
    output: Path,
    track: Track,
    reference: CenterlineReference,
    vehicle: PointMass,
    controller: Controller,
    rollout: Rollout,
    args: argparse.Namespace,
    ffmpeg: str,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg

    from ai_racing.rendering.controller_overlays import make_controller_overlay
    from ai_racing.rendering.playback import save_plots, save_video

    app = pg.mkQApp("AI Racing Playback")
    length = reference.path.lap_length
    stations = torch.linspace(0, 1, 2049, device=length.device, dtype=length.dtype) * length
    line_samples = reference.sample(stations).select("position", "speed").cpu()
    line_xy = line_samples["position"].numpy()
    acceleration_limits = (vehicle.max_fx / vehicle.mass, vehicle.max_fy / vehicle.mass)
    acceleration_envelope = vehicle.acceleration_envelope(torch.linspace(0, 2 * math.pi, 181)).numpy()
    save_plots(
        output / "plots.png", track, line_xy if args.reference == "opt" else None, rollout,
        acceleration_limits=acceleration_limits, acceleration_envelope=acceleration_envelope,
    )
    logger.info("Encoding %g× playback", args.playback_rate)
    save_video(
        output / "rollout.mp4", track, line_xy, rollout,
        reference_speed=line_samples["speed"].numpy(),
        acceleration_limits=acceleration_limits,
        acceleration_envelope=acceleration_envelope,
        overlay=make_controller_overlay(controller, rollout),
        ffmpeg=ffmpeg, fps=args.fps, playback_rate=args.playback_rate, camera_width=args.camera_width,
    )
    app.quit()


if __name__ == "__main__":
    raise SystemExit(main())
