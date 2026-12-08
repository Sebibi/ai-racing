"""Run and render a single-vehicle racing simulation."""

import argparse
import json
import logging
import math
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import torch

from ai_racing.controllers import StanleyController
from ai_racing.logging import configure_logging
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.simulation.rollout import record_rollout
from ai_racing.tracks import circle, load_csv, load_racing_line, oval, rounded_rectangle

_ROOT = Path(__file__).resolve().parent
_TRACKS = _ROOT / "data" / "tracks"
logger = logging.getLogger("ai_racing.play")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="spielberg", help="Preset, bundled circuit name, or track CSV.")
    parser.add_argument("--controller", choices=["stanley"], default="stanley")
    parser.add_argument("--vehicle", choices=["point_mass"], default="point_mass")
    parser.add_argument("--checkpoint", type=Path, help="Saved checkpoint for the selected controller.")
    parser.add_argument("--reference", choices=["opt", "centerline"], default="centerline")
    parser.add_argument("--racing-line", type=Path, help="Override the optimized reference CSV.")
    parser.add_argument("--speed", type=float, default=18.0, help="Target speed in m/s.")
    parser.add_argument("--seconds", type=float, help="Simulated duration. Defaults to one nominal lap.")
    parser.add_argument("--device", default="cpu", help="PyTorch rollout device.")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate.")
    parser.add_argument("--playback-rate", type=float, default=8.0, help="Video speed multiplier.")
    parser.add_argument("--output-dir", type=Path, help="New output directory. Defaults to a run under runs/play.")
    args = parser.parse_args()

    for name, value in (("--seconds", args.seconds), ("--playback-rate", args.playback_rate)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{name} must be finite and positive.")
    if args.fps <= 0:
        parser.error("--fps must be positive.")
    if args.racing_line is not None and args.reference != "opt":
        parser.error("--racing-line requires --reference opt.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg is required on PATH to encode the MP4.")

    presets = {"circle": circle, "oval": oval, "rounded_rectangle": rounded_rectangle}
    track_file = _TRACKS / f"{args.track}.csv"
    if not track_file.is_file():
        track_file = Path(args.track)
    line_file = args.racing_line
    if args.reference == "opt" and line_file is None:
        if track_file.resolve().parent == _TRACKS:
            line_file = _TRACKS / "racelines" / track_file.name
        if line_file is None or not line_file.is_file():
            parser.error("This track needs --racing-line PATH for an optimized reference.")

    configure_logging()
    try:
        track = presets[args.track]() if args.track in presets else load_csv(track_file)
        track.to(device=args.device, dtype=torch.float32)
        line = load_racing_line(line_file).to(device=args.device, dtype=torch.float32) if line_file else None
        reference = CenterlineReference(track, args.speed, racing_line=line)
        vehicle = PointMass()
        controller = StanleyController(mass=vehicle.mass)
        if args.checkpoint is not None:
            controller.load(args.checkpoint)
            vehicle = PointMass(mass=controller.mass)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.output_dir is None:
        root = _ROOT / "runs" / "play"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=root))
    else:
        output = args.output_dir
        try:
            output.mkdir(parents=True)
        except OSError as exc:
            parser.error(str(exc))

    simulation = CenterlineSimulation(vehicle, controller, reference)
    length = reference.path.lap_length
    duration = length.item() / reference.speed if args.seconds is None else args.seconds
    logger.info("Recording %.2f simulated seconds", duration)
    rollout = record_rollout(simulation, duration)
    metrics = rollout.metrics()
    metrics["configuration"] = {
        "track": args.track,
        "controller": args.controller,
        "vehicle": args.vehicle,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "vehicle_mass_kg": vehicle.mass,
        "reference": args.reference,
        "racing_line": str(line_file) if line_file else None,
        "device": args.device,
        "video_fps": args.fps,
        "playback_rate": args.playback_rate,
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg

    from ai_racing.rendering.playback import save_plots, save_video

    app = pg.mkQApp("AI Racing Playback")
    stations = torch.linspace(0, 1, 2049, device=length.device, dtype=length.dtype) * length
    line_xy = reference.path.sample_center(stations).cpu().numpy()
    save_plots(output / "plots.png", track, line_xy, rollout)
    logger.info("Encoding %g× playback", args.playback_rate)
    save_video(
        output / "rollout.mp4", track, line_xy, rollout,
        ffmpeg=ffmpeg, fps=args.fps, playback_rate=args.playback_rate,
    )
    app.quit()
    logger.info(
        "%d laps, peak cross-track error %.3f m, peak speed error %.3f m/s",
        metrics["completed_laps"], metrics["max_cross_track_error_m"], metrics["max_speed_error_mps"],
    )
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
