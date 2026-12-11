"""Compare two or more controllers on the first config's playback scenario."""

import argparse
import json
import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path

import torch

from ai_racing.config import parse_config_args
from ai_racing.logging import configure_logging
from ai_racing.simulation.rollout import Rollout
from play import (
    PlaybackRun,
    add_play_options,
    build_playback,
    make_output_directory,
    play_parser,
    record_playback,
    sample_render_reference,
    validate_play_options,
)

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="*", type=Path, metavar="CONFIG", help="Playback YAML files in car order.")
    parser.add_argument(
        "--config", dest="config_files", nargs="+", action="extend", type=Path, metavar="CONFIG",
        help="Playback YAML files in car order. Can also be given as positional arguments.",
    )
    add_play_options(parser, include_controller=False)
    selection = parser.parse_args(argv)
    if selection.configs and selection.config_files:
        parser.error("Supply configs either positionally or via --config.")
    paths = selection.config_files or selection.configs
    if len(paths) < 2:
        parser.error("Supply at least two playback configs.")

    configs = [parse_config_args(play_parser(), "play", ["--config", str(path)]) for path in paths]
    first = parser.parse_args(argv, namespace=configs[0])
    del first.configs, first.config_files
    ffmpeg = validate_play_options(parser, first)

    configure_logging()
    try:
        baseline = build_playback(first)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        parser.error(f"Configuration {paths[0]}: {exc}")
    if first.speed is None:
        reference = baseline.simulation.reference
        first.speed = reference.sample(reference.path.lap_length.new_zeros(()))["speed"].item()

    runs = [(first, baseline)]
    for path, config in zip(paths[1:], configs[1:], strict=True):
        args = argparse.Namespace(**{
            **vars(first),
            "config": config.config,
            "_config_contents": config._config_contents,
            "controller": config.controller,
            "checkpoint": config.checkpoint,
            "longitudinal_gain": config.longitudinal_gain,
        })
        try:
            runs.append((args, build_playback(args, baseline=baseline)))
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
            parser.error(f"Configuration {path}: {exc}")

    try:
        output = make_output_directory(first, "play_compare", "comparison")
    except OSError as exc:
        parser.error(str(exc))
    rollouts = {}
    metrics = []
    for index, (path, (args, run)) in enumerate(zip(paths, runs, strict=True), start=1):
        label = f"{index}. {path.stem}"
        directory = output / f"car-{index:02d}"
        directory.mkdir()
        logger.info("Car %s (%s)", label, args.controller)
        rollout, car_metrics = record_playback(directory, args, run, plotted_speed_metrics=True)
        rollouts[f"{index}. {run.label}"] = rollout
        metrics.append({"label": label, "directory": directory.name, **car_metrics})
    (output / "metrics.json").write_text(
        json.dumps({"cars": metrics}, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    if ffmpeg is not None:
        _render(output, baseline, first, rollouts, ffmpeg)
    print(output.resolve())
    return 0


def _render(
    output: Path, baseline: PlaybackRun, args: argparse.Namespace, rollouts: dict[str, Rollout], ffmpeg: str,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg

    from ai_racing.rendering.playback import save_comparison

    app = pg.mkQApp("AI Racing Comparison")
    try:
        reference = baseline.plot_reference
        vehicle = baseline.simulation.vehicle
        line = sample_render_reference(reference)["position"].numpy() if args.reference == "opt" else None
        envelope = vehicle.acceleration_envelope(torch.linspace(0, 2 * math.pi, 181)).numpy()
        save_comparison(
            output, reference.track, line, rollouts, num_laps=args.num_laps,
            acceleration_limits=(vehicle.max_fx / vehicle.mass, vehicle.max_fy / vehicle.mass),
            acceleration_envelope=envelope, ffmpeg=ffmpeg, fps=args.fps,
            playback_rate=args.playback_rate, camera_width=args.camera_width,
        )
    finally:
        app.quit()


if __name__ == "__main__":
    raise SystemExit(main())
