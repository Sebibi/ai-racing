"""Tune Stanley controller parameters with Optuna and batched point-mass physics."""

import argparse
import csv
import json
import logging
import tempfile
from collections.abc import Sequence
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path

import torch
from optuna.trial import FrozenTrial, TrialState

from ai_racing.config import parse_config_args, resolve_device, save_run_config
from ai_racing.controllers import StanleyController
from ai_racing.experiments.stanley import DEFAULT_CONTROL_SMOOTHING, SEARCH_SPACE, StanleyTrialMetrics, tune_stanley
from ai_racing.logging import configure_logging
from ai_racing.planning.artifacts import plan_csv_path, read_plan_summary
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.simulation.point_mass import POINT_MASS_MODELS
from ai_racing.tracks import load_racing_line
from ai_racing.tracks.catalog import load_track

_ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = PointMass()
    parser.add_argument("--track", help="Preset, bundled circuit, or track CSV. Defaults to the saved track or Spielberg.")
    parser.add_argument("--vehicle", choices=POINT_MASS_MODELS, help="Defaults to the saved model or point_mass.")
    parser.add_argument("--mass", type=float, help="Vehicle mass in kg.")
    parser.add_argument("--max-fx", type=float, help="Forward force limit in N.")
    parser.add_argument(
        "--min-fx", type=float, help="Braking force limit in N (negative, defaults to saved value or -max-fx).",
    )
    parser.add_argument("--max-fy", type=float, help="Lateral force limit in N.")
    parser.add_argument("--racing-line", type=Path, help="Saved plan directory or racing-line CSV. Defaults to the centerline.")
    parser.add_argument("--speed", type=float, help="Starting speed in m/s. Defaults to the reference speed at the lap origin.")
    parser.add_argument("--physics-dt", type=float, default=defaults.dt, help="Physics step in seconds.")
    parser.add_argument(
        "--controller-dt", type=float, default=CenterlineSimulation.DEFAULT_CONTROLLER_DT,
        help="Controller update period in seconds.",
    )
    parser.add_argument("--max-seconds", type=float, help="Per-trial time limit. Defaults to three nominal lap times.")
    parser.add_argument("--trials", type=int, default=32, help="Total Optuna trials, including the default controller.")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of trials evaluated together in physics.")
    parser.add_argument("--tracking-weight", type=float, default=3.0, help="Seconds added to the score per meter of RMS error.")
    parser.add_argument(
        "--control-smoothing", type=float, default=DEFAULT_CONTROL_SMOOTHING,
        help="Weight in s² on the integrated squared rate of normalized applied forces (default: %(default)g).",
    )
    parser.add_argument("--device", default="auto", help="PyTorch rollout device, such as auto, cpu, or cuda:0.")
    parser.add_argument("--cpu-threads", type=int, default=1, help="Number of PyTorch threads for CPU rollouts.")
    parser.add_argument("--seed", type=int, default=0, help="Optuna sampler seed.")
    parser.add_argument("--output-dir", type=Path, help="New output directory under runs/tuning/stanley by default.")
    args = parse_config_args(parser, "tune", argv)

    configure_logging()
    try:
        if args.cpu_threads < 1:
            raise ValueError("--cpu-threads must be positive.")
        device = resolve_device(args.device)
        args.device = str(device)
        if device.type == "cpu":
            torch.set_num_threads(args.cpu_threads)

        plan = None
        if args.racing_line is not None:
            args.racing_line = plan_csv_path(args.racing_line.expanduser()).resolve()
            plan = read_plan_summary(args.racing_line)
        args.track = args.track or (plan or {}).get("track") or "spielberg"
        track = load_track(args.track).to(device=device, dtype=torch.float32)
        line = load_racing_line(args.racing_line).to(device=device, dtype=torch.float32) if args.racing_line else None
        reference = CenterlineReference(track, None if line is not None and line.has_speed_profile else 18.0, racing_line=line)

        saved_vehicle = (plan or {}).get("vehicle", {})
        args.vehicle = args.vehicle or saved_vehicle.get("model", "point_mass")
        if args.vehicle not in POINT_MASS_MODELS:
            raise ValueError(f"Unknown vehicle model {args.vehicle!r}.")
        args.mass = args.mass if args.mass is not None else saved_vehicle.get("mass_kg", defaults.mass)
        args.max_fx = args.max_fx if args.max_fx is not None else saved_vehicle.get("max_fx_n", defaults.max_fx)
        args.min_fx = args.min_fx if args.min_fx is not None else saved_vehicle.get("min_fx_n")
        args.max_fy = args.max_fy if args.max_fy is not None else saved_vehicle.get("max_fy_n", defaults.max_fy)
        vehicle = POINT_MASS_MODELS[args.vehicle](
            mass=args.mass, max_fx=args.max_fx, min_fx=args.min_fx, max_fy=args.max_fy, dt=args.physics_dt,
        )
        args.min_fx = vehicle.min_fx
        if args.max_seconds is None:
            args.max_seconds = 3 * reference.nominal_lap_time
        if args.output_dir is not None and args.output_dir.exists():
            raise ValueError(f"Output directory already exists: {args.output_dir}")

        logger.info("Tuning Stanley on %s with %s physics batches of up to %d", args.track, device, args.batch_size)
        study = tune_stanley(
            vehicle, reference, controller_dt=args.controller_dt, start_speed=args.speed, max_seconds=args.max_seconds,
            trials=args.trials, batch_size=args.batch_size, tracking_weight=args.tracking_weight, seed=args.seed,
            control_smoothing=args.control_smoothing,
        )

        if args.output_dir is None:
            root = _ROOT / "runs" / "tuning" / "stanley"
            root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            output = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=root))
        else:
            output = args.output_dir
            output.mkdir(parents=True)
        save_run_config(output, "tune", args)

        trials = study.trials
        completed = sum(trial.state == TrialState.COMPLETE for trial in trials)
        best = study.best_trial if completed else None
        columns = ("trial", "state", "score", *(field.name for field in fields(StanleyTrialMetrics)), *SEARCH_SPACE)
        with (output / "trials.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(_trial_row(trial) for trial in trials)

        summary = {
            "trials": len(trials),
            "completed_trials": completed,
            "tracking_weight_s_per_m": args.tracking_weight,
            "control_smoothing_s2": args.control_smoothing,
            "baseline": _trial_row(trials[0]),
            "best": _trial_row(best) if best is not None else None,
        }
        if best is not None:
            StanleyController(mass=vehicle.mass, **best.params).save(output / "best_controller.json")
        (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))

    print(output.resolve())
    if best is None:
        logger.warning("No trial completed a lap. See %s for trial results.", output / "trials.csv")
        return 1
    logger.info(
        "Best trial %d: lap %.3f s, RMS cross-track error %.3f m, peak %.3f m, control slew %.3f 1/s",
        best.number, best.user_attrs["lap_time_s"], best.user_attrs["rms_cross_track_error_m"],
        best.user_attrs["max_cross_track_error_m"], best.user_attrs["control_slew_cost_per_s"],
    )
    return 0


def _trial_row(trial: FrozenTrial) -> dict:
    return {"trial": trial.number, "state": trial.state.name, "score": trial.value, **trial.user_attrs, **trial.params}


if __name__ == "__main__":
    raise SystemExit(main())
