"""Optimize a periodic racing line and speed profile with CasADi and IPOPT."""

import argparse
from datetime import UTC, datetime
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil

import numpy as np

from ai_racing.config import parse_config_args, save_run_config
from ai_racing.logging import configure_logging
from ai_racing.planning.artifacts import PLAN_CSV, PLAN_FORMAT, PLAN_SUMMARY, plan_csv_path, read_plan_summary
from ai_racing.planning.racing_line import DEFAULT_CONTROL_SMOOTHING, PLAN_COLUMNS, plan_racing_line
from ai_racing.planning.track_phases import (
    DEFAULT_BRAKING_LEAD_PERCENT, DEFAULT_MAX_BRAKING_LEAD_M, TRACK_PHASES, build_track_phases, track_phases_path,
)
from ai_racing.simulation import PointMass
from ai_racing.simulation.point_mass import POINT_MASS_MODELS
from ai_racing.tracks.catalog import load_track

_ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("ai_racing.planning")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = PointMass()
    parser.add_argument("--track", default="spielberg", help="Preset, bundled circuit, or track CSV.")
    parser.add_argument("--mesh-step", type=float, default=6.0, help="Maximum station interval in meters.")
    parser.add_argument("--margin", type=float, default=0.5, help="Distance to leave at each track edge in meters.")
    parser.add_argument("--max-speed", type=float, help="Optional speed limit in m/s.")
    parser.add_argument(
        "--control-smoothing", type=float, default=DEFAULT_CONTROL_SMOOTHING,
        help="Weight on squared normalized force rates in s² (default: %(default)g). Use 0 for pure lap time.",
    )
    parser.add_argument(
        "--max-iterations", type=int, help="IPOPT iteration limit. Defaults to 500, or 1500 for the realistic model."
    )
    parser.add_argument("--vehicle", choices=POINT_MASS_MODELS, default="point_mass")
    parser.add_argument("--mass", type=float, default=defaults.mass, help="Vehicle mass in kg.")
    parser.add_argument("--max-fx", type=float, default=defaults.max_fx, help="Forward force limit in N.")
    parser.add_argument("--min-fx", type=float, help="Braking force limit in N (negative, defaults to -max-fx).")
    parser.add_argument("--max-fy", type=float, default=defaults.max_fy, help="Lateral force limit in N.")
    parser.add_argument("--output-dir", type=Path, help="New result directory under runs/planning by default.")
    parser.add_argument("--phases-from", type=Path, help="Label the phases of an existing plan without re-optimizing it.")
    parser.add_argument(
        "--braking-lead-percent", type=float, default=DEFAULT_BRAKING_LEAD_PERCENT,
        help="Lead-in for braking metrics as a percent of each planned braking zone (default: %(default)g).",
    )
    parser.add_argument(
        "--max-braking-lead-m", type=float, default=DEFAULT_MAX_BRAKING_LEAD_M,
        help="Maximum braking lead-in distance in meters (default: %(default)g).",
    )
    parser.add_argument(
        "--view", action=argparse.BooleanOptionalAction, default=False,
        help="Save planning plots after optimization.",
    )
    args = parse_config_args(parser, "plan")
    braking_options = dict(braking_lead_percent=args.braking_lead_percent, max_braking_lead_m=args.max_braking_lead_m)
    if not all(math.isfinite(value) and value >= 0 for value in braking_options.values()):
        parser.error("Braking lead percent and maximum distance must be finite and nonnegative.")

    configure_logging()
    try:
        if args.phases_from is not None:
            csv_path = plan_csv_path(args.phases_from.expanduser()).resolve()
            summary = read_plan_summary(csv_path)
            track = load_track(summary["track"] if summary is not None else args.track)
            phase_path = track_phases_path(csv_path)
            build_track_phases(track, csv_path, **braking_options).save(phase_path)
            print(phase_path)
            if args.view:
                _view_plan(csv_path)
            return 0
        track = load_track(args.track)
        vehicle = POINT_MASS_MODELS[args.vehicle](
            mass=args.mass, max_fx=args.max_fx, min_fx=args.min_fx, max_fy=args.max_fy,
        )
        logger.info("Optimizing one lap of %s", args.track)
        plan = plan_racing_line(
            track,
            vehicle,
            mesh_step=args.mesh_step,
            margin=args.margin,
            max_speed=args.max_speed,
            control_smoothing=args.control_smoothing,
            max_iterations=args.max_iterations,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")

    if args.output_dir is None:
        root = _ROOT / "runs" / "planning"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=root))
    else:
        output = args.output_dir
        output.mkdir(parents=True)

    save_run_config(output, "plan", args, min_fx=vehicle.min_fx)
    track_path = Path(args.track)
    summary = {
        "format": PLAN_FORMAT,
        "track": str(track_path.resolve()) if track_path.is_file() else args.track,
        "vehicle": {
            "model": args.vehicle,
            "mass_kg": vehicle.mass,
            "max_fx_n": vehicle.max_fx,
            "min_fx_n": vehicle.min_fx,
            "max_fy_n": vehicle.max_fy,
        },
        "lap_time_s": plan.lap_time,
        "centerline_seed_lap_time_s": plan.seed_lap_time,
        "mesh_intervals": plan.intervals,
        "mesh_step_m": args.mesh_step,
        "track_margin_m": args.margin,
        "max_speed_mps": args.max_speed,
        "control_smoothing_s2": args.control_smoothing,
        "solver_status": plan.solver_status,
        "solver_iterations": plan.iterations,
        "solver": "IPOPT",
        "method": "spatial Hermite–Simpson",
    }
    np.savetxt(
        output / PLAN_CSV, plan.samples, delimiter=",", header=",".join(PLAN_COLUMNS),
        comments="", fmt="%.10g",
    )
    build_track_phases(track, output / PLAN_CSV, **braking_options).save(output / TRACK_PHASES)
    (output / PLAN_SUMMARY).write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    logger.info(
        "IPOPT %s, %d intervals, lap %.3f s, centerline seed %.3f s",
        plan.solver_status, plan.intervals, plan.lap_time, plan.seed_lap_time,
    )
    print((output / PLAN_CSV).resolve())

    if args.view:
        _view_plan(output / PLAN_CSV)

    # copy run to latest directory
    latest_dir = _ROOT / "runs" / "planning" / f"{Path(args.track).stem}_latest"
    if output.resolve() != latest_dir.resolve():
        if latest_dir.exists():
            shutil.rmtree(latest_dir)
        shutil.copytree(output, latest_dir)
    return 0


def _view_plan(csv_path: Path) -> None:
    subprocess.run([sys.executable, "-m", "ai_racing.rendering.view_plan", str(csv_path)], check=True)


if __name__ == "__main__":
    raise SystemExit(main())
