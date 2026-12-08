# AI Racing agent guide

Use Python 3.13 and uv from the repository root. Run the suite with
`uv run --locked python -m pytest` so it uses the project interpreter.
Tests mirror `ai_racing/`. See the [development runbook](docs/development.md)
for scoped tests and end-to-end checks.

Preserve existing working-tree edits and keep changes scoped to the request.
Use `logging.getLogger(__name__)` in modules and configure logging at entry
points. Keep generated plans, checkpoints, videos, and plots in the ignored
`runs/` directory or a temporary directory. Track data and its provenance live
under [data/tracks/](data/tracks/README.md).

## Where to work

| Area | Entry points and owners |
| --- | --- |
| Entry point configuration | `config.yaml` documents shared settings. `ai_racing/config.py` maps YAML values to the CLI flags and applies overrides. |
| Track geometry and imports | `ai_racing/tracks/track.py` owns periodic splines. `csv.py` parses data and `catalog.py` resolves presets and circuit files. |
| Controllers | `ai_racing/controllers/base.py` defines `step`, `reset`, `save`, and `load`. `stanley.py` is the current tracking controller. |
| Vehicle and simulation | `ai_racing/simulation/point_mass.py` owns the vehicle models. `centerline.py` samples references and schedules control and physics. `rollout.py` records telemetry. |
| Optimization | `plan.py` runs the CasADi/IPOPT planner in `ai_racing/planning/racing_line.py` and saves the result. |
| Playback and plotting | `play.py` loads the model and reference, records a rollout, and exports artifacts. In `ai_racing/rendering/`, `timeline.py` samples frames, `playback_scene.py` updates the Qt scene, and `playback.py` exports PNG and MP4. |

## Contracts to preserve

- Core units are meters, seconds, newtons, kilograms, and radians.
  Positions and velocities use world XY. An action is local `[Fx, Fy]` with
  positive forward and left components. Signed cross-track error is positive
  to the left of the reference.
- Centerline rollout observations are TensorDicts with a nested `reference`.
  Preserve leading batch dimensions, device, and dtype in the action and
  dynamics. Keep the rollout loop tensorized across vehicles and avoid host
  transfers in that loop.
- The physics and controller periods are independent and both default to
  100 ms. The simulator holds the previous action between control ticks
  and splits a physics interval at an intervening control tick.
- The track and racing line have separate periodic station coordinates.
  The first point marks the lap origin. Sampling wraps at the path length,
  and simulation progress remains unwrapped for lap timing.
- Traction is shared across the solver, simulation, and plots. Vehicle
  `traction_utilization` accepts normalized forces in Torch or CasADi,
  `limit_force` applies the bound during simulation, and
  `acceleration_envelope` supplies the plotted boundary. The registry
  `POINT_MASS_MODELS` connects the model to the CLIs.
- A saved plan keeps `racing_line.csv` and `summary.json` together. Playback
  reads `speed_mps` when present and applies a constant target when
  `--speed` is supplied. Keep older XY-only lines and plan metadata loadable
  when extending the format.
- Rendering consumes recorded telemetry. Each acceleration sample belongs
  to a physics interval and uses the vehicle frame at its start. Keep frame
  interpolation and Qt/FFmpeg work outside the dynamics.
