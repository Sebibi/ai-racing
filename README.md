# AI Racing

A research project for comparing classical and learned autonomous racing controllers.

## Getting started

From the repository root, use Python 3.13 and uv.

```sh
uv sync --locked
uv run --locked python main.py
uv run --locked python -m pytest
```

The entry point logs the PyTorch and TorchRL versions and CUDA availability. The
current lockfile selects CPU PyTorch. GPU training will require selecting a CUDA
build compatible with the training machine.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `ai_racing/controllers/` | Shared controller interface, Stanley tracking, and future control and learning methods. |
| `ai_racing/tracks/` | Shared circuit geometry, loading, and validation. |
| `ai_racing/simulation/` | Batched PyTorch vehicle dynamics and centerline simulation. |
| `ai_racing/planning/` | Full-lap racing-line optimization with CasADi. |
| `ai_racing/rendering/` | PyQtGraph live visualization and video export from recorded rollouts. |
| `ai_racing/experiments/` | Training and evaluation entry points and Weights & Biases tracking. |
| `tests/` | Tests organized by the corresponding `ai_racing/` package and module. |

For example, tests for `ai_racing/tracks/csv.py` live in
`tests/tracks/test_csv.py`. To run just the track suite from the repository root,
use `uv run --locked python -m pytest tests/tracks`.

## Track handling

The centerline and both boundaries use periodic cubic splines in world XY
meters. All three share a lap station that approximates distance along the
centerline. Sample order defines the direction of travel, and the first sample
defines the start/finish segment from the left boundary to the right boundary.

`circle()`, `oval()`, and `rounded_rectangle()` default to roughly 4.3 km
laps with a nominal width of 12 m, comparable in scale to the bundled F1
circuits. Pass dimensions in meters to build a custom track.

```python
import torch

from ai_racing.tracks import circle, load_csv, oval, rounded_rectangle

track = rounded_rectangle()
device = "cuda" if torch.cuda.is_available() else "cpu"
track.to(device=device, dtype=torch.float32)
progress = torch.zeros(1024, 1, device=device, dtype=torch.float32)
lookahead = torch.arange(16, device=device, dtype=torch.float32)
stations = progress + lookahead
section = track.sample(stations)  # each curve has shape (1024, 16, 2)
center_derivative = track.sample(stations, derivative=1).center
start_finish = track.start_finish_line  # two endpoints
```

Spline fitting runs once on CPU. Sampling and derivatives use batched PyTorch
operations on the track's device. Stations can extend before or after a lap
and wrap automatically. `sample_start_finish(fraction)` evaluates the linear
start/finish spline from left at zero to right at one.

### Import a circuit

`load_csv("circuit.csv")` accepts either of these headers, with all coordinates
and widths in meters.

```csv
center_x,center_y,left_x,left_y,right_x,right_y
```

```csv
center_x,center_y,left_width,right_width
```

Use one row per cross-section, ordered in the direction of travel. Left and
right are relative to that direction. Width columns give the positive
distance from the centerline to each boundary. The loader closes the loop
automatically and accepts an optional final row identical to the first.

Interlagos (São Paulo) and the Red Bull Ring (Spielberg) are included as
original TUMFTM CSVs. The loader accepts their `x_m,y_m,w_tr_right_m,w_tr_left_m`
header, including its leading `#`. [Data sources and license](data/tracks/README.md)

```python
from ai_racing.tracks import load_csv

interlagos = load_csv("data/tracks/sao_paulo.csv")
red_bull_ring = load_csv("data/tracks/spielberg.csv")
```

### Plot a circuit

Open a gallery of the three generated tracks and every CSV in `data/tracks/`.
Each plot shows the lap length, the centerline, both boundaries, and the
start/finish line in gold.

```sh
uv run --locked python -m ai_racing.rendering.view_tracks
```

For a visual smoke check on a headless machine, add `--snapshot`. Each run
replaces `.track-previews/latest.png` in the Git-ignored preview directory.
Use the numerical tests for routine checks and generate the preview when
reviewing changes to track geometry or rendering.

To embed a single circuit in a PyQtGraph plot, use `plot_track`.

```python
import pyqtgraph as pg

from ai_racing.rendering.track import plot_track
from ai_racing.tracks import oval

app = pg.mkQApp()
window = pg.PlotWidget()
plot_track(window.getPlotItem(), oval())
window.show()
app.exec()
```

## Point-mass centerline simulation

Run a full nominal lap or set a shorter duration. Add `--plot` to view the
first vehicle's path after the rollout.

```sh
uv run --locked python -m ai_racing.simulation.run_centerline
uv run --locked python -m ai_racing.simulation.run_centerline \
  --track data/tracks/spielberg.csv --speed 18 --seconds 15 --batch-size 16
```

`PointMass` integrates world XY position and velocity. Yaw follows the
velocity direction and is retained at standstill. The action is the local
force vector `[Fx, Fy]` in newtons, with positive values forward and left.
Commands outside the traction ellipse are scaled in the same direction
until `(Fx / max_fx)^2 + (Fy / max_fy)^2 = 1`.

The F1-scale starting configuration uses an 800 kg mass, a 12 kN longitudinal
limit, a 24 kN lateral limit, and a 20 ms time step. The force limits are fixed
model parameters, and the Stanley controller uses a 3.4 m effective wheelbase.
Override the mass and force limits with `--mass`, `--max-fx`, and `--max-fy`.
[F1 dimensional reference](https://corp.formula1.com/f1-2026-regulations-terminology-update/)

The centerline reference supplies XY position, yaw in radians, signed
curvature in inverse meters, target speed in m/s, and yaw rate in rad/s.
Stanley-style cross-track and heading feedback are combined with curvature
feedforward and proportional speed control. Starts are placed evenly along
the lap at the requested speed. The rollout reports the largest centerline
offset and speed error across the batch. With a CUDA-enabled PyTorch build,
pass `--device cuda` to run track queries, control, and dynamics on the GPU.

### Record and play a run

With FFmpeg and its H.264 encoder (`libx264`) on PATH, run from the checkout:

```sh
uv run --locked python play.py
uv run --locked python play.py --track sao_paulo --controller stanley --vehicle point_mass \
  --reference opt --seconds 30 --playback-rate 1
```

The default is Spielberg with the Stanley controller, point mass, and
centerline at 18 m/s for one nominal lap. The MP4 plays at 8× by default.
Use `--track` with `spielberg`, `sao_paulo`, `circle`, `oval`,
`rounded_rectangle`, or a track CSV path. Use `--checkpoint controller.json`
to load a saved Stanley configuration. Playback uses its saved mass for the
vehicle so the controller and model agree.

`--reference opt` chooses the bundled minimum-curvature line for Spielberg or
Interlagos. For another track or line, pass `--racing-line path.csv` with
`x_m,y_m` in driving order starting at the lap origin. Both references use
the constant speed specified by `--speed`. [Racing line provenance](data/tracks/README.md)

Each run saves `metrics.json` with lap times, speed and tracking errors,
`plots.png` with the driven path and telemetry, and `rollout.mp4` with the
animated vehicle and telemetry. The script prints the output directory.
Runs under `runs/play/` are Git-ignored. Use `--output-dir` to create a run
in a specific location.

## Controller contract

`Controller.step` takes a TensorDict of named observations and returns an action
tensor on the rollout device, preserving the leading environment batch
dimensions. `reset()` clears per-episode state for the whole batch.
`reset(mask)` clears it for the selected environments. `save(path)` and
`load(path)` persist and restore controller parameters.

Training belongs in experiment entry points so online and offline methods can
accept the inputs they need. Use `logging.getLogger(__name__)` in modules and
call `configure_logging()` from entry points.
