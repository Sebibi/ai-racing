# AI Racing

A research project for comparing classical and learned autonomous racing controllers.

## Getting started

From the repository root, use Python 3.13 and uv.

```sh
uv sync --locked
uv run --locked python main.py
uv run --locked python -m pytest
```

`uv sync --locked` installs CPU PyTorch. On Linux (x86-64 or ARM64) or
Windows (x86-64) with a compatible NVIDIA GPU and driver, select the CUDA 13.2
build with `--extra cuda`. Use the same extra with `uv run` to keep that build
selected. The main entry point logs the PyTorch and TorchRL versions and CUDA
availability.

```sh
uv sync --locked --extra cuda
uv run --locked --extra cuda python main.py
uv run --locked --extra cuda python train.py --config config.yaml --device cuda
```

See the [agent guide](AGENTS.md) for repository conventions and the
[development runbook](docs/development.md) for scoped tests and smoke checks.

## Shared YAML configuration

Use [config.yaml](config.yaml) with the planning, training, and playback scripts.

```sh
uv run --locked python plan.py --config config.yaml --max-speed 90
uv run --locked python train.py --config config.yaml --controller ppo
uv run --locked python play.py --config config.yaml --reference opt \
  --racing-line runs/planning/spielberg_latest --physics-dt 0.02 --controller-dt 0.02
```

`shared` sets the track, vehicle, mass, and force limits. `plan` controls the
optimizer and plot export. `train` configures PPO. `play` controls the rollout,
reference, and video. `tune` configures Stanley parameter optimization. Keys
use underscores, such as `physics_dt` for `--physics-dt`. Command-line flags
take priority, followed by the script's
section and then `shared`. Set a script's key to `null` to use its normal
fallback, including saved plan or policy settings during playback. Relative paths
in YAML are resolved from the YAML file's directory. CLI paths are relative
to the working directory.

`--device auto` selects CUDA when available and uses CPU otherwise. It works
with training, playback, the standalone centerline rollout, and both benchmarks.
Set `train.device` or `play.device` to `auto` to use it from YAML.

Each run directory saves `config.yaml` as a copy of the file supplied with
`--config`, when used. `resolved_config.yaml` records the entry point's settings,
including command-line overrides and any settings inherited from a plan or
checkpoint. To reuse the resolved file, pass it to the same script with
`--config` and choose a new `--output-dir`.

Use `play.render: false` or `--no-render` for metrics-only playback. Use
`--no-view` to override `plan.view: true`. The scripts also work with
command-line flags alone.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `ai_racing/controllers/` | Shared controller interface, Stanley tracking, and the PPO policy. |
| `ai_racing/tracks/` | Shared circuit geometry, loading, and validation. |
| `ai_racing/simulation/` | Batched PyTorch vehicle dynamics, centerline simulation, and the TorchRL racing environment. |
| `ai_racing/planning/` | Full-lap racing-line optimization with CasADi. |
| `ai_racing/rendering/` | PyQtGraph live visualization and video export from recorded rollouts. |
| `ai_racing/experiments/` | Training and evaluation entry points and Weights & Biases tracking. |
| `tests/` | Tests organized by the corresponding `ai_racing/` package and module. |

For example, tests for `ai_racing/tracks/csv.py` live in
`tests/tracks/test_csv.py`. To run just the track suite from the repository root,
use `uv run --locked python -m pytest tests/tracks`.

## Full-lap racing-line planning

```sh
uv run --locked python plan.py --track spielberg --output-dir runs/planning/spielberg
uv run --locked python -m ai_racing.rendering.view_plan runs/planning/spielberg
```

CasADi and IPOPT optimize lap time and control smoothness using spatial
Hermite–Simpson collocation. The initial line is the centerline, with speeds
estimated from its curvature and the available acceleration and braking.
The optimizer varies lateral offset, heading, speed, and longitudinal and
lateral forces. It enforces the point mass's traction envelope and the track
corridor on the mesh, with periodic states and forces across start/finish.
The mesh follows the track spline knots and refines tighter turns.
[CasADi collocation documentation](https://web.casadi.org/docs/#direct-collocation)

The default starts with a 0.5 m margin from each edge. Adjust it with
`--margin`, use `--mesh-step` to limit station spacing, and set
`--max-speed` in m/s to add a top-speed constraint. The simple force-limited
model can reach very high speeds on long straights. The mass and force
limits use the simulator's defaults and can be set with `--mass`,
`--max-fx`, and `--max-fy`. Pass `--vehicle realistic_point_mass` to use a
smooth L0.5 traction envelope with reduced combined longitudinal and lateral grip.

`--control-smoothing` weights the squared rate of change of the normalized
longitudinal and lateral forces over time, including across start/finish.
The default weight is 0.05 s². Use `--control-smoothing 0` for pure lap-time
optimization. The reported lap time is the predicted driving time.

The run saves `racing_line.csv` with XY, yaw, speed, accelerations, and track
geometry, plus `summary.json` with the IPOPT result and vehicle settings.
The viewer takes the run directory or its CSV and saves `plots.png` beside
it. The plots show the line, speed, longitudinal and lateral acceleration,
and an acceleration scatter against the traction envelope. Add `--show`
for interactive plots.

To replay a planned line with its speed profile, pass the same result to
`play.py`. Playback uses the vehicle model saved with the plan. Use shorter
controller and physics steps for tracking the higher optimized speeds.

```sh
uv run --locked python play.py --reference opt --racing-line runs/planning/spielberg \
  --physics-dt 0.02 --controller-dt 0.02 --num-laps 1
```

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
until `(Fx / fx_limit)^2 + (Fy / max_fy)^2 = 1`, where `fx_limit` is
`max_fx` for forward force and `abs(min_fx)` for braking. The
`realistic_point_mass` model uses the same axis limits with its rounded
traction curve.

The F1-scale starting configuration uses an 800 kg mass, longitudinal limits
of -12 and +12 kN, a 24 kN lateral limit, and a 100 ms physics time step.
Override the force limits with `--min-fx`, `--max-fx`, and `--max-fy`, or
set `min_fx`, `max_fx`, and `max_fy` under `shared` in YAML. For example,
`--max-fx 12000 --min-fx -18000` allows 12 kN of drive and 18 kN of braking.
When no braking limit is configured or loaded from a saved run, it defaults
to `-max_fx`. The mass is configurable with `--mass`, and the Stanley
controller uses a 3.4 m effective wheelbase.
[F1 dimensional reference](https://corp.formula1.com/f1-2026-regulations-terminology-update/)

The centerline reference supplies XY position, yaw in radians, signed
curvature in inverse meters, target speed in m/s, and yaw rate in rad/s.
Stanley-style cross-track and heading feedback are combined with curvature
feedforward and proportional speed control. Starts are placed evenly along
the lap at the requested speed. The rollout reports the largest centerline
offset and speed error across the batch. With a CUDA-enabled PyTorch build,
pass `--device cuda` to run track queries, control, and dynamics on the GPU.

Physics and control each default to 10 Hz. Both rollout scripts accept
`--physics-dt` and `--controller-dt` in seconds. A force command is held until the
next controller tick. When that tick falls inside a physics step, integration
splits there and telemetry stays on the physics time grid.

### Tune Stanley parameters

Run the Optuna study against the saved Spielberg plan and replay the winning
checkpoint with the same settings.

```sh
uv run --locked python train.py --controller stanley --config config_stanley.yaml \
  --output-dir runs/tuning/stanley/spielberg
uv run --locked python play.py --config config_stanley.yaml \
  --checkpoint runs/tuning/stanley/spielberg/best_controller.json --no-render
```

The example uses `runs/planning/spielberg_latest`, which `plan.py` produces.
Both `train.py --controller stanley` and `tune_stanley.py` read the `tune` YAML section.
Use `--racing-line` for another saved plan or racing-line CSV. With CLI flags
alone and no racing line, tuning follows the centerline at a target 18 m/s.
`--speed` sets the initial speed as in playback.

The study evaluates the default controller first, then searches effective
wheelbase, cross-track gain, speed gain, and soft speed. By default it runs
32 trials in physics batches of eight on the selected `--device`. Each car starts
at the lap origin. The score combines lap time, `--tracking-weight` times RMS
cross-track error, and `--control-smoothing` times the integral of squared
normalized force rates. The defaults are 3 s/m and 0.05 s², respectively. Use
`--control-smoothing 0` to score lap time and tracking error alone.
The smoothing metric compares consecutive applied forces at controller ticks
before the finish, with each force component scaled by the largest force
magnitude on its axis.
Lap time is interpolated at the finish, and tracking error is measured through
the first physics sample across the line. Trials that time out retain their
partial progress and metrics. Only finishers qualify for the checkpoint.

Runs under `runs/tuning/stanley/` save `trials.csv` with per-trial parameters,
lap time, RMS and peak cross-track error, control slew cost, and status. `metrics.json` includes
the baseline and winning trial. All results are local.

### Record and play a run

With FFmpeg and its H.264 encoder (`libx264`) on PATH, run from the checkout:

```sh
uv run --locked python play.py
uv run --locked python play.py --track sao_paulo --controller stanley --vehicle point_mass \
  --reference opt --num-laps 2 --playback-rate 1
uv run --locked python play.py --physics-dt 0.02 --controller-dt 0.1
```

The default is Spielberg with the Stanley controller, point mass, and
centerline at 18 m/s for one lap. Use `--num-laps` (also `--num_laps`) or
`play.num_laps` in YAML to choose the lap count. Playback ends at the first
physics sample after reaching the requested lap count. If the run reaches
three times the requested laps' nominal duration, it saves the partial rollout
and logs a warning. The MP4 plays at 8× by default.
Use `--track` with `spielberg`, `sao_paulo`, `circle`, `oval`,
`rounded_rectangle`, or a track CSV path. Use `--checkpoint controller.json`
to load a saved Stanley configuration. Playback uses its saved mass for the
vehicle so the controller and model agree.

`--reference opt` chooses the bundled minimum-curvature line for Spielberg or
Interlagos. Pass `--racing-line` a saved plan or a CSV with `x_m,y_m` in
driving order starting at the lap origin. A CSV with `speed_mps` supplies
the target speed profile. Stanley uses a constant 18 m/s target for a centerline
or a geometry-only line. `--speed` sets the initial vehicle speed in m/s for
both controllers. By default Stanley starts at the reference speed at the lap
origin and PPO starts at the checkpoint's configured starting speed.
[Bundled racing line provenance](data/tracks/README.md)

Each run saves `metrics.json` with lap times, speed and tracking errors.
`telemetry.csv` records position, speed, reference speed, progress, cross-track
error, and acceleration at the physics ticks. Acceleration describes the
interval starting at that row, so the final sample leaves those fields empty.
`controls.csv` records longitudinal and lateral forces in newtons at the
control ticks. Requested forces include the PPO gain and clipping. Applied
forces include the vehicle's traction limit. Both CSVs are available with
`--no-render`.

Rendering saves `plots.png` with the driven path and telemetry, and
`rollout.mp4` with the overhead camera and synchronized telemetry. The camera
follows the vehicle with a little room ahead. Use `--camera-width 90` for a tighter view than
the default 140 m. The video plots actual and target speed, longitudinal and
lateral acceleration, and signed cross-track error. Acceleration is measured
from the velocity change during each physics interval and expressed in the
vehicle frame at its start. The car and reference line share the same
red-to-green speed scale. The track overview shows where the car is on the
lap, and the traction ellipse shows the current lateral and longitudinal
acceleration against the selected vehicle's limits.

The script prints the output directory. Runs under `runs/play/` are
Git-ignored. Use `--output-dir` to create a run in a specific location.

### Compare controllers

```sh
uv run --locked python play_compare.py config_stanley.yaml config_ppo.yaml
```

Pass two or more playback YAML files. Each file supplies its own controller,
checkpoint, and PPO longitudinal gain. The first config supplies the track,
vehicle, starting speed, physics and control periods, lap count, reference, and
render settings for every car. CLI options such as `--no-render` and
`--playback-rate` override those shared settings. The example uses the saved
Spielberg plan and the latest PPO checkpoint.

The comparison saves `plots.png` and `rollout.mp4` with a consistent color for
each car and synchronized telemetry. The overhead camera widens as the cars
spread out, and the replay runs through the longest recorded rollout. Each
car starts at its tracking reference's lap origin. Stanley tracks the selected
reference and PPO uses centerline progress, so cross-track error is relative to
each car's own reference. Speed errors use the target speed shown in the charts.

The output directory defaults to `runs/play_compare/`. Its `metrics.json`
summarizes all cars in config order. Each `car-NN/` directory contains the
source and resolved config, metrics, telemetry, and control forces.
Playback metrics count clean laps completed before the first physics sample
outside the track boundaries. `clean_laps` and `clean_lap_times_s` summarize
those laps, and `first_off_track_s` gives the time of the first exit. The
`completed_laps` and `lap_times_s` fields record station crossings.

## PPO training and playback

```sh
uv run --locked python train.py --track spielberg --controller ppo --vehicle point_mass
uv run --locked python play.py --controller ppo --num-laps 1
```

Use `config_ppo_rnn.yaml` to train and play the GRU actor with the same PPO
objective and MLP critic.

```sh
uv run --locked python train.py --config config_ppo_rnn.yaml
uv run --locked python play.py --config config_ppo_rnn.yaml
```

Recurrent training keeps each car's `rollout_steps` consecutive observations
together and divides the cars among minibatches. Hidden state carries across
rollouts and laps and resets when a car starts a new episode. Use
`train.py --config config_ppo_rnn.yaml --resume` to continue from
`runs/training/ppo_rnn/latest.pt`.

Each update collects `--num-envs × --rollout-steps` transitions in one PyTorch
batch. For the MLP policy, `--num-mini-batches` sets how many groups PPO uses
per epoch, with group sizes differing by at most one transition. The vehicles and PPO
networks share the device selected by `--device`.
Use `--device cuda` with a CUDA-enabled PyTorch build. `--physics-dt` and
`--controller-dt` set the integration and policy rates independently.

Use `--reset-racing-line` (`train.reset_racing_line`) to sample episode starts
from a saved plan. An XY-only CSV uses the spline tangent for heading and
`--start-speed` for speed. Use `--reset-speed-reduction 10` or
`train.reset_speed_reduction` to subtract 10 m/s from the starting speed, with
a minimum speed of zero. Without a reset line, cars start at random points on
the centerline at `--start-speed`.

Use `--progress-racing-line` (`train.progress_racing_line`) to reward signed
progress along that line's periodic spline. Without a progress line, the
reward uses the centerline. `--racing-line` (`train.racing_line`) sets both
lines as a shorthand. The individual options override the shorthand and saved
checkpoint settings. Use `--no-reset-racing-line` or `--no-progress-racing-line`
to select the centerline explicitly when overriding a config or checkpoint.
Track boundaries, lap timing, and episode progress metrics use the centerline
station. Cars keep driving after each completed lap. Going off track incurs a
penalty and ends the episode. Reaching the time limit also ends it.

Enable `--reset-from-buffer` or set `train.reset_from_buffer: true` to sample
training starts from the latest PPO rollout. A state qualifies when the car is
on track both before and after the recorded action. At least 10% of the reset pool
comes from configured centerline or racing-line starts to maintain track coverage.
Training uses only configured starts if a rollout has no eligible states, including
before the first rollout is collected. Each reset starts fresh episode and lap
counters, and each training run builds its own buffer, including when resuming
a checkpoint.

Each evaluation times one car's first lap from the start/finish line on the
centerline. The policy uses deterministic actions, and the car starts facing
along the centerline at `--eval-init-speed` (`train.eval_init_speed`, 18 m/s by
default). Evaluation uses a fixed timeout equal to `--episode-seconds`, or the
upper bound when a range is configured. `--eval-interval` sets how many PPO
updates to wait between evaluations. Evaluation also runs after the final update
when enabled.
`--eval-start-fraction` (`train.eval_start_fraction`) uses the evaluation
position and speed for that fraction of training resets. The GRU config uses
5% of resets for 90 m/s starts at the start/finish line, with zero hidden state.

PPO multiplies its forward command by `--longitudinal-gain` and clips it to
`[-1, 1]`. Fresh training defaults to a gain of 1.15. Playback and resumed
training use the checkpoint's gain, with a fallback of 1.0 for older checkpoints.
Set `--longitudinal-gain 1.0` to run a baseline without the gain.
`--command-smoothing` penalizes squared changes in the normalized force commands
after gain and clipping, before the traction limit. It defaults to 0.05, and 0
disables it. Smoothing starts with the second command of each episode.
Use `--episode-seconds 270 330` to sample each episode's timeout uniformly
between the two bounds. A single value sets a fixed timeout. The actor observes
speed, heading, track widths, lateral offset, left and right boundary points at 20 lookahead
distances from 0 to 400 m, the previous normalized force command, and the latest
applied longitudinal and lateral acceleration. The previous command is the
pair used by smoothing after gain and clipping and before traction limiting.
It starts at zero for centerline and planned starts. It takes the place of the
two lateral coordinates at 0 m, which are already represented by the track widths.

Training logs reward, speed, track offset, off-track rate, lap times, throughput,
and PPO diagnostics to Weights & Biases. `ppo/ESS_per_timestep` averages the
GRU's effective sample size across sequence timesteps. The MLP logs
`ppo/ESS` over its flat minibatch. Episode reward and progress are divided
by each completed episode's step count before averaging. The default
`--wandb-mode offline` stores the run alongside the policy. Use
`--wandb-mode online --wandb-project ai-racing` to sync during training. Online
runs read `WANDB_API_KEY` from the repository's ignored `.env` file when the
key isn't already set in the environment. Use `--wandb-mode disabled` for a local test.
Use `train.py --help` to see the available rollout and optimizer settings.

PPO also logs post-`tanh` policy standard deviation and sample counts by track
phase. The planner saves `track_phases.csv` with each lap. Its plots color the
corner phases and mark where planned braking begins. The braking window starts
20% of the planned zone's length earlier, capped at 50 m. Set
`--braking-lead-percent` and `--max-braking-lead-m` to tune it. The braking
label can overlap a straight or corner phase, including during trail braking.
`--phase-plan` selects the plan used for these diagnostics. It defaults to the
episode reset plan, the progress plan, or the latest plan for the selected track.
Without a plan,
PPO uses the track geometry for the corner phases. Training saves a copy of the
phase labels with its checkpoint. To label an existing plan and refresh its
plots, run:

```sh
uv run --locked python plan.py --phases-from runs/planning/spielberg_latest --view
```

PPO adapts the learning rate before each minibatch update using the KL
divergence from the rollout policy to the current policy. The default target
is `--desired-kl 0.01`. Set `--desired-kl 0` for a fixed learning rate.
W&B tracks the measured KL and the current learning rate.

Use `train.py --resume` to continue from the latest checkpoint, or pass
`--checkpoint PATH` to pick a particular policy. `--updates` sets the number
of additional training updates. The saved simulator and PPO settings provide
defaults for continuation, and YAML and CLI settings can override them.
Each continuation starts a new run with fresh rollouts. Checkpoints include the
critic and optimizer state. Checkpoints created before previous-command
observations require fresh training for the current observation layout.

A completed training run saves `policy.pt` and refreshes
`runs/training/ppo/latest.pt`. `play.py --controller ppo` uses the latest policy
and its saved track, vehicle parameters, starting speed, and time steps. Pick a
specific run with `--checkpoint PATH`. PPO playback measures progress along the
centerline and takes deterministic actions. The replay video shows the lookahead
points on both boundaries in purple, with distances labeled in the overhead view.
The markers update at the policy's control ticks. For PPO, `--reference opt`
shows the optimized line in the plots and video. If the plan includes speeds,
the speed chart and replay compare the car's speed to the planned speed at its
current station. Use `--racing-line` to choose a saved plan, or use the circuit's
bundled line where available.

```sh
uv run --locked python play.py --controller ppo --reference opt \
  --racing-line runs/planning/spielberg_latest
```

## Controller contract

`Controller.step` takes a TensorDict of named observations and returns an action
tensor on the rollout device, preserving the leading environment batch
dimensions. `reset()` clears per-episode state for the whole batch.
`reset(mask)` clears it for the selected environments. `save(path)` and
`load(path)` persist and restore controller parameters.

Training belongs in experiment entry points so online and offline methods can
accept the inputs they need. Use `logging.getLogger(__name__)` in modules and
call `configure_logging()` from entry points.
