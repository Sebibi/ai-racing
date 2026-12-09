# Development checks

Run these commands from the repository root. `uv sync --locked` installs CPU
PyTorch. Run `uv sync --locked --extra cuda` for the CUDA build, then use
`uv run --locked --extra cuda python -m pytest` to exercise the CUDA test case
on a machine with a compatible GPU and driver.

## Start with scoped tests

| Change | Check |
| --- | --- |
| Track geometry, splines, or CSVs | `uv run --locked python -m pytest tests/tracks` |
| Controller, physics, timing, or telemetry | `uv run --locked python -m pytest tests/controllers tests/simulation` |
| PPO training or checkpoint handoff | `uv run --locked python -m pytest tests/experiments tests/simulation/test_racing_env.py` |
| Planner, traction constraints, or plan export | `uv run --locked python -m pytest tests/planning tests/simulation` |
| Camera, frame sampling, or speed colors | `uv run --locked python -m pytest tests/rendering` |

Use `uv run --locked python -m pytest` for a full check. The planner tests
include an analytic circle case, saved speed-profile loading, and
between-node traction checks. The simulation tests cover mismatched physics
and control periods. Tests run without opening a Qt window.

## Benchmark physics and PPO throughput

```sh
uv run --locked python benchmark_physics.py --cpu-threads 1 4 16
uv run --locked python benchmark_training.py --cpu-threads 1 4 16
```

Both scripts compare a grid of `--num-envs` batch sizes and `--cpu-threads`
counts. `Speedup` is relative to one car and one thread. `Thread gain` is
relative to one thread at the same batch size. The table reports the median
and range across repeated timed trials after warmup.

The physics benchmark runs the same initial states and force commands through
the vehicle model in each trial and checks that final states agree with the
serial run. The PPO benchmark uses the real environment and optimizer with
fixed transitions per update, number of minibatches, and epochs. Larger environment
batches give shorter per-car rollouts at the same update size. The training
benchmark measures throughput and runs without W&B or checkpoint writes.

To match a rollout of 64 cars at 128 steps per car, use
`benchmark_training.py --num-envs 64 --frames-per-update 8192 --cpu-threads 1 16`.
Both scripts accept `--device auto` to select CUDA when available and CPU
otherwise. Use `--device cuda` to request CUDA explicitly.

## Short playback check

This exercises the playback CLI, headless Qt rendering, and H.264 encoding.
It uses FFmpeg with `libx264` on PATH. `ffprobe` reports the video stream.

```sh
smoke_dir="$(mktemp -d)"
uv run --locked python play.py --track spielberg --num-laps 1 \
  --playback-rate 240 --fps 10 --output-dir "$smoke_dir/play"
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height \
  "$smoke_dir/play/rollout.mp4"
```

Inspect `metrics.json`, `plots.png`, and a frame from `rollout.mp4` when
changing the scene or telemetry. The video should show the reference and
vehicle, aligned chart cursors, the whole-track map, and the grip marker.
For track geometry alone, `uv run --locked python -m ai_racing.rendering.view_tracks --snapshot`
refreshes `.track-previews/latest.png`.

## Check the planner-to-playback handoff

The same saved result can be plotted and used as a speed-profile reference.
The planner CLI also refreshes `runs/planning/oval_latest` for the track
selected here.

```sh
smoke_dir="$(mktemp -d)"
uv run --locked python plan.py --track oval --max-speed 90 --output-dir "$smoke_dir/plan"
uv run --locked python -m ai_racing.rendering.view_plan "$smoke_dir/plan"
uv run --locked python play.py --reference opt --racing-line "$smoke_dir/plan" \
  --physics-dt 0.02 --controller-dt 0.02 --num-laps 1 --fps 10 \
  --playback-rate 20 --output-dir "$smoke_dir/play"
```

Check solver status and predicted lap time in `plan/summary.json`, the
line and traction plot in `plan/plots.png`, and the selected model and
reference in `play/metrics.json`. For a numerical comparison, use the same
track, model parameters, reference, and time steps in both runs.
