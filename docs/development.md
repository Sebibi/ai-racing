# Development checks

Run these commands from the repository root. `uv sync --locked` sets up the
environment. The lockfile selects CPU PyTorch, and the CUDA case in the
test suite runs when a CUDA-enabled build is available.

## Start with scoped tests

| Change | Check |
| --- | --- |
| Track geometry, splines, or CSVs | `uv run --locked python -m pytest tests/tracks` |
| Controller, physics, timing, or telemetry | `uv run --locked python -m pytest tests/controllers tests/simulation` |
| Planner, traction constraints, or plan export | `uv run --locked python -m pytest tests/planning tests/simulation` |
| Camera, frame sampling, or speed colors | `uv run --locked python -m pytest tests/rendering` |

Use `uv run --locked python -m pytest` for a full check. The planner tests
include an analytic circle case, saved speed-profile loading, and
between-node traction checks. The simulation tests cover mismatched physics
and control periods. Tests run without opening a Qt window.

## Short playback check

This exercises the playback CLI, headless Qt rendering, and H.264 encoding.
It uses FFmpeg with `libx264` on PATH. `ffprobe` reports the video stream.

```sh
smoke_dir="$(mktemp -d)"
uv run --locked python play.py --track spielberg --seconds 1 \
  --playback-rate 1 --fps 10 --output-dir "$smoke_dir/play"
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
  --physics-dt 0.02 --controller-dt 0.02 --seconds 2 --fps 10 \
  --playback-rate 1 --output-dir "$smoke_dir/play"
```

Check solver status and predicted lap time in `plan/summary.json`, the
line and traction plot in `plan/plots.png`, and the selected model and
reference in `play/metrics.json`. For a numerical comparison, use the same
track, model parameters, reference, and time steps in both runs.
