"""Offscreen PyQtGraph plots and video for recorded rollouts."""

from collections.abc import Iterable, Iterator
import subprocess
from html import escape
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtGui
from tqdm import tqdm

from ai_racing.simulation.rollout import Rollout
from ai_racing.tracks import Track

from .comparison_scene import ComparisonScene, comparison_cars, comparison_report
from .playback_scene import (
    BACKGROUND, DRIVEN, PlaybackScene, add_circuit, add_telemetry_plots, add_traction_envelope,
)
from .timeline import DEFAULT_CAMERA_WIDTH_M, PlaybackTimeline, frame_times

if TYPE_CHECKING:
    from .controller_overlays import ControllerOverlay


def save_plots(
    path: Path,
    track: Track,
    line: np.ndarray | None,
    rollout: Rollout,
    *,
    acceleration_limits: tuple[float, float],
    acceleration_envelope: np.ndarray | None = None,
    label: str | None = None,
) -> None:
    window = pg.GraphicsLayoutWidget()
    window.setBackground(BACKGROUND)
    window.resize(1400, 900)
    window.ci.layout.setColumnStretchFactor(0, 3)
    window.ci.layout.setColumnStretchFactor(1, 2)
    lap_times = rollout.metrics()["clean_lap_times_s"]
    if len(lap_times) == 1:
        lap_label = f"Clean lap {lap_times[0]:.2f} s"
    elif lap_times:
        lap_label = f"{len(lap_times)} clean laps · Best {min(lap_times):.2f} s · Last {lap_times[-1]:.2f} s"
    else:
        lap_label = f"0 clean laps · {rollout.time[-1]:.2f} s elapsed"
    if rollout.first_off_track_s is not None:
        lap_label += f" · Off track at {rollout.first_off_track_s:.2f} s"
    if label:
        lap_label = f"{escape(label)} · {lap_label}"
    window.addLabel(lap_label, row=0, col=0, colspan=2, color="#e0e9f4", size="14pt")

    plots = add_telemetry_plots(window, rollout, row=1, col=1)
    views = window.addLayout(row=1, col=0, rowspan=len(plots))
    views.layout.setRowStretchFactor(0, 3)
    views.layout.setRowStretchFactor(1, 2)
    diagram = views.addPlot(row=0, col=0, title="Driven path and reference")
    legend = diagram.addLegend()
    center, _ = add_circuit(diagram, track, line)
    legend.addItem(center, "Track centerline")
    diagram.plot(*rollout.position.T, pen=pg.mkPen(DRIVEN, width=2), name="Driven path")
    traction = views.addPlot(row=1, col=0, title="Traction envelope")
    traction.addLegend(offset=(8, 8), labelTextSize="8pt")
    add_traction_envelope(traction, acceleration_limits, rollout.acceleration, acceleration_envelope)
    ax, ay = rollout.acceleration.T
    traction.addItem(pg.ScatterPlotItem(
        x=ay, y=ax, size=4, pen=None, brush=pg.mkBrush(69, 206, 255, 120), name="Applied acceleration",
    ), ignoreBounds=True)

    plots[-1].setXRange(rollout.time[0], rollout.time[-1], padding=0)
    _save_window(path, window)


def _save_window(path: Path, window: pg.GraphicsLayoutWidget) -> None:
    window.show()
    pg.mkQApp().processEvents()
    try:
        if not window.grab().save(str(path)):
            raise OSError(f"Could not save {path}")
    finally:
        window.close()


def save_video(
    path: Path,
    track: Track,
    line: np.ndarray,
    rollout: Rollout,
    *,
    reference_speed: np.ndarray,
    acceleration_limits: tuple[float, float],
    ffmpeg: str,
    fps: int,
    playback_rate: float,
    camera_width: float = DEFAULT_CAMERA_WIDTH_M,
    acceleration_envelope: np.ndarray | None = None,
    overlay: "ControllerOverlay | None" = None,
    label: str | None = None,
) -> None:
    timeline = PlaybackTimeline.from_rollout(
        rollout, fps=fps, playback_rate=playback_rate, camera_width=camera_width
    )
    scene = PlaybackScene(
        track, line, rollout, timeline, reference_speed=reference_speed,
        acceleration_limits=acceleration_limits, camera_width=camera_width, playback_rate=playback_rate,
        acceleration_envelope=acceleration_envelope,
        overlay=overlay, label=label,
    )
    _save_scene(path, scene, len(timeline.time), ffmpeg=ffmpeg, fps=fps)


def save_comparison(
    output: Path,
    track: Track,
    line: np.ndarray | None,
    rollouts: dict[str, Rollout],
    *,
    num_laps: int,
    acceleration_limits: tuple[float, float],
    acceleration_envelope: np.ndarray,
    ffmpeg: str,
    fps: int,
    playback_rate: float,
    camera_width: float = DEFAULT_CAMERA_WIDTH_M,
) -> None:
    cars = comparison_cars(rollouts)
    end_time = max(rollout.time[-1] for rollout in rollouts.values())
    window = comparison_report(track, line, cars, acceleration_limits, acceleration_envelope, end_time)
    _save_window(output / "plots.png", window)

    times = frame_times(0, end_time, fps=fps, playback_rate=playback_rate)
    scene = ComparisonScene(
        track, line, cars, times, num_laps=num_laps, acceleration_limits=acceleration_limits,
        acceleration_envelope=acceleration_envelope, camera_width=camera_width, playback_rate=playback_rate,
    )
    _save_scene(output / "rollout.mp4", scene, len(times), ffmpeg=ffmpeg, fps=fps)


def _save_scene(
    path: Path, scene: PlaybackScene | ComparisonScene, count: int, *, ffmpeg: str, fps: int,
) -> None:
    scene.window.show()
    pg.mkQApp().processEvents()
    try:
        _encode_mp4(
            path, _render_frames(scene, count), ffmpeg=ffmpeg, fps=fps,
            width=scene.window.width(), height=scene.window.height(),
        )
    finally:
        scene.window.close()


def _render_frames(scene: PlaybackScene | ComparisonScene, count: int) -> Iterator[memoryview]:
    window = scene.window
    frame = QtGui.QImage(window.width(), window.height(), QtGui.QImage.Format.Format_RGB888)
    for index in tqdm(range(count), colour="green", desc="Rendering", unit="frame", ncols=80):
        scene.seek(index)
        painter = QtGui.QPainter(frame)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            window.render(painter)
        finally:
            painter.end()
        yield frame.bits()


def _encode_mp4(
    path: Path, frames: Iterable[memoryview], *, ffmpeg: str, fps: int, width: int, height: int
) -> None:
    partial = path.with_suffix(".partial.mp4")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial),
    ]
    try:
        with TemporaryFile() as errors:
            pipe_error = None
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as encoder:
                assert encoder.stdin is not None
                try:
                    for frame in frames:
                        encoder.stdin.write(frame)
                    encoder.stdin.close()
                except BrokenPipeError as exc:
                    pipe_error = exc
            if encoder.returncode or pipe_error:
                errors.seek(0)
                raise RuntimeError(f"FFmpeg video encoding failed\n{errors.read().decode(errors='replace')}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
