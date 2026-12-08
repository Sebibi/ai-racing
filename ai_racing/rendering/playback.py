"""Offscreen PyQtGraph plots and video for a recorded rollout."""

import subprocess
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtGui

from ai_racing.simulation.rollout import Rollout
from ai_racing.tracks import Track

from .track import plot_track

_REFERENCE = "#f4c56b"
_DRIVEN = "#38bdf8"


def save_plots(path: Path, track: Track, line: np.ndarray, rollout: Rollout) -> None:
    window = pg.GraphicsLayoutWidget()
    window.resize(1260, 780)
    diagram = window.addPlot(row=0, col=0, rowspan=2, title="Driven path and reference")
    plot_track(diagram, track, samples=2048)
    diagram.addLegend()
    diagram.plot(*line.T, pen=pg.mkPen(_REFERENCE, width=2), name="Reference")
    diagram.plot(*rollout.position.T, pen=pg.mkPen(_DRIVEN, width=2), name="Vehicle")

    speed = window.addPlot(row=0, col=1, title="Speed")
    speed.setLabel("left", "Speed", units="m/s")
    speed.addLegend()
    speed.plot(rollout.time, rollout.speed, pen=pg.mkPen(_DRIVEN, width=2), name="Vehicle")
    speed.plot(
        rollout.time, np.full(rollout.time.shape, rollout.target_speed),
        pen=pg.mkPen(_REFERENCE, width=2), name="Target",
    )
    speed.setYRange(
        min(float(rollout.speed.min()), rollout.target_speed - 0.5),
        max(float(rollout.speed.max()), rollout.target_speed + 0.5),
    )
    error = window.addPlot(row=1, col=1, title="Cross-track error")
    error.setLabel("left", "Offset", units="m")
    error.setLabel("bottom", "Time", units="s")
    error.plot(rollout.time, rollout.cross_track_error, pen=pg.mkPen(_DRIVEN, width=2))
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
    ffmpeg: str,
    fps: int,
    playback_rate: float,
) -> None:
    window = pg.GraphicsLayoutWidget()
    width, height = 960, 720
    window.resize(width, height)
    status = window.addLabel("")
    window.nextRow()
    plot = window.addPlot()
    plot_track(plot, track, samples=2048)
    plot.plot(*line.T, pen=pg.mkPen(_REFERENCE, width=2))
    trail = plot.plot(pen=pg.mkPen(_DRIVEN, width=3))
    car = pg.ScatterPlotItem(size=13, brush=pg.mkBrush(_DRIVEN), pen=pg.mkPen("w"))
    plot.addItem(car, ignoreBounds=True)
    window.show()
    app = pg.mkQApp()
    app.processEvents()
    plot.disableAutoRange()

    frame = QtGui.QImage(width, height, QtGui.QImage.Format.Format_RGB888)
    simulation_step = playback_rate / fps
    times = np.arange(0, rollout.time[-1], simulation_step)
    indices = np.searchsorted(rollout.time, np.append(times, rollout.time[-1]))
    partial = path.with_suffix(".partial.mp4")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial),
    ]
    try:
        with TemporaryFile() as errors:
            pipe_error = None
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as encoder:
                assert encoder.stdin is not None
                try:
                    for index in indices:
                        t = rollout.time[index]
                        tail = np.searchsorted(rollout.time, t - 8)
                        trail.setData(*rollout.position[tail:index + 1].T)
                        car.setData(rollout.position[index:index + 1, 0], rollout.position[index:index + 1, 1])
                        status.setText(
                            f"{t:.1f} s &nbsp; · &nbsp; {rollout.speed[index] * 3.6:.1f} km/h"
                            f" &nbsp; · &nbsp; Offset {rollout.cross_track_error[index]:+.2f} m"
                            f" &nbsp; · &nbsp; {playback_rate:g}× playback"
                        )
                        painter = QtGui.QPainter(frame)
                        try:
                            window.render(painter)
                        finally:
                            painter.end()
                        encoder.stdin.write(frame.bits())
                    encoder.stdin.close()
                except BrokenPipeError as exc:
                    pipe_error = exc
            if encoder.returncode or pipe_error:
                errors.seek(0)
                raise RuntimeError(f"FFmpeg video encoding failed\n{errors.read().decode(errors='replace')}")
        partial.replace(path)
    finally:
        window.close()
        partial.unlink(missing_ok=True)
