"""Shared telemetry plots and the overhead playback scene."""

import math
from html import escape
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from ai_racing.simulation.rollout import ControlTrace, Rollout
from ai_racing.tracks import Track

from .speed_colors import SpeedScale
from .timeline import PlaybackTimeline
from .track import plot_track

if TYPE_CHECKING:
    from .controller_overlays import ControllerOverlay

BACKGROUND = "#111925"
DRIVEN = "#45ceff"
_REFERENCE = "#f4c56b"
_LONGITUDINAL = "#83d7a1"
_LATERAL = "#b9a9ff"
_OFFSET = "#ff9d8c"
_TELEMETRY_WINDOW_S = 12.0
_TRAIL_WINDOW_S = 2.0
_SPEED_COLORS = ("#ff5d64", "#ffd166", "#56dc91")
_SPEED_COLOR_COUNT = 32


def add_circuit(
    plot: pg.PlotItem, track: Track, reference: np.ndarray | None = None
) -> tuple[pg.PlotDataItem, pg.PlotDataItem]:
    left, right, center, start = plot_track(plot, track, samples=2048)
    center.setPen(pg.mkPen("#a9bdd1", width=1.5, style=QtCore.Qt.PenStyle.DotLine))
    road = pg.FillBetweenItem(left, right, brush=pg.mkBrush("#2c3a4b"))
    road.setZValue(-1)
    plot.addItem(road, ignoreBounds=True)
    if reference is not None:
        plot.plot(
            *reference.T,
            pen=pg.mkPen(_REFERENCE, width=2, style=QtCore.Qt.PenStyle.DashLine),
            antialias=True, name="Optimized line",
        )
    return center, start


def add_telemetry_plots(
    window: pg.GraphicsLayoutWidget, rollout: Rollout, *, row: int, col: int
) -> tuple[pg.PlotItem, ...]:
    """Build time-linked telemetry plots for reports and video."""
    plots = add_telemetry_axes(window, row=row, col=col, show_force=rollout.control is not None)
    speed, acceleration, *_, error = plots
    if rollout.control is not None:
        _plot_tire_forces(plots[2], rollout.control, rollout.time[-1])
    for plot in (speed, acceleration):
        plot.addLegend(offset=(8, 8), labelTextSize="8pt")

    actual = 3.6 * rollout.speed
    target = 3.6 * rollout.target_speeds
    speed.plot(rollout.time, actual, pen=pg.mkPen(DRIVEN, width=2.5), antialias=True, name="Actual")
    speed.plot(
        rollout.time, target,
        pen=pg.mkPen(_REFERENCE, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
        antialias=True, name="Reference",
    )
    speed.setYRange(
        min(float(actual.min()), float(target.min()) - 2),
        max(float(actual.max()), float(target.max()) + 2),
    )

    ax, ay = rollout.acceleration.T
    for values, color, label in ((ax, _LONGITUDINAL, "ax · forward"), (ay, _LATERAL, "ay · left")):
        acceleration.plot(
            rollout.time, values, stepMode="center", pen=pg.mkPen(color, width=2),
            antialias=True, name=label,
        )
    acceleration_range = max(float(np.abs(rollout.acceleration).max()), 1.0)
    acceleration.setYRange(-acceleration_range, acceleration_range)

    error.plot(rollout.time, rollout.cross_track_error, pen=pg.mkPen(_OFFSET, width=2), antialias=True)
    error_range = max(float(np.abs(rollout.cross_track_error).max()), 0.1)
    error.setYRange(-error_range, error_range)
    return plots


def add_telemetry_axes(
    window: pg.GraphicsLayoutWidget, *, row: int, col: int, show_force: bool,
) -> tuple[pg.PlotItem, ...]:
    speed = window.addPlot(row=row, col=col, title="Speed")
    speed.setLabel("left", "Speed", units="km/h")
    acceleration = window.addPlot(row=row + 1, col=col, title="Body acceleration")
    acceleration.setLabel("left", "Acceleration", units="m/s²")
    plots = [speed, acceleration]
    if show_force:
        force = window.addPlot(row=row + 2, col=col, title="Tire force")
        force.setLabel("left", "Force", units="kN")
        plots.append(force)
    error = window.addPlot(row=row + len(plots), col=col, title="Cross-track error")
    error.setLabel("left", "Offset", units="m")
    error.setLabel("bottom", "Simulation time", units="s")
    plots.append(error)
    for plot in plots:
        plot.showGrid(x=True, y=True, alpha=0.18)
        plot.getAxis("left").setWidth(80)
        plot.getAxis("left").enableAutoSIPrefix(False)
    for plot in plots[:-1]:
        plot.setXLink(error)
        plot.getAxis("bottom").setStyle(showValues=False)
    for plot in plots[1:]:
        zero = pg.InfiniteLine(angle=0, pos=0, pen=pg.mkPen("#556579"))
        zero.setZValue(-1)
        plot.addItem(zero, ignoreBounds=True)
    return tuple(plots)


def _plot_tire_forces(plot: pg.PlotItem, control: ControlTrace, end_time: float) -> None:
    """Show requested and limited forces held from one control tick to the next."""
    plot.addLegend(offset=(8, 8), labelTextSize="8pt", colCount=2)
    times = np.append(control.time, end_time)
    requested = control.requested_force / 1000
    applied = control.applied_force / 1000
    for axis, color, label in ((0, _LONGITUDINAL, "Fx"), (1, _LATERAL, "Fy")):
        muted = pg.mkColor(color)
        muted.setAlpha(140)
        plot.plot(
            times, applied[:, axis], stepMode="center", pen=pg.mkPen(muted, width=2),
            antialias=True, name=f"Applied {label}",
        )
        plot.plot(
            times, requested[:, axis], stepMode="center",
            pen=pg.mkPen(color, width=2, style=QtCore.Qt.PenStyle.DashLine),
            antialias=True, name=f"Requested {label}",
        )
    limit = max(float(np.abs(requested).max()), float(np.abs(applied).max()), 0.1)
    plot.setYRange(-limit, limit)


class PlaybackScene:
    """Keep Qt items alive across frames and update only the moving elements."""

    def __init__(
        self,
        track: Track,
        reference: np.ndarray,
        rollout: Rollout,
        timeline: PlaybackTimeline,
        *,
        reference_speed: np.ndarray,
        acceleration_limits: tuple[float, float],
        camera_width: float,
        playback_rate: float,
        acceleration_envelope: np.ndarray | None = None,
        overlay: "ControllerOverlay | None" = None,
        label: str | None = None,
    ) -> None:
        self._rollout = rollout
        self._timeline = timeline
        self._camera_width = camera_width
        self._playback_rate = playback_rate
        self._overlay = overlay
        scale = SpeedScale.from_speeds(rollout.speed, reference_speed)
        colormap = pg.ColorMap([0, 0.5, 1], _SPEED_COLORS)
        colors = colormap.map(np.linspace(0, 1, _SPEED_COLOR_COUNT), mode="qcolor")
        self._car_brushes = tuple(pg.mkBrush(color) for color in colors)
        self._car_color_indices = scale.indices(timeline.speed, len(colors))

        self.window = pg.GraphicsLayoutWidget()
        self.window.setBackground(BACKGROUND)
        self.window.resize(1280, 720)
        self.window.ci.layout.setColumnStretchFactor(0, 3)
        self.window.ci.layout.setColumnStretchFactor(1, 2)
        status_row = 0
        if label:
            self.window.addLabel(escape(label), row=0, col=0, colspan=2, color="#e0e9f4", size="13pt")
            status_row = 1
        self._status = self.window.addLabel("Playback", row=status_row, col=0, colspan=2, size="13pt")
        plots = add_telemetry_plots(self.window, rollout, row=status_row + 1, col=1)
        views = self.window.addLayout(row=status_row + 1, col=0, rowspan=len(plots))
        views.layout.setRowStretchFactor(0, 3)
        views.layout.setRowStretchFactor(2, 1)
        chase = views.addPlot(row=0, col=0, colspan=2, title=f"Overhead · {camera_width:g} m wide")
        center, start = add_circuit(chase, track)
        _add_speed_line(chase, reference, reference_speed, scale, colors)
        chase.hideAxis("bottom")
        chase.hideAxis("left")
        self._trail = chase.plot(pen=pg.mkPen(DRIVEN, width=2), antialias=True)
        self._car = car_marker()
        chase.addItem(self._car, ignoreBounds=True)
        self._view = chase.getViewBox()
        self._view.disableAutoRange()

        legend = pg.ColorBarItem(
            values=(3.6 * scale.minimum, 3.6 * scale.maximum),
            colorMap=colormap, label="Reference and car speed (km/h)", width=8,
            orientation="horizontal", interactive=False, colorMapMenu=False,
        )
        views.addItem(legend, row=1, col=0, colspan=2)
        minimap = views.addPlot(row=2, col=0, title="Track overview")
        self._map_car = add_minimap(minimap, center, start)
        if self._overlay is not None:
            self._overlay.attach(chase, minimap)
        traction = views.addPlot(row=2, col=1, title="Traction envelope")
        add_traction_envelope(traction, acceleration_limits, rollout.acceleration, acceleration_envelope)
        self._grip_marker = pg.ScatterPlotItem(size=10, brush=pg.mkBrush(DRIVEN), pen=pg.mkPen("w"))
        traction.addItem(self._grip_marker, ignoreBounds=True)

        self._time_plot = plots[-1]
        self._playheads = tuple(
            pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#e0e9f4"))
            for _ in plots
        )
        for plot, cursor in zip(plots, self._playheads, strict=True):
            plot.addItem(cursor, ignoreBounds=True)
        self._time_span = min(_TELEMETRY_WINDOW_S, rollout.time[-1] - rollout.time[0])

    def seek(self, frame: int) -> None:
        timeline = self._timeline
        time = float(timeline.time[frame])
        position = timeline.position[frame]
        brush = self._car_brushes[self._car_color_indices[frame]]
        self._car.setPos(*position)
        self._car.setRotation(math.degrees(timeline.yaw[frame]))
        self._car.setBrush(brush)
        self._map_car.setData(x=[position[0]], y=[position[1]], brush=brush)
        if self._overlay is not None:
            self._overlay.seek(time)
        start, end = np.searchsorted(self._rollout.time, [time - _TRAIL_WINDOW_S, time])
        trail = np.vstack((self._rollout.position[start:end], position))
        self._trail.setData(*trail.T)

        center_x, center_y = timeline.camera_center[frame]
        half_width = self._camera_width / 2
        half_height = half_width * self._view.height() / self._view.width()
        self._view.setRange(
            xRange=(center_x - half_width, center_x + half_width),
            yRange=(center_y - half_height, center_y + half_height),
            padding=0,
        )
        view_start = min(
            max(time - self._time_span * 0.75, self._rollout.time[0]),
            self._rollout.time[-1] - self._time_span,
        )
        self._time_plot.setXRange(view_start, view_start + self._time_span, padding=0)
        for cursor in self._playheads:
            cursor.setValue(time)

        ax, ay = timeline.acceleration[frame]
        self._grip_marker.setData(x=[ay], y=[ax])
        self._status.setText(
            f"{time:.2f} s &nbsp; · &nbsp; "
            f"Speed {3.6 * timeline.speed[frame]:.1f} / {3.6 * timeline.target_speed[frame]:.1f} km/h"
            f" &nbsp; · &nbsp; ax {ax:+.1f} / ay {ay:+.1f} m/s²"
            f" &nbsp; · &nbsp; Offset {timeline.cross_track_error[frame]:+.2f} m"
            f" &nbsp; · &nbsp; {self._playback_rate:g}× playback",
            color="#e0e9f4", size="13pt",
        )


def _add_speed_line(
    plot: pg.PlotItem,
    line: np.ndarray,
    speeds: np.ndarray,
    scale: SpeedScale,
    colors: list[QtGui.QColor],
) -> None:
    # Batch disconnected segments of the same color into a single Qt curve.
    segment_speed = (speeds[:-1] + speeds[1:]) / 2
    indices = scale.indices(segment_speed, len(colors))
    for color_index in np.unique(indices):
        starts = np.flatnonzero(indices == color_index)
        endpoints = np.column_stack((starts, starts + 1)).ravel()
        plot.plot(
            *line[endpoints].T, connect="pairs", antialias=True,
            pen=pg.mkPen(colors[color_index], width=2.5),
        )


def add_minimap(
    plot: pg.PlotItem, center: pg.PlotDataItem, start: pg.PlotDataItem
) -> pg.ScatterPlotItem:
    plot.setAspectLocked()
    plot.hideAxis("left")
    plot.hideAxis("bottom")
    plot.plot(*center.getData(), pen=pg.mkPen("#a9bdd1", width=2), antialias=True)
    plot.plot(*start.getData(), pen=pg.mkPen(_REFERENCE, width=2))
    marker = pg.ScatterPlotItem(size=10, pen=pg.mkPen("w"))
    plot.addItem(marker, ignoreBounds=True)
    return marker


def add_traction_envelope(
    plot: pg.PlotItem, limits: tuple[float, float], acceleration: np.ndarray, envelope: np.ndarray | None
) -> None:
    plot.setAspectLocked()
    plot.setLabel("bottom", "ay", units="m/s²")
    plot.setLabel("left", "ax", units="m/s²")
    plot.showGrid(x=True, y=True, alpha=0.18)
    if envelope is None:
        max_ax, max_ay = limits
        angles = np.linspace(0, 2 * np.pi, 181)
        ax, ay = max_ax * np.cos(angles), max_ay * np.sin(angles)
    else:
        ax, ay = envelope.T
    plot.plot(ay, ax, pen=pg.mkPen("#b3c6d9", width=2), antialias=True, name="Traction limit")
    observed_ay = float(np.abs(acceleration[:, 1]).max())
    span_x = max(float(np.abs(ay).max()), observed_ay)
    min_ax = min(float(ax.min()), float(acceleration[:, 0].min()))
    max_ax = max(float(ax.max()), float(acceleration[:, 0].max()))
    plot.setRange(xRange=(-span_x, span_x), yRange=(min_ax, max_ax), padding=0.08)


def car_marker(color: str = DRIVEN) -> QtWidgets.QGraphicsPathItem:
    """An illustrative car silhouette in local forward/left coordinates."""
    outline = QtGui.QPainterPath()
    outline.moveTo(2.6, 0)
    outline.lineTo(1.1, 0.95)
    outline.lineTo(-2.3, 0.85)
    outline.lineTo(-2.3, -0.85)
    outline.lineTo(1.1, -0.95)
    outline.closeSubpath()
    car = QtWidgets.QGraphicsPathItem(outline)
    car.setPen(pg.mkPen("w", width=1.5))
    car.setBrush(pg.mkBrush(color))
    car.setZValue(5)
    return car
