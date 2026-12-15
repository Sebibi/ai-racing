"""Build synchronized plots and an overhead replay for multiple rollouts."""

import math
from colorsys import hsv_to_rgb
from dataclasses import dataclass
from html import escape

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore

from ai_racing.simulation.rollout import Rollout
from ai_racing.tracks import Track

from .playback_scene import (
    BACKGROUND, add_circuit, add_minimap, add_telemetry_axes, add_traction_envelope, car_marker,
)
from .timeline import PlaybackTimeline

_CAR_COLORS = ("#45ceff", "#ff9d8c", "#83d7a1", "#c7afff", "#f4c56b", "#ff91ca")


@dataclass(frozen=True)
class ComparisonCar:
    label: str
    rollout: Rollout
    color: str
    lap_times: list[float]


def comparison_cars(rollouts: dict[str, Rollout]) -> list[ComparisonCar]:
    colors = list(_CAR_COLORS)
    for index in range(len(colors), len(rollouts)):
        rgb = hsv_to_rgb(index * 0.618034 % 1, 0.65, 0.95)
        colors.append("#" + "".join(f"{round(255 * channel):02x}" for channel in rgb))
    return [
        ComparisonCar(label, rollout, color, rollout.metrics()["clean_lap_times_s"])
        for (label, rollout), color in zip(rollouts.items(), colors[:len(rollouts)], strict=True)
    ]


def _comparison_layout(
    cars: list[ComparisonCar], *, width: int, height: int,
) -> tuple[pg.GraphicsLayoutWidget, pg.LabelItem, list[pg.LabelItem], tuple[pg.PlotItem, ...], pg.GraphicsLayout]:
    key_rows = math.ceil(len(cars) / 3)
    window = pg.GraphicsLayoutWidget()
    window.setBackground(BACKGROUND)
    window.resize(width, height + 22 * (key_rows - 1))
    window.ci.layout.setColumnStretchFactor(0, 3)
    window.ci.layout.setColumnStretchFactor(1, 2)
    window.ci.layout.setRowFixedHeight(0, 28)
    window.ci.layout.setRowFixedHeight(1, 22 * key_rows)
    heading = window.addLabel("Controller comparison", row=0, col=0, colspan=2, color="#e0e9f4", size="13pt")
    key = window.addLayout(row=1, col=0, colspan=2)
    key.layout.setContentsMargins(0, 0, 0, 0)
    labels = [
        key.addLabel(escape(car.label), row=index // 3, col=index % 3, color=car.color, size="10pt")
        for index, car in enumerate(cars)
    ]
    plots = _add_comparison_telemetry(window, cars)
    views = window.addLayout(row=2, col=0, rowspan=len(plots))
    return window, heading, labels, plots, views


def _add_comparison_telemetry(
    window: pg.GraphicsLayoutWidget, cars: list[ComparisonCar],
) -> tuple[pg.PlotItem, ...]:
    plots = add_telemetry_axes(window, row=2, col=1, show_force=any(car.rollout.control is not None for car in cars))
    speed, acceleration, *forces, error = plots
    speed.setTitle("Speed · dashed reference")
    acceleration.setTitle("Body acceleration · solid ax, dashed ay")
    error.setTitle("Cross-track error · each car’s tracking reference")
    if forces:
        forces[0].setTitle("Applied tire force · solid Fx, dashed Fy")
    for car in cars:
        rollout = car.rollout
        solid = pg.mkPen(car.color, width=2)
        dashed = pg.mkPen(car.color, width=1.5, style=QtCore.Qt.PenStyle.DashLine)
        speed.plot(rollout.time, 3.6 * rollout.speed, pen=solid, antialias=True)
        speed.plot(rollout.time, 3.6 * rollout.target_speeds, pen=dashed, antialias=True)
        ax, ay = rollout.acceleration.T
        acceleration.plot(rollout.time, ax, stepMode="center", pen=solid, antialias=True)
        acceleration.plot(rollout.time, ay, stepMode="center", pen=dashed, antialias=True)
        error.plot(rollout.time, rollout.cross_track_error, pen=solid, antialias=True)
        if forces and rollout.control is not None:
            time = np.append(rollout.control.time, rollout.time[-1])
            fx, fy = rollout.control.applied_force.T / 1000
            forces[0].plot(time, fx, stepMode="center", pen=solid, antialias=True)
            forces[0].plot(time, fy, stepMode="center", pen=dashed, antialias=True)
    return plots


def comparison_report(
    track: Track,
    line: np.ndarray | None,
    cars: list[ComparisonCar],
    acceleration_limits: tuple[float, float],
    acceleration_envelope: np.ndarray,
    end_time: float,
) -> pg.GraphicsLayoutWidget:
    window, _, labels, plots, views = _comparison_layout(cars, width=1400, height=900)
    views.layout.setRowStretchFactor(0, 3)
    views.layout.setRowStretchFactor(1, 2)
    diagram = views.addPlot(row=0, col=0, title="Driven paths and reference")
    legend = diagram.addLegend(offset=(8, -8))
    center, _ = add_circuit(diagram, track, line)
    legend.addItem(center, "Track centerline")
    traction = views.addPlot(row=1, col=0, title="Traction envelope")
    acceleration = np.concatenate([car.rollout.acceleration for car in cars])
    add_traction_envelope(traction, acceleration_limits, acceleration, acceleration_envelope)
    for car, label in zip(cars, labels, strict=True):
        if len(car.lap_times) == 1:
            summary = f"Clean lap {car.lap_times[0]:.2f} s"
        elif car.lap_times:
            summary = f"{len(car.lap_times)} clean laps · Best {min(car.lap_times):.2f} s"
        else:
            summary = f"0 clean laps · {car.rollout.time[-1]:.2f} s elapsed"
        label.setText(f"{escape(car.label)} · {summary}", color=car.color, size="10pt")
        diagram.plot(*car.rollout.position.T, pen=pg.mkPen(car.color, width=2), antialias=True)
        ax, ay = car.rollout.acceleration.T
        brush = pg.mkColor(car.color)
        brush.setAlpha(145)
        traction.addItem(pg.ScatterPlotItem(x=ay, y=ax, size=4, pen=None, brush=brush), ignoreBounds=True)
    plots[-1].setXRange(0, end_time, padding=0)
    return window


class ComparisonScene:
    """Draw every car at the same simulated time and fit them in the overhead view."""

    def __init__(
        self,
        track: Track,
        line: np.ndarray | None,
        cars: list[ComparisonCar],
        times: np.ndarray,
        *,
        num_laps: int,
        acceleration_limits: tuple[float, float],
        acceleration_envelope: np.ndarray,
        camera_width: float,
        playback_rate: float,
    ) -> None:
        self._series = cars
        self._times = times
        self._num_laps = num_laps
        self._camera_width = camera_width
        self._playback_rate = playback_rate
        self._timelines = [PlaybackTimeline.at_times(car.rollout, times, camera_width=camera_width) for car in cars]
        self._brushes = [pg.mkBrush(car.color) for car in cars]
        self.window, self._heading, self._labels, plots, views = _comparison_layout(cars, width=1280, height=720)
        views.layout.setRowStretchFactor(0, 3)
        views.layout.setRowStretchFactor(1, 2)
        chase = views.addPlot(row=0, col=0, colspan=2, title="Overhead")
        center, start = add_circuit(chase, track, line)
        chase.hideAxis("left")
        chase.hideAxis("bottom")
        self._view = chase.getViewBox()
        self._view.disableAutoRange()
        self._trails = []
        self._cars = []
        for car in cars:
            self._trails.append(chase.plot(pen=pg.mkPen(car.color, width=2), antialias=True))
            marker = car_marker(car.color)
            chase.addItem(marker, ignoreBounds=True)
            self._cars.append(marker)
        minimap = views.addPlot(row=1, col=0, title="Track overview")
        self._map_cars = add_minimap(minimap, center, start)
        traction = views.addPlot(row=1, col=1, title="Traction envelope")
        acceleration = np.concatenate([car.rollout.acceleration for car in cars])
        add_traction_envelope(traction, acceleration_limits, acceleration, acceleration_envelope)
        self._grip = pg.ScatterPlotItem(size=9, pen=pg.mkPen("w"))
        traction.addItem(self._grip, ignoreBounds=True)
        self._time_plot = plots[-1]
        self._playheads = []
        for plot in plots:
            cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#e0e9f4"))
            plot.addItem(cursor, ignoreBounds=True)
            self._playheads.append(cursor)

    def seek(self, frame: int) -> None:
        time = float(self._times[frame])
        positions = np.stack([timeline.position[frame] for timeline in self._timelines])
        camera_centers = np.stack([timeline.camera_center[frame] for timeline in self._timelines])
        grip = []
        grip_brushes = []
        for index, (car, timeline) in enumerate(zip(self._series, self._timelines, strict=True)):
            position = positions[index]
            self._cars[index].setPos(*position)
            self._cars[index].setRotation(math.degrees(timeline.yaw[frame]))
            rollout = car.rollout
            if time <= rollout.time[-1]:
                start, end = np.searchsorted(rollout.time, [time - 2.0, time])
                self._trails[index].setData(*np.vstack((rollout.position[start:end], position)).T)
                grip.append(timeline.acceleration[frame])
                grip_brushes.append(self._brushes[index])
            else:
                self._trails[index].setData([], [])
            if time < rollout.time[-1]:
                status = f"{3.6 * timeline.speed[frame]:.1f} km/h"
            elif len(car.lap_times) >= self._num_laps:
                status = f"Finished · {sum(car.lap_times):.2f} s"
            else:
                status = f"Stopped · {len(car.lap_times)} clean laps"
            self._labels[index].setText(f"{escape(car.label)} · {status}", color=car.color, size="10pt")
        self._map_cars.setData(x=positions[:, 0], y=positions[:, 1], brush=self._brushes)
        ax, ay = np.asarray(grip).reshape(-1, 2).T
        self._grip.setData(x=ay, y=ax, brush=grip_brushes)

        center_x, center_y = (camera_centers.min(axis=0) + camera_centers.max(axis=0)) / 2
        span_x, span_y = np.max(np.abs(positions - (center_x, center_y)), axis=0) * 1.2
        aspect = self._view.height() / self._view.width()
        half_width = max(self._camera_width / 2, span_x, span_y / aspect)
        half_height = half_width * aspect
        self._view.setRange(
            xRange=(center_x - half_width, center_x + half_width),
            yRange=(center_y - half_height, center_y + half_height),
            padding=0,
        )
        end_time = float(self._times[-1])
        span = min(12.0, end_time)
        view_start = min(max(time - 0.75 * span, 0.0), end_time - span)
        self._time_plot.setXRange(view_start, view_start + span, padding=0)
        for cursor in self._playheads:
            cursor.setValue(time)
        self._heading.setText(f"{time:.2f} s &nbsp; · &nbsp; {self._playback_rate:g}× playback", color="#e0e9f4")
