"""Controller-specific overlays for the overhead and overview plots."""

from functools import singledispatch
from typing import Protocol

import numpy as np
import pyqtgraph as pg

from ai_racing.controllers import Controller, PPOController
from ai_racing.simulation.rollout import Rollout

_LOOKAHEAD_COLOR = "#f0a5ff"


class ControllerOverlay(Protocol):
    def attach(self, overhead: pg.PlotItem, overview: pg.PlotItem) -> None: ...

    def seek(self, time: float) -> None: ...


@singledispatch
def make_controller_overlay(controller: Controller, rollout: Rollout) -> ControllerOverlay | None:
    return None


@make_controller_overlay.register
def _(controller: PPOController, rollout: Rollout) -> ControllerOverlay:
    if rollout.control is None:
        raise ValueError("The PPO overlay requires recorded control observations.")
    features = controller.features
    station = rollout.control.observations["station"].to(features.lookahead)
    points = features.sample_lookahead(station).cpu().numpy()
    distances = features.lookahead.cpu().numpy()
    return PPOLookaheadOverlay(rollout.control.time, points, distances)


class PPOLookaheadOverlay:
    def __init__(self, times: np.ndarray, points: np.ndarray, distances: np.ndarray) -> None:
        self._times = times
        self._points = points
        self._distances = distances

    def attach(self, overhead: pg.PlotItem, overview: pg.PlotItem) -> None:
        overview.setTitle("Track overview · PPO lookahead")
        self._markers = []
        for plot, size in ((overhead, 10), (overview, 6)):
            marker = pg.ScatterPlotItem(size=size, brush=pg.mkBrush(_LOOKAHEAD_COLOR), pen=pg.mkPen("#572564"))
            marker.setZValue(3)
            plot.addItem(marker, ignoreBounds=True)
            self._markers.append(marker)

        self._labels = []
        for distance in self._distances:
            label = pg.TextItem(f"{distance:g} m", color=_LOOKAHEAD_COLOR, anchor=(0.5, 1.15))
            label.setZValue(4)
            overhead.addItem(label, ignoreBounds=True)
            self._labels.append(label)

    def seek(self, time: float) -> None:
        # Account for rounding when video frames coincide with control ticks.
        index = np.searchsorted(self._times, np.nextafter(time, np.inf), side="right") - 1
        points = self._points[max(0, index)]
        markers = points.reshape(-1, 2)
        for marker in self._markers:
            marker.setData(x=markers[:, 0], y=markers[:, 1])
        for label, point in zip(self._labels, points[:, 0], strict=True):
            label.setPos(*point)
