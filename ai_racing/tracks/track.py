from typing import NamedTuple, Self

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline
from torch import Tensor, nn


class TrackSection(NamedTuple):
    """Center, left, and right XY coordinates at matching lap stations."""

    center: Tensor
    left: Tensor
    right: Tensor


class Track(nn.Module):
    """Closed circuit with aligned periodic cubic splines in world XY meters.

    Samples follow the direction of travel and start at the start/finish line.
    Use `.to(device=..., dtype=...)` to move the spline coefficients once before
    a rollout. The splines are fitted on CPU and evaluated with PyTorch.
    """

    def __init__(
        self,
        centerline: ArrayLike,
        left_boundary: ArrayLike,
        right_boundary: ArrayLike,
    ) -> None:
        super().__init__()
        curves = tuple(
            np.asarray(curve, dtype=np.float64)
            for curve in (centerline, left_boundary, right_boundary)
        )
        shape = curves[0].shape
        if len(shape) != 2 or shape[1] != 2 or any(
            curve.shape != shape for curve in curves
        ):
            raise ValueError("All three curves must have the same (n, 2) shape.")

        rows = _open_loop(np.concatenate(curves, axis=1))
        points = rows.reshape(-1, 3, 2)
        closed_points = np.concatenate((points, points[:1]))
        stations = _lap_stations(closed_points[:, 0])
        spline = CubicSpline(stations, closed_points, bc_type="periodic")
        tangent = spline(stations[:-1], 1)[:, 0]
        offsets = points[:, 1:] - points[:, :1]
        side = tangent[:, :1] * offsets[..., 1] - tangent[:, 1:] * offsets[..., 0]
        if np.any(side[:, 0] <= 0) or np.any(side[:, 1] >= 0):
            raise ValueError(
                "Boundary samples must be on their respective sides of the centerline."
            )

        self.register_buffer("_stations", torch.from_numpy(stations))
        self.register_buffer(
            "_coefficients", torch.from_numpy(spline.c.swapaxes(0, 1).copy())
        )

    @classmethod
    def from_centerline(
        cls,
        centerline: ArrayLike,
        left_width: ArrayLike,
        right_width: ArrayLike,
    ) -> Self:
        """Offset an ordered centerline by positive scalar or per-sample widths."""
        center = np.asarray(centerline, dtype=np.float64)
        if center.ndim != 2 or center.shape[1] != 2:
            raise ValueError("Centerline must have shape (n, 2).")

        width_shape = (len(center),)
        left_widths = np.broadcast_to(np.asarray(left_width, dtype=np.float64), width_shape)
        right_widths = np.broadcast_to(np.asarray(right_width, dtype=np.float64), width_shape)
        rows = _open_loop(np.column_stack((center, left_widths, right_widths)))
        if np.any(rows[:, 2:] <= 0):
            raise ValueError("Track widths must be positive.")

        center = rows[:, :2]
        closed_center = np.concatenate((center, center[:1]))
        stations = _lap_stations(closed_center)
        spline = CubicSpline(stations, closed_center, bc_type="periodic")
        tangent = spline(stations[:-1], 1)
        speed = np.linalg.norm(tangent, axis=1, keepdims=True)
        if np.any(speed <= np.finfo(np.float64).eps):
            raise ValueError("Centerline must have a defined tangent at every sample.")
        left_normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / speed
        return cls(
            center,
            center + rows[:, 2:3] * left_normal,
            center - rows[:, 3:4] * left_normal,
        )

    @property
    def lap_length(self) -> Tensor:
        """Approximate centerline arc length in meters as a scalar tensor."""
        return self._stations[-1].clone()

    @property
    def start_finish_line(self) -> Tensor:
        """Endpoints of the linear start/finish spline in left-to-right order."""
        return self._coefficients[0, -1, 1:].clone()

    def sample_start_finish(self, fraction: Tensor | float) -> Tensor:
        """Sample the start/finish segment with fractions from zero to one."""
        fraction = torch.as_tensor(
            fraction, device=self._stations.device, dtype=self._stations.dtype
        )
        left, right = self._coefficients[0, -1, 1:]
        return torch.lerp(left, right, fraction[..., None])

    def sample(self, station: Tensor | float, *, derivative: int = 0) -> TrackSection:
        """Evaluate all three curves at stations of any batch shape.

        Stations wrap at the lap length and may be negative. Derivatives of
        order one and two are with respect to station. Each curve has shape
        `(*station.shape, 2)`. Give stations on the track's device and dtype
        to avoid copies during rollouts.
        """
        station = torch.as_tensor(
            station, device=self._stations.device, dtype=self._stations.dtype
        )
        station = torch.remainder(station, self._stations[-1]).contiguous()
        segment = torch.searchsorted(self._stations[1:-1], station, right=True)
        offset = (station - self._stations[segment])[..., None, None]
        cubic, quadratic, linear, constant = self._coefficients[segment].unbind(dim=-3)

        if derivative == 0:
            value = ((cubic * offset + quadratic) * offset + linear) * offset + constant
        elif derivative == 1:
            value = (3 * cubic * offset + 2 * quadratic) * offset + linear
        elif derivative == 2:
            value = 6 * cubic * offset + 2 * quadratic
        else:
            raise ValueError("Derivative order must be 0, 1, or 2.")

        center, left, right = value.unbind(dim=-2)
        return TrackSection(center, left, right)


def _open_loop(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    if not np.isfinite(rows).all():
        raise ValueError("Track samples must be finite.")
    if len(rows) > 1 and np.array_equal(rows[0, :2], rows[-1, :2]):
        if not np.array_equal(rows[0], rows[-1]):
            raise ValueError("The closing row must match the first row.")
        rows = rows[:-1]
    if len(rows) < 3:
        raise ValueError("A closed track requires at least three samples.")
    return rows


def _lap_stations(closed_center: NDArray[np.float64]) -> NDArray[np.float64]:
    chords = np.linalg.norm(np.diff(closed_center, axis=0), axis=1)
    if np.any(chords == 0):
        raise ValueError("Consecutive centerline points must be distinct.")

    # Estimate arc length at the knots by integrating a preliminary spline.
    chord_stations = np.r_[0.0, np.cumsum(chords)]
    spline = CubicSpline(chord_stations, closed_center, bc_type="periodic")
    nodes, weights = np.polynomial.legendre.leggauss(8)
    half_chords = chords / 2
    query = chord_stations[:-1, None] + half_chords[:, None] * (nodes + 1)
    speed = np.linalg.norm(spline(query, 1), axis=-1)
    return np.r_[0.0, np.cumsum(half_chords * (speed @ weights))]
