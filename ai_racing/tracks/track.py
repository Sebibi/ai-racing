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


class TrackFrame(NamedTuple):
    center: Tensor
    forward: Tensor
    left: Tensor
    left_width: Tensor
    right_width: Tensor

    def relative_offset(self, position: Tensor) -> Tensor:
        """Measure signed lateral offset in units of the width on that side."""
        offset = ((position - self.center) * self.left).sum(dim=-1)
        return offset / torch.where(offset >= 0, self.left_width, self.right_width)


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
    def knot_stations(self) -> Tensor:
        """Centerline spline breakpoints including the closing lap station."""
        return self._stations.clone()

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
        value = _sample_spline(self._stations, self._coefficients, station, derivative)
        center, left, right = value.unbind(dim=-2)
        return TrackSection(center, left, right)

    def sample_center(self, station: Tensor | float, *, derivative: int = 0) -> Tensor:
        """Evaluate just the centerline at the given lap stations."""
        return _sample_spline(self._stations, self._coefficients[:, :, 0], station, derivative)

    def sample_frame(self, station: Tensor | float) -> TrackFrame:
        """Sample the centerline frame and the two lateral half-widths."""
        center, left_edge, right_edge = self.sample(station)
        tangent = self.sample_center(station, derivative=1)
        forward = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        left = torch.stack((-forward[..., 1], forward[..., 0]), dim=-1)
        left_width = ((left_edge - center) * left).sum(dim=-1).clamp_min(0.01)
        right_width = ((center - right_edge) * left).sum(dim=-1).clamp_min(0.01)
        return TrackFrame(center, forward, left, left_width, right_width)

    def sample_boundaries(self, station: Tensor | float) -> Tensor:
        """Evaluate the left and right boundaries with shape `(*station.shape, 2, 2)`."""
        return _sample_spline(self._stations, self._coefficients[:, :, 1:], station, 0)


class RacingLine(nn.Module):
    """An ordered closed racing line with an optional periodic speed profile."""

    def __init__(self, points: ArrayLike, *, speeds: ArrayLike | None = None) -> None:
        super().__init__()
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Racing line must contain XY points with shape (n, 2).")
        speed_data = None
        if speeds is not None:
            speeds = np.asarray(speeds, dtype=np.float64)
            if speeds.shape != (len(points),) or np.any(speeds <= 0):
                raise ValueError("Racing line requires one positive speed per point.")
            rows = _open_loop(np.column_stack((points, speeds)))
            points = rows[:, :2]
            speed_data = torch.from_numpy(np.r_[rows[:, 2], rows[0, 2]])
        else:
            points = _open_loop(points)
        closed = np.concatenate((points, points[:1]))
        stations = _lap_stations(closed)
        spline = CubicSpline(stations, closed, bc_type="periodic")
        self.register_buffer("_stations", torch.from_numpy(stations))
        self.register_buffer("_coefficients", torch.from_numpy(spline.c.swapaxes(0, 1).copy()))
        self.register_buffer("_speed_profile", speed_data)

    @property
    def lap_length(self) -> Tensor:
        return self._stations[-1].clone()

    @property
    def knot_stations(self) -> Tensor:
        """Racing-line spline breakpoints including the closing lap station."""
        return self._stations.clone()

    def sample_center(self, station: Tensor | float, *, derivative: int = 0) -> Tensor:
        """Evaluate the racing line with periodic wrapping."""
        return _sample_spline(self._stations, self._coefficients, station, derivative)

    def project(self, position: Tensor, station: Tensor) -> Tensor:
        """Minimize squared distance near a station hint while preserving unwrapped progress."""
        for _ in range(2):
            offset, cubic, quadratic, linear, constant = _spline_segment(self._stations, self._coefficients, station)
            center = ((cubic * offset + quadratic) * offset + linear) * offset + constant
            residual = position - center
            tangent = (3 * cubic * offset + 2 * quadratic) * offset + linear
            second = 6 * cubic * offset + 2 * quadratic
            tangent_sq = tangent.square().sum(dim=-1)
            slope = tangent_sq - (residual * second).sum(dim=-1)
            # Fall back to the tangent step when the local distance has too little positive curvature.
            denominator = torch.where(slope > 0.5 * tangent_sq, slope, tangent_sq).clamp_min(1e-6)
            station = station + (residual * tangent).sum(dim=-1) / denominator
        return station

    @property
    def has_speed_profile(self) -> bool:
        return self._speed_profile is not None

    def sample_speed(self, station: Tensor | float) -> tuple[Tensor, Tensor]:
        """Return interpolated speed and its derivative with respect to station."""
        profile = self._speed_profile
        if profile is None:
            raise ValueError("This racing line has no speed profile.")
        station = torch.as_tensor(station, device=self._stations.device, dtype=self._stations.dtype)
        station = torch.remainder(station, self._stations[-1]).contiguous()
        segment = torch.searchsorted(self._stations[1:-1], station, right=True)
        start = self._stations[segment]
        derivative = (profile[segment + 1] - profile[segment]) / (self._stations[segment + 1] - start)
        return profile[segment] + derivative * (station - start), derivative

    def profile_lap_time(self) -> Tensor:
        """Integrate elapsed time along the saved speed profile."""
        profile = self._speed_profile
        if profile is None:
            raise ValueError("This racing line has no speed profile.")
        return torch.trapezoid(profile.reciprocal(), self._stations)


def _sample_spline(
    knots: Tensor, coefficients: Tensor, station: Tensor | float, derivative: int
) -> Tensor:
    offset, cubic, quadratic, linear, constant = _spline_segment(knots, coefficients, station)
    if derivative == 0:
        return ((cubic * offset + quadratic) * offset + linear) * offset + constant
    if derivative == 1:
        return (3 * cubic * offset + 2 * quadratic) * offset + linear
    if derivative == 2:
        return 6 * cubic * offset + 2 * quadratic
    raise ValueError("Derivative order must be 0, 1, or 2.")


def _spline_segment(
    knots: Tensor, coefficients: Tensor, station: Tensor | float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    station = torch.as_tensor(station, device=knots.device, dtype=knots.dtype)
    station = torch.remainder(station, knots[-1]).contiguous()
    segment = torch.searchsorted(knots[1:-1], station, right=True)
    offset = (station - knots[segment]).reshape(station.shape + (1,) * (coefficients.ndim - 2))
    cubic, quadratic, linear, constant = coefficients[segment].unbind(dim=station.ndim)
    return offset, cubic, quadratic, linear, constant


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
