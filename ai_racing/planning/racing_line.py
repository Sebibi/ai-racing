"""Racing-line planning for the point mass over a periodic lap."""

from dataclasses import dataclass
import math
from typing import NamedTuple

import casadi as ca
import numpy as np
from numpy.typing import NDArray
import torch

from ai_racing.simulation import PointMass
from ai_racing.tracks import Track

DEFAULT_CONTROL_SMOOTHING = 0.05  # s²
_OFFSET_SCALE = 5.0  # m
_SPEED_SCALE = 50.0  # m/s
_FRACTIONS = np.array([0.0, 0.25, 0.5, 0.75])
_MAX_MESH_TURN = 0.06  # rad
_TIME_RATE_EPSILON = 1e-4  # s/m


class _Geometry(NamedTuple):
    center: NDArray
    left: NDArray
    right: NDArray
    normal: NDArray
    heading: NDArray
    scale: NDArray
    curvature: NDArray
    lower: NDArray
    upper: NDArray


@dataclass(frozen=True)
class RacingPlan:
    samples: NDArray
    lap_time: float
    seed_lap_time: float
    intervals: int
    iterations: int
    solver_status: str


PLAN_COLUMNS = (
    "x_m", "y_m", "speed_mps", "track_station_m", "yaw_rad", "ax_mps2", "ay_mps2",
    "offset_m", "center_x_m", "center_y_m", "left_x_m", "left_y_m", "right_x_m", "right_y_m",
)


def plan_racing_line(
    track: Track,
    vehicle: PointMass,
    *,
    mesh_step: float = 6.0,
    margin: float = 0.5,
    max_speed: float | None = None,
    control_smoothing: float = DEFAULT_CONTROL_SMOOTHING,
    max_iterations: int | None = None,
) -> RacingPlan:
    """Solve a periodic spatial Hermite–Simpson collocation problem with IPOPT.

    Station follows the track centerline spline. The states are lateral
    offset, heading error, and speed. Controls are physical force components
    scaled by the largest force magnitude on each axis.

    Control smoothing weights the integral of squared control rates in time.
    The weight is in seconds squared. Zero gives a pure lap-time objective.

    The nonconvex traction envelope uses a larger default iteration budget.
    """
    if not math.isfinite(mesh_step) or mesh_step <= 0:
        raise ValueError("mesh_step must be finite and positive.")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative.")
    if max_speed is not None and (not math.isfinite(max_speed) or max_speed <= 0.5):
        raise ValueError("max_speed must be finite and greater than 0.5 m/s.")
    if not math.isfinite(control_smoothing) or control_smoothing < 0:
        raise ValueError("control_smoothing must be finite and nonnegative.")
    traction_curvature = vehicle.traction_hessian_lower_bound
    if max_iterations is None:
        max_iterations = 1500 if traction_curvature < 0 else 500
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")

    # Keep the track spline knots and refine where the centerline turns quickly.
    knots = track.knot_stations.detach().cpu().numpy()
    knot_samples = np.column_stack((knots[:-1], (knots[:-1] + knots[1:]) / 2, knots[1:]))
    knot_geometry = _sample_geometry(track, knot_samples, margin)
    heading_rate = np.max(np.abs(knot_geometry.curvature) * knot_geometry.scale, axis=1)
    knot_steps = np.diff(knots)
    interval_counts = np.ceil(
        np.maximum(knot_steps / mesh_step, knot_steps * heading_rate / _MAX_MESH_TURN)
    ).astype(int)
    mesh = np.concatenate([
        np.linspace(start, end, count, endpoint=False)
        for start, end, count in zip(knots[:-1], knots[1:], interval_counts, strict=True)
    ] + [knots[-1:]])
    steps = np.diff(mesh)
    count = len(steps)
    stations = mesh[:-1, None] + steps[:, None] * _FRACTIONS
    geometry = _sample_geometry(track, stations, margin)
    if np.any(geometry.lower >= geometry.upper):
        raise ValueError("The requested margin closes the drivable corridor.")

    ax_min = vehicle.min_fx / vehicle.mass
    ax_max = vehicle.max_fx / vehicle.mass
    ax_scale = max(ax_max, -ax_min)
    ay_max = vehicle.max_fy / vehicle.mass
    drive_ratio, brake_ratio = ax_scale / ax_max, ax_scale / -ax_min
    opti = ca.Opti()
    state = opti.variable(3, count)
    control = opti.variable(2, count)
    next_state = ca.horzcat(state[:, 1:], state[:, :1])
    next_control = ca.horzcat(control[:, 1:], control[:, :1])
    control_delta = next_control - control
    h = ca.DM(steps[None, :])
    state_step = ca.repmat(h, 3, 1)

    def dynamics(x: ca.MX, u: ca.MX, scale: NDArray, curvature: NDArray):
        offset, error, speed = x[0, :] * _OFFSET_SCALE, x[1, :], x[2, :] * _SPEED_SCALE
        metric = ca.DM(scale[None, :])
        kappa = ca.DM(curvature[None, :])
        time_rate = metric * (1 - kappa * offset) / (speed * ca.cos(error))
        rate = ca.vertcat(
            speed * ca.sin(error) * time_rate / _OFFSET_SCALE,
            ay_max * u[1, :] / speed * time_rate - metric * kappa,
            ax_scale * u[0, :] * time_rate / _SPEED_SCALE,
        )
        return rate, time_rate

    node_scale = geometry.scale[:, 0]
    node_kappa = geometry.curvature[:, 0]
    start_rate, start_time = dynamics(state, control, node_scale, node_kappa)
    end_rate = ca.horzcat(start_rate[:, 1:], start_rate[:, :1])
    end_time = ca.horzcat(start_time[:, 1:], start_time[:, :1])

    def interpolate(fraction: float) -> ca.MX:
        t = fraction
        return (
            (2 * t**3 - 3 * t**2 + 1) * state
            + (t**3 - 2 * t**2 + t) * state_step * start_rate
            + (-2 * t**3 + 3 * t**2) * next_state
            + (t**3 - t**2) * state_step * end_rate
        )

    states = (state, interpolate(0.25), interpolate(0.5), interpolate(0.75))
    controls = tuple((1 - t) * control + t * next_control for t in _FRACTIONS)
    middle_rate, middle_time = dynamics(
        states[2], controls[2], geometry.scale[:, 2], geometry.curvature[:, 2]
    )
    opti.subject_to(next_state - state == state_step * (start_rate + 4 * middle_rate + end_rate) / 6)
    traction_controls = (control,)
    traction_margin = 0
    if traction_curvature < 0:
        # Over a linear control subinterval, the curvature bound caps how
        # far utilization can rise above the chord between its endpoints.
        # At Fx = 0 the utilization and its first derivative agree on both sides.
        control_step = _FRACTIONS[1] * ca.vertcat(
            max(drive_ratio, brake_ratio) * control_delta[0, :], control_delta[1, :],
        )
        traction_margin = -traction_curvature * ca.sum1(control_step**2) / 8
        traction_controls = (*controls, next_control)
    for u in traction_controls:
        fx = u[0, :]
        if drive_ratio != brake_ratio:
            fx = ca.if_else(fx < 0, brake_ratio, drive_ratio) * fx
        opti.subject_to(vehicle.traction_utilization(fx, u[1, :]) + traction_margin <= 1)
    heading_bound = math.acos(0.1)
    for index, x in enumerate(states):
        offset = x[0, :] * _OFFSET_SCALE
        opti.subject_to(opti.bounded(
            geometry.lower[:, index][None, :], offset, geometry.upper[:, index][None, :]
        ))
        opti.subject_to(opti.bounded(-heading_bound, x[1, :], heading_bound))
        opti.subject_to(x[2, :] >= 0.5 / _SPEED_SCALE)
        opti.subject_to(1 - ca.DM(geometry.curvature[:, index][None, :]) * offset >= 0.01)
        if max_speed is not None:
            opti.subject_to(x[2, :] <= max_speed / _SPEED_SCALE)

    interval_time = h * (start_time + 4 * middle_time + end_time) / 6
    lap_time = ca.sum2(interval_time)
    objective = lap_time
    if control_smoothing > 0:
        # Integrate the squared average rate over each interval, including
        # the final interval back to the start. Keep the denominator smooth
        # and positive even at infeasible IPOPT iterates with zero duration.
        regularized_time = ca.sqrt(interval_time**2 + (h * _TIME_RATE_EPSILON)**2)
        slew_cost = ca.sum2(ca.sum1(control_delta**2) / regularized_time)
        objective += control_smoothing * slew_cost
    opti.minimize(objective)
    seed_speed, seed_control = _centerline_seed(
        steps, node_scale, geometry.curvature, ax_min, ax_max, ax_scale, ay_max, max_speed
    )
    opti.set_initial(state, np.vstack((np.zeros((2, count)), seed_speed / _SPEED_SCALE)))
    opti.set_initial(control, seed_control)
    opti.solver(
        "ipopt",
        {"print_time": True},
        {"print_level": 5, "sb": "yes", "max_iter": max_iterations, "tol": 1e-7},
    )
    solution = opti.solve()

    optimized = np.stack([solution.value(x).T for x in states], axis=1)
    forces = np.stack([solution.value(u).T for u in controls], axis=1)
    offset = optimized[..., 0] * _OFFSET_SCALE
    position = geometry.center + offset[..., None] * geometry.normal
    yaw = geometry.heading + optimized[..., 1]
    samples = np.column_stack((
        position.reshape(-1, 2),
        optimized[..., 2].ravel() * _SPEED_SCALE,
        stations.ravel(),
        np.arctan2(np.sin(yaw), np.cos(yaw)).ravel(),
        forces[..., 0].ravel() * ax_scale,
        forces[..., 1].ravel() * ay_max,
        offset.ravel(),
        geometry.center.reshape(-1, 2),
        geometry.left.reshape(-1, 2),
        geometry.right.reshape(-1, 2),
    ))
    stats = solution.stats()
    seed_dt = node_scale / seed_speed
    seed_time = np.sum(steps * (seed_dt + np.roll(seed_dt, -1)) / 2)
    return RacingPlan(
        samples,
        float(solution.value(lap_time)),
        float(seed_time),
        count,
        stats["iter_count"],
        stats["return_status"],
    )


@torch.no_grad()
def _sample_geometry(track: Track, stations: NDArray, margin: float) -> _Geometry:
    station = torch.from_numpy(stations)
    center, left, right = (curve.cpu().numpy() for curve in track.sample(station))
    tangent = track.sample_center(station, derivative=1).cpu().numpy()
    second = track.sample_center(station, derivative=2).cpu().numpy()
    dx, dy = tangent[..., 0], tangent[..., 1]
    scale = np.linalg.norm(tangent, axis=-1)
    if np.any(scale < 1e-6):
        raise ValueError("The centerline must have a defined tangent at each station.")
    normal = np.stack((-dy, dx), axis=-1) / scale[..., None]
    curvature = (dx * second[..., 1] - dy * second[..., 0]) / scale**3
    lower = np.sum((right - center) * normal, axis=-1) + margin
    upper = np.sum((left - center) * normal, axis=-1) - margin
    return _Geometry(center, left, right, normal, np.arctan2(dy, dx), scale, curvature, lower, upper)


def _centerline_seed(
    steps: NDArray,
    scale: NDArray,
    curvature: NDArray,
    ax_min: float,
    ax_max: float,
    ax_scale: float,
    ay_max: float,
    max_speed: float | None,
) -> tuple[NDArray, NDArray]:
    peak = np.max(np.abs(curvature), axis=1)
    node_peak = np.maximum(peak, np.roll(peak, 1))
    speed_limit = 60.0 if max_speed is None else min(max_speed, 60.0)
    speed_squared = np.minimum(speed_limit**2, 0.70 * ay_max / np.maximum(node_peak, 1e-9))
    distance = steps * (scale + np.roll(scale, -1)) / 2
    acceleration_budget = ax_max * distance
    braking_budget = -ax_min * distance
    count = len(steps)
    # Start on the centerline with a speed profile that reserves grip for braking.
    for i in range(2 * count):
        current, following = i % count, (i + 1) % count
        speed_squared[following] = min(
            speed_squared[following], speed_squared[current] + acceleration_budget[current]
        )
    for i in reversed(range(2 * count)):
        current, following = i % count, (i + 1) % count
        speed_squared[current] = min(
            speed_squared[current], speed_squared[following] + braking_budget[current]
        )
    ax = (np.roll(speed_squared, -1) - speed_squared) / (2 * distance)
    ay = speed_squared * curvature[:, 0]
    return np.sqrt(speed_squared), np.vstack(((ax + np.roll(ax, 1)) / (2 * ax_scale), ay / ay_max))
