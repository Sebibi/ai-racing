from math import pi, sqrt
from pathlib import Path

import casadi as ca
import numpy as np
import pytest
import torch

from ai_racing.planning.racing_line import PLAN_COLUMNS, plan_racing_line
from ai_racing.simulation import CenterlineReference, PointMass, RealisticPointMass
from ai_racing.tracks import circle, load_racing_line, oval


def test_circle_lap_matches_point_mass_solution() -> None:
    track = circle(radius=30, track_width=8, samples=32)
    vehicle = PointMass(mass=1000, max_fx=9000, max_fy=16000)
    plan = plan_racing_line(track, vehicle)

    inner_radius = 30 - 4 + 0.5
    lateral_limit = vehicle.max_fy / vehicle.mass
    speed = sqrt(lateral_limit * inner_radius)
    fields = dict(zip(PLAN_COLUMNS, plan.samples.T, strict=True))
    assert plan.solver_status == "Solve_Succeeded"
    assert plan.lap_time == pytest.approx(2 * pi * inner_radius / speed, rel=5e-4)
    assert plan.lap_time < plan.seed_lap_time
    np.testing.assert_allclose(fields["speed_mps"], speed, rtol=5e-4)
    np.testing.assert_allclose(fields["ax_mps2"], 0, atol=1e-3)
    np.testing.assert_allclose(fields["ay_mps2"], lateral_limit, rtol=5e-4)


def test_exported_oval_plan_supplies_a_periodic_speed_profile(tmp_path: Path) -> None:
    track = oval(semi_major=65, semi_minor=35, track_width=8, samples=48)
    vehicle = PointMass(min_fx=-7000)
    plan = plan_racing_line(track, vehicle, mesh_step=4, max_speed=45)
    fields = dict(zip(PLAN_COLUMNS, plan.samples.T, strict=True))
    path = tmp_path / "racing_line.csv"
    np.savetxt(path, plan.samples, delimiter=",", header=",".join(PLAN_COLUMNS), comments="")
    reference = CenterlineReference(track, None, racing_line=load_racing_line(path))

    fx = fields["ax_mps2"] * vehicle.mass
    fx_limit = np.where(fx < 0, -vehicle.min_fx, vehicle.max_fx)
    grip = np.hypot(fx / fx_limit, fields["ay_mps2"] * vehicle.mass / vehicle.max_fy)
    assert grip.max() <= 1 + 1e-6
    assert np.ptp(fields["speed_mps"]) > 5
    assert fields["speed_mps"].max() <= 45 + 1e-5
    lap_length = reference.path.lap_length
    sample = reference.sample(lap_length * torch.tensor([0, 0.25, 1], dtype=torch.float64))
    assert sample["speed"][0] == pytest.approx(fields["speed_mps"][0])
    torch.testing.assert_close(sample["speed"][0], sample["speed"][-1])
    assert reference.nominal_lap_time == pytest.approx(plan.lap_time, rel=0.002)


def test_control_smoothing_reduces_force_slew() -> None:
    track = oval(semi_major=65, semi_minor=35, track_width=8, samples=48)
    vehicle = PointMass()
    pure_lap_time = plan_racing_line(track, vehicle, mesh_step=4, max_speed=45, control_smoothing=0)
    smoothed = plan_racing_line(track, vehicle, mesh_step=4, max_speed=45)

    def slew_cost(samples: np.ndarray) -> float:
        following = np.roll(samples, -1, axis=0)
        distance = np.linalg.norm(following[:, :2] - samples[:, :2], axis=1)
        time = distance / ((samples[:, 2] + following[:, 2]) / 2)
        acceleration_limits = np.array([vehicle.max_fx, vehicle.max_fy]) / vehicle.mass
        force_change = (following[:, 5:7] - samples[:, 5:7]) / acceleration_limits
        return float(np.sum(np.sum(force_change**2, axis=1) / time))

    assert smoothed.solver_status == "Solve_Succeeded"
    assert slew_cost(smoothed.samples) < slew_cost(pure_lap_time.samples)


def test_realistic_traction_has_finite_symbolic_derivatives_on_axes() -> None:
    vehicle = RealisticPointMass()
    u = ca.MX.sym("u", 2)
    utilization = vehicle.traction_utilization(u[0], u[1])
    derivatives = ca.Function(
        "traction_derivatives", [u], [ca.jacobian(utilization, u), ca.hessian(utilization, u)[0]]
    )
    for force in ([0, 0], [1, 0], [0, -1]):
        assert all(np.isfinite(value.full()).all() for value in derivatives(force))


@pytest.mark.parametrize("min_fx", [None, -21000])
def test_realistic_plan_respects_traction_between_mesh_nodes(min_fx: float | None) -> None:
    vehicle = RealisticPointMass(min_fx=min_fx)
    track = oval(semi_major=30, semi_minor=20, track_width=6, samples=24)
    plan = plan_racing_line(track, vehicle, mesh_step=4)

    forces = plan.samples[::4, 5:7] * vehicle.mass
    next_forces = np.roll(forces, -1, axis=0)
    fractions = np.linspace(0, 1, 101)[None, :, None]
    interpolated = (1 - fractions) * forces[:, None, :] + fractions * next_forces[:, None, :]
    fx, fy = interpolated[..., 0], interpolated[..., 1]
    fx_limit = np.where(fx < 0, -vehicle.min_fx, vehicle.max_fx)
    utilization = vehicle.traction_utilization(fx / fx_limit, fy / vehicle.max_fy)
    assert plan.solver_status == "Solve_Succeeded"
    assert fx.min() < -0.01 * abs(vehicle.min_fx)
    assert fx.max() > 0.01 * vehicle.max_fx
    assert 0.99 < utilization.max() <= 1 + 1e-7
