import math

import pytest
import torch
from tensordict import TensorDict

from ai_racing.simulation import PointMass, RealisticPointMass


def test_traction_ellipse_preserves_direction_of_combined_forces() -> None:
    model = PointMass(max_fx=1000, max_fy=2000)
    forces = torch.tensor([[0.0, 0.0], [500.0, 300.0], [-1000.0, 2000.0], [0.0, -5000.0]])
    applied = model.limit_force(forces)
    expected = forces.clone()
    expected[2] /= math.sqrt(2)
    expected[3, 1] = -2000
    torch.testing.assert_close(applied, expected)


def test_realistic_traction_reduces_combined_force_and_keeps_axis_limits() -> None:
    model = RealisticPointMass(max_fx=1000, max_fy=2000)
    forces = torch.tensor(
        [[0, 0], [100, -200], [2000, 0], [0, -4000], [-1000, 2000]], dtype=torch.float64
    )
    applied = model.limit_force(forces)
    expected = forces.new_tensor([[0, 0], [100, -200], [1000, 0], [0, -2000]])
    torch.testing.assert_close(applied[:4], expected)
    fx, fy = applied[-1] / forces.new_tensor([model.max_fx, model.max_fy])
    torch.testing.assert_close(-fx, fy)
    assert fy < 1 / math.sqrt(2)
    assert model.traction_utilization(fx, fy).item() == pytest.approx(1)


@pytest.mark.parametrize("model", [PointMass, RealisticPointMass])
def test_asymmetric_traction_scales_drive_and_braking_separately(model: type[PointMass]) -> None:
    vehicle = model(mass=1000, max_fx=1000, min_fx=-3000, max_fy=2000)
    normalized = torch.tensor([[2, 0], [-2, 0], [1, -1], [-1, -1]], dtype=torch.float64)
    limits = normalized.new_tensor([[1000, 2000], [3000, 2000], [1000, 2000], [3000, 2000]])
    force = normalized * limits
    applied = vehicle.limit_force(force)

    torch.testing.assert_close(applied[:2, 0], force.new_tensor([1000, -3000]))
    fx, fy = (applied / limits).unbind(dim=-1)
    torch.testing.assert_close(vehicle.traction_utilization(fx, fy), torch.ones_like(fx))
    torch.testing.assert_close(applied[2:, 0] / force[2:, 0], applied[2:, 1] / force[2:, 1])
    torch.testing.assert_close(fx[2], -fx[3])

    angles = torch.arange(5, dtype=force.dtype) * (math.pi / 2)
    axes = force.new_tensor([[1, 0], [0, 2], [-3, 0], [0, -2], [1, 0]])
    torch.testing.assert_close(vehicle.acceleration_envelope(angles), axes)


@pytest.mark.parametrize("mass", [500.0, 1000.0])
def test_local_force_rotates_and_integrates_using_vehicle_mass(mass: float) -> None:
    model = PointMass(mass=mass, dt=0.5)
    state = TensorDict(
        {
            "position": torch.zeros(2, dtype=torch.float64),
            "velocity": torch.zeros(2, dtype=torch.float64),
            "yaw": torch.tensor(math.pi / 2, dtype=torch.float64),
        },
        batch_size=[],
    )
    force = torch.tensor([1000.0, 0.0], dtype=torch.float64)
    next_state = model.step(state, force)

    torch.testing.assert_close(
        next_state["velocity"], force.new_tensor([0.0, 500 / mass])
    )
    torch.testing.assert_close(
        next_state["position"], force.new_tensor([0.0, 125 / mass])
    )
    torch.testing.assert_close(next_state["yaw"], state["yaw"])
    torch.testing.assert_close(state["position"], torch.zeros_like(force))


def test_rejects_broadcasting_force_across_a_batch() -> None:
    model = PointMass()
    state = TensorDict(
        {"position": torch.zeros(2, 2), "velocity": torch.zeros(2, 2), "yaw": torch.zeros(2)},
        batch_size=[2],
    )
    with pytest.raises(ValueError, match="state batch shape"):
        model.step(state, torch.zeros(2))
