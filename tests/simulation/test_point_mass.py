import math

import pytest
import torch
from tensordict import TensorDict

from ai_racing.simulation import PointMass


def test_traction_ellipse_preserves_direction_of_combined_forces() -> None:
    model = PointMass(max_fx=1000, max_fy=2000)
    forces = torch.tensor([[0.0, 0.0], [500.0, 300.0], [-1000.0, 2000.0], [0.0, -5000.0]])
    applied = model.limit_force(forces)
    expected = forces.clone()
    expected[2] /= math.sqrt(2)
    expected[3, 1] = -2000
    torch.testing.assert_close(applied, expected)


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
