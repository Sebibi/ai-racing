import pytest
import torch
from tensordict import TensorDictBase
from torch import Tensor

from ai_racing.controllers import StanleyController
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.tracks import circle, rounded_rectangle


def test_circle_reference_contains_geometry_and_kinematics() -> None:
    track = circle(radius=100)
    station = track.lap_length * torch.tensor([0.0, 0.25], dtype=torch.float64)
    reference = CenterlineReference(track, speed=20).sample(station)

    torch.testing.assert_close(
        reference["position"], station.new_tensor([[100.0, 0.0], [0.0, 100.0]])
    )
    heading = torch.stack((reference["yaw"].cos(), reference["yaw"].sin()), dim=-1)
    torch.testing.assert_close(heading, station.new_tensor([[0.0, 1.0], [-1.0, 0.0]]))
    torch.testing.assert_close(reference["speed"], torch.full_like(station, 20))
    torch.testing.assert_close(reference["curvature"], torch.full_like(station, 0.01), rtol=1e-3, atol=0)
    torch.testing.assert_close(reference["yaw_rate"], 20 * reference["curvature"])


class CountingController(StanleyController):
    def reset(self, mask: Tensor | None = None) -> None:
        self.calls = 0

    def step(self, observation: TensorDictBase) -> Tensor:
        self.calls += 1
        forward = torch.full_like(observation["yaw"], self.calls * self.mass)
        return torch.stack((forward, torch.zeros_like(forward)), dim=-1)


@pytest.mark.parametrize(
    ("physics_dt", "controller_dt", "steps", "calls", "speed_increase"),
    [
        (0.1, 0.1, 6, 6, 2.1),
        (0.1, 0.3, 6, 2, 0.9),
        (0.1, 0.15, 6, 4, 1.5),
        (0.2, 0.15, 3, 4, 1.5),
    ],
)
def test_control_ticks_have_independent_timing(
    physics_dt: float, controller_dt: float, steps: int, calls: int, speed_increase: float
) -> None:
    track = circle()
    model = PointMass(dt=physics_dt)
    controller = CountingController(mass=model.mass)
    simulation = CenterlineSimulation(
        model, controller, CenterlineReference(track, 10), controller_dt=controller_dt
    )
    start = track.lap_length.new_zeros(())
    state = simulation.reset(start)

    for _ in range(steps):
        state = simulation.step(state)

    assert controller.calls == calls
    assert state["velocity"].norm().item() == pytest.approx(10 + speed_increase)

    state = simulation.step(simulation.reset(start))
    first_command_duration = min(physics_dt, controller_dt)
    first_step_speed = 10 + first_command_duration + 2 * (physics_dt - first_command_duration)
    assert state["velocity"].norm().item() == pytest.approx(first_step_speed)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_batched_rollout_recovers_from_offset_and_speed_error(device: str) -> None:
    track = rounded_rectangle().to(device=device, dtype=torch.float32)
    model = PointMass()
    reference = CenterlineReference(track, 18)
    simulation = CenterlineSimulation(model, StanleyController(mass=model.mass), reference)
    start = track.lap_length * track.lap_length.new_tensor([[-0.002, 0.125], [0.35, 0.625]])
    state = simulation.reset(start)
    yaw = state["yaw"]
    left = torch.stack((-yaw.sin(), yaw.cos()), dim=-1)
    state["position"] = state["position"] + 1.5 * left
    state["velocity"] = state["velocity"] * (16 / 18)

    for _ in range(round(6 / model.dt)):
        state = simulation.step(state)

    center = track.sample(state["station"]).center
    assert state.batch_size == (2, 2)
    assert state["position"].device.type == device
    assert (state["station"] - start > 100).all()
    assert ((state["position"] - center).norm(dim=-1) < 0.075).all()
    torch.testing.assert_close(
        state["velocity"].norm(dim=-1), torch.full_like(start, 18), atol=0.04, rtol=0
    )
