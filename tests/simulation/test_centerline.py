import pytest
import torch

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

    for _ in range(300):
        state = simulation.step(state)

    center = track.sample(state["station"]).center
    assert state.batch_size == (2, 2)
    assert state["position"].device.type == device
    assert (state["station"] - start > 100).all()
    assert ((state["position"] - center).norm(dim=-1) < 0.05).all()
    torch.testing.assert_close(
        state["velocity"].norm(dim=-1), torch.full_like(start, 18), atol=0.03, rtol=0
    )
