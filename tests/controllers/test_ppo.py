from pathlib import Path

import pytest
import torch

from ai_racing.controllers.ppo import RacingFeatures, read_ppo_checkpoint
from ai_racing.simulation import CenterlineReference
from ai_racing.tracks import circle


def test_lookahead_encodes_both_track_boundaries_at_each_distance() -> None:
    track = circle(radius=50).to(dtype=torch.float32)
    features = RacingFeatures(track)
    stations = track.lap_length * track.lap_length.new_tensor([[0.0, 0.5], [0.95, 1.05]])
    state = CenterlineReference(track, 18).initial_state(stations)

    points = features.sample_lookahead(stations)
    expected = track.sample(stations[..., None] + features.lookahead)
    assert points.shape == (2, 2, 9, 2, 2)
    torch.testing.assert_close(points[..., 0, :], expected.left)
    torch.testing.assert_close(points[..., 1, :], expected.right)

    observation, _, _ = features(state)
    assert observation.shape == (2, 2, 44)
    dx, dy = (points - state["position"][..., None, None, :]).unbind(-1)
    yaw = state["yaw"][..., None, None]
    forward = (dx * yaw.cos() + dy * yaw.sin()) / features.lookahead[:, None]
    lateral = (-dx * yaw.sin() + dy * yaw.cos()) / features.lookahead[:, None]
    torch.testing.assert_close(observation[..., 6:24], forward.flatten(-2))
    torch.testing.assert_close(observation[..., 24:42], lateral.flatten(-2))


@pytest.mark.parametrize("version", [1, 2])
def test_centerline_checkpoint_requires_fresh_training(tmp_path: Path, version: int) -> None:
    path = tmp_path / "policy.pt"
    torch.save({"version": version, "hidden_size": 8, "actor": {}, "configuration": {}}, path)

    with pytest.raises(ValueError, match="uses centerline lookahead. Train a fresh policy"):
        read_ppo_checkpoint(path)
