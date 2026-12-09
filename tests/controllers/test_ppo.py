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
    assert points.shape == (2, 2, 20, 2, 2)
    assert features.lookahead[0].item() == 0
    assert features.lookahead[-1].item() == 400
    torch.testing.assert_close(points[..., 0, :], expected.left)
    torch.testing.assert_close(points[..., 1, :], expected.right)

    observation, _, _ = features(state)
    assert observation.shape == (2, 2, 88)
    assert torch.isfinite(observation).all()
    torch.testing.assert_close(observation[..., 46:48], torch.zeros_like(state["velocity"]))
    dx, dy = (points - state["position"][..., None, None, :]).unbind(-1)
    yaw = state["yaw"][..., None, None]
    scale = torch.cat((features.lookahead.new_ones(1), features.lookahead[1:]))[:, None]
    forward = (dx * yaw.cos() + dy * yaw.sin()) / scale
    lateral = (-dx * yaw.sin() + dy * yaw.cos()) / scale
    torch.testing.assert_close(observation[..., 6:46], forward.flatten(-2))
    torch.testing.assert_close(observation[..., 48:86], lateral[..., 1:, :].flatten(-2))

    previous_action = stations.new_tensor([[[0.5, -0.25], [-1.0, 0.4]], [[0.0, 0.0], [1.0, 0.2]]])
    updated, _, _ = features(state.set("previous_action", previous_action))
    torch.testing.assert_close(updated[..., 46:48], previous_action)
    torch.testing.assert_close(updated[..., :46], observation[..., :46])
    torch.testing.assert_close(updated[..., 48:], observation[..., 48:])


@pytest.mark.parametrize(("version", "message"), [
    (1, "uses centerline lookahead"),
    (2, "uses centerline lookahead"),
    (3, "predates previous-command observations"),
])
def test_old_observation_checkpoint_requires_fresh_training(tmp_path: Path, version: int, message: str) -> None:
    path = tmp_path / "policy.pt"
    torch.save({"version": version, "hidden_size": 8, "actor": {}, "configuration": {}}, path)

    with pytest.raises(ValueError, match=f"{message}.*Train a fresh policy"):
        read_ppo_checkpoint(path)
