from pathlib import Path

import pytest
import torch

from ai_racing.controllers import PPOController, PPORNNController
from ai_racing.simulation import CenterlineReference
from ai_racing.tracks import circle


def test_recurrent_playback_preserves_batch_state_and_resets_selected_cars(tmp_path: Path) -> None:
    track = circle()
    controller = PPORNNController(track, 12000, 24000, hidden_size=8)
    observation = CenterlineReference(track, 18).initial_state(track.lap_length.new_zeros((2, 3)))

    first = controller.step(observation)
    second = controller.step(observation)
    assert first.shape == (2, 3, 2)
    assert first.dtype == track.lap_length.dtype
    assert first.device == track.lap_length.device
    assert not torch.equal(first, second)

    mask = torch.tensor([[True, False, False], [False, True, False]], device=first.device)
    controller.reset(mask)
    partial = controller.step(observation)
    torch.testing.assert_close(partial[mask], first[mask])
    controller.reset()
    torch.testing.assert_close(controller.step(observation), first)
    torch.testing.assert_close(controller.step(observation), second)
    torch.testing.assert_close(controller.step(observation)[~mask], partial[~mask])

    checkpoint = tmp_path / "rnn.pt"
    controller.save(checkpoint)
    restored = PPORNNController(track, 12000, 24000, hidden_size=16)
    restored.load(checkpoint)
    assert restored.hidden_size == 8
    torch.testing.assert_close(restored.step(observation), first)

    mlp = PPOController(track, 12000, 24000, hidden_size=8)
    with pytest.raises(ValueError, match="uses architecture 'gru', expected 'mlp'"):
        mlp.load(checkpoint)
    mlp.save(checkpoint)
    legacy = torch.load(checkpoint, weights_only=True)
    del legacy["architecture"]
    torch.save(legacy, checkpoint)
    mlp.load(checkpoint)
    with pytest.raises(ValueError, match="uses architecture 'mlp', expected 'gru'"):
        restored.load(checkpoint)
