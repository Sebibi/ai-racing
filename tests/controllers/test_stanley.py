from pathlib import Path

from ai_racing.controllers import StanleyController


def test_controller_configuration_round_trips(tmp_path: Path) -> None:
    original = StanleyController(mass=800, cross_track_gain=2.1)
    path = tmp_path / "controller.json"
    original.save(path)

    loaded = StanleyController(mass=900)
    loaded.load(path)
    assert loaded == original
