import json
from pathlib import Path

import numpy as np
import pytest

import play
import play_compare
from ai_racing.controllers import StanleyController
from ai_racing.tracks import circle


def test_comparison_uses_first_scenario_and_each_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = tmp_path / "first.yaml"
    first.write_text(
        "shared:\n  track: circle\n  mass: 900\n"
        "play:\n  checkpoint: first.json\n  render: false\n  speed: 10\n"
        "  physics_dt: 0.1\n  controller_dt: 0.15\n",
        encoding="utf-8",
    )
    second = tmp_path / "second.yaml"
    second.write_text(
        "shared:\n  track: oval\n  mass: 500\n"
        "play:\n  checkpoint: second.json\n  render: true\n  speed: 9\n  num_laps: 2\n"
        "  physics_dt: 0.5\n  controller_dt: 0.5\n  reference: opt\n  racing_line: missing.csv\n",
        encoding="utf-8",
    )
    StanleyController(mass=700, speed_gain=1).save(tmp_path / "first.json")
    StanleyController(mass=500, speed_gain=2).save(tmp_path / "second.json")
    monkeypatch.setattr(play, "load_track", lambda _: circle(radius=30))
    output = tmp_path / "comparison"

    assert play_compare.main([
        "--config", str(first), str(second), str(first), "--speed", "12", "--output-dir", str(output),
    ]) == 0

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert [car["label"] for car in metrics["cars"]] == ["1. first", "2. second", "3. first"]
    for car, checkpoint, gain in zip(metrics["cars"], ("first", "second", "first"), (1, 2, 1), strict=True):
        config = car["configuration"]
        assert config["track"] == "circle"
        assert config["vehicle_mass_kg"] == 900
        assert config["physics_dt_s"] == 0.1
        assert config["controller_dt_s"] == 0.15
        assert config["reference"] == "centerline"
        assert config["num_laps"] == 1
        assert config["render"] is False
        assert config["start_speed_mps"] == pytest.approx(12)
        assert config["checkpoint"] == str(tmp_path / f"{checkpoint}.json")
        path = output / car["directory"] / "controls.csv"
        controls = np.genfromtxt(path, delimiter=",", names=True)
        assert controls["requested_fx_n"][0] == pytest.approx(900 * gain * (18 - 12), abs=0.01)
