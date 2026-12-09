import json
import sys
from pathlib import Path

import numpy as np
import pytest

import play
from ai_racing.tracks import circle


@pytest.mark.parametrize(("has_profile", "speed", "expected_start", "expected_target"), [
    (True, 14, 14, 7),
    (True, None, 7, 7),
    (False, 0, 0, 18),
])
def test_stanley_playback_sets_start_speed_independently_of_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    has_profile: bool, speed: float | None, expected_start: float, expected_target: float,
) -> None:
    track = circle(radius=30)
    phase = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    samples = [30 * np.cos(phase), 30 * np.sin(phase)]
    header = "x_m,y_m"
    if has_profile:
        samples.append(7 + 2 * np.sin(phase))
        header += ",speed_mps"
    np.savetxt(tmp_path / "line.csv", np.column_stack(samples), delimiter=",", header=header, comments="")
    config = tmp_path / "config.yaml"
    config.write_text("play:\n  controller: stanley\n  reference: opt\n  racing_line: line.csv\n", encoding="utf-8")
    output = tmp_path / "play"
    argv = ["play.py", "--config", str(config), "--no-render", "--output-dir", str(output)]
    if speed is not None:
        argv.extend(["--speed", str(speed)])
    monkeypatch.setattr(play, "load_track", lambda _: track)
    monkeypatch.setattr(sys, "argv", argv)

    assert play.main() == 0

    telemetry = np.genfromtxt(output / "telemetry.csv", delimiter=",", names=True)
    controls = np.genfromtxt(output / "controls.csv", delimiter=",", names=True)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert telemetry["speed_mps"][0] == pytest.approx(expected_start)
    assert metrics["configuration"]["start_speed_mps"] == pytest.approx(expected_start)
    assert telemetry["reference_speed_mps"][0] == pytest.approx(expected_target)
    if has_profile:
        assert np.ptp(telemetry["reference_speed_mps"]) > 1
        assert metrics["target_speed_mps"] is None
    else:
        np.testing.assert_allclose(telemetry["reference_speed_mps"], expected_target)
        assert metrics["target_speed_mps"] == expected_target
    if expected_start != expected_target:
        assert np.sign(controls["requested_fx_n"][0]) == np.sign(expected_target - expected_start)
