import argparse
import sys
from pathlib import Path

import pytest
import torch
import yaml

import plan
from ai_racing.config import parse_config_args, resolve_device, save_run_config
from ai_racing.planning.track_phases import TRACK_PHASES


@pytest.mark.parametrize(
    ("selection", "cuda_available", "expected"),
    [("auto", False, "cpu"), ("auto", True, "cuda"), ("cpu", True, "cpu"), ("cuda:1", True, "cuda:1")],
)
def test_resolve_device(selection: str, cuda_available: bool, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)

    assert str(resolve_device(selection)) == expected


def test_explicit_cuda_requires_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="CUDA requires a CUDA-enabled PyTorch build"):
        resolve_device("cuda")


def test_cli_overrides_selected_yaml_settings(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "shared:\n"
        "  track: oval\n"
        "  mass: 900\n"
        "  output_dir: shared-output\n"
        "plan:\n"
        "  mesh_step: 5\n"
        "play:\n"
        "  track: tracks/local.csv\n"
        "  output_dir: play-output\n"
        "  render: true\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--track")
    parser.add_argument("--mass", type=float)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)

    args = parse_config_args(parser, "play", ["--config", str(config), "--mass", "850", "--no-render"])

    assert args.track == str(tmp_path / "tracks" / "local.csv")
    assert args.mass == 850.0
    assert args.output_dir == tmp_path / "play-output"
    assert args.render is False

    original = config.read_bytes()
    config.write_text("play: {}\n", encoding="utf-8")
    args.output_dir.mkdir()
    save_run_config(args.output_dir, "play", args)
    assert (args.output_dir / "config.yaml").read_bytes() == original
    assert yaml.safe_load((args.output_dir / "resolved_config.yaml").read_text(encoding="utf-8")) == {
        "play": {
            "track": str(tmp_path / "tracks" / "local.csv"), "mass": 850.0,
            "output_dir": str(args.output_dir), "render": False,
        },
    }


def test_planning_saves_config_in_run_and_latest_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "experiment.yaml"
    config.write_text("# Planning settings\nshared:\n  track: circle\nplan:\n  margin: 0.5\n  view: true\n", encoding="utf-8")
    monkeypatch.setattr(plan, "_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["plan.py", "--config", str(config), "--margin", "0.75", "--no-view"])

    assert plan.main() == 0

    planning = tmp_path / "runs" / "planning"
    latest = planning / "circle_latest"
    output, = (path for path in planning.iterdir() if path != latest)
    resolved_path = output / "resolved_config.yaml"
    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))["plan"]
    assert resolved["track"] == "circle"
    assert resolved["margin"] == 0.75
    assert resolved["view"] is False
    assert resolved["output_dir"] == str(output)
    assert (output / "config.yaml").read_bytes() == config.read_bytes()
    assert (latest / "config.yaml").read_bytes() == config.read_bytes()
    assert (latest / "resolved_config.yaml").read_bytes() == resolved_path.read_bytes()
    assert (latest / TRACK_PHASES).read_bytes() == (output / TRACK_PHASES).read_bytes()


def test_null_in_entry_section_restores_the_parser_default(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("shared:\n  track: oval\nplay:\n  track: null\n", encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default="spielberg")

    assert parse_config_args(parser, "play", ["--config", str(config)]).track == "spielberg"


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ("play: [broken", "Configuration"),
        ("play:\n  vehicle: unknown\n", "invalid choice"),
        ("play:\n  typo: 1\n", "unrecognized arguments"),
    ],
)
def test_invalid_yaml_settings_report_cli_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str, error: str
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(content, encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicle", choices=["point_mass"])

    with pytest.raises(SystemExit) as exc:
        parse_config_args(parser, "play", ["--config", str(config)])

    assert exc.value.code == 2
    assert error in capsys.readouterr().err
