import argparse
from pathlib import Path

import pytest

from ai_racing.config import parse_config_args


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
