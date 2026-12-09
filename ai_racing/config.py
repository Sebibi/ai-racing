"""Read shared YAML settings through the entry point's argument parser."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import yaml

_SECTIONS = ("shared", "plan", "play", "train")
_PATH_OPTIONS = {"checkpoint", "racing_line", "output_dir"}


def parse_config_args(
    parser: argparse.ArgumentParser, section: str, argv: Sequence[str] | None = None
) -> argparse.Namespace:
    """Apply CLI flags over the entry point's YAML settings and argument defaults."""
    parser.add_argument("--config", type=Path, help="Shared YAML configuration file.")
    args = parser.parse_args(argv)
    if args.config is None:
        return args

    path = args.config.expanduser().resolve()
    try:
        options = _config_options(path, section)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"Configuration {path}: {exc}")

    defaults = parser.parse_args(options)
    return parser.parse_args(argv, namespace=defaults)


def _config_options(path: Path, section: str) -> list[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, dict):
        raise ValueError("Expected a mapping of shared, plan, play, and train settings.")
    for name, values in data.items():
        if name not in _SECTIONS:
            raise ValueError(f"Unknown section {name!r}. Use shared, plan, play, or train.")
        if not isinstance(values, dict):
            raise ValueError(f"Section {name!r} must be a mapping.")

    settings = {**data.get("shared", {}), **data.get(section, {})}
    options = []
    for key, value in settings.items():
        if not isinstance(key, str) or not key.isidentifier() or key in {"config", "help"}:
            raise ValueError(f"Invalid option name {key!r}. Use CLI option names with underscores.")
        if value is None:
            continue
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            options.append(f"--{flag}" if value else f"--no-{flag}")
        elif isinstance(value, (str, int, float)):
            options.append(f"--{flag}={_resolve_path(key, str(value), path.parent)}")
        else:
            raise ValueError(f"Option {key!r} must be a scalar value.")
    return options


def _resolve_path(key: str, value: str, directory: Path) -> str:
    path = Path(value).expanduser()
    if key in _PATH_OPTIONS or (
        key == "track" and (path.parent != Path(".") or path.suffix.lower() == ".csv")
    ):
        return str(directory / path)
    return value
