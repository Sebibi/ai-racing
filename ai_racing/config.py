"""Resolve shared settings for the command-line entry points."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
import yaml

_SECTIONS = ("shared", "plan", "play", "train", "tune")
_PATH_OPTIONS = {
    "checkpoint", "racing_line", "reset_racing_line", "progress_racing_line", "output_dir", "phase_plan", "phases_from",
}


def resolve_device(selection: str) -> torch.device:
    """Choose CUDA for auto when available, or honor an explicit PyTorch device."""
    if selection == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(selection)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requires a CUDA-enabled PyTorch build and an available GPU.")
    return device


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
        contents = path.read_bytes()
        options = _config_options(contents.decode("utf-8"), path.parent, section)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"Configuration {path}: {exc}")

    defaults = parser.parse_args(options)
    args = parser.parse_args(argv, namespace=defaults)
    args._config_contents = contents
    return args


def save_run_config(output: Path, section: str, args: argparse.Namespace, **resolved: str | float | Path | None) -> None:
    """Save the source YAML and the entry point's effective settings in a run directory."""
    settings = {key: value for key, value in vars(args).items() if key not in {"config", "_config_contents"}}
    settings.update(resolved, output_dir=output)
    directory = Path.cwd()
    for key, value in settings.items():
        if isinstance(value, (Path, str)):
            settings[key] = _resolve_path(key, str(value), directory)

    (output / "resolved_config.yaml").write_text(yaml.safe_dump({section: settings}), encoding="utf-8")
    if hasattr(args, "_config_contents"):
        (output / "config.yaml").write_bytes(args._config_contents)


def _config_options(contents: str, directory: Path, section: str) -> list[str]:
    data = yaml.safe_load(contents)
    if data is None:
        return []
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping with sections from {', '.join(_SECTIONS)}.")
    for name, values in data.items():
        if name not in _SECTIONS:
            raise ValueError(f"Unknown section {name!r}. Use one of {', '.join(_SECTIONS)}.")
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
            options.append(f"--{flag}={_resolve_path(key, str(value), directory)}")
        elif section == "train" and key == "episode_seconds" and isinstance(value, list):
            if len(value) != 2 or not all(type(bound) in (int, float) for bound in value):
                raise ValueError("episode_seconds must contain two numeric bounds.")
            options.extend([f"--{flag}", *map(str, value)])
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
