from pathlib import Path

from .csv import load_csv
from .shapes import circle, oval, rounded_rectangle
from .track import Track

TRACK_DATA = Path(__file__).resolve().parents[2] / "data" / "tracks"
_PRESETS = {"circle": circle, "oval": oval, "rounded_rectangle": rounded_rectangle}


def track_csv_path(selection: str) -> Path:
    bundled = TRACK_DATA / f"{selection}.csv"
    return bundled if bundled.is_file() else Path(selection)


def load_track(selection: str) -> Track:
    """Load a generated preset, bundled circuit, or user-supplied track CSV."""
    if selection in _PRESETS:
        return _PRESETS[selection]()
    return load_csv(track_csv_path(selection))
