import csv
from pathlib import Path

import numpy as np

from .track import RacingLine, Track

_BOUNDARY_COLUMNS = ("center_x", "center_y", "left_x", "left_y", "right_x", "right_y")
_WIDTH_COLUMNS = ("center_x", "center_y", "left_width", "right_width")
_TUM_WIDTH_COLUMNS = ("x_m", "y_m", "w_tr_left_m", "w_tr_right_m")


def load_racing_line(path: str | Path, *, include_speed: bool = True) -> RacingLine:
    """Load x_m,y_m and optional speed_mps samples, starting at the lap origin."""
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        header = file.readline().strip().removeprefix("#")
        fields = [column.strip() for column in header.split(",")]
        if not {"x_m", "y_m"}.issubset(fields):
            raise ValueError("Racing line CSV must have x_m,y_m columns.")
        columns = [fields.index("x_m"), fields.index("y_m")]
        if include_speed and "speed_mps" in fields:
            columns.append(fields.index("speed_mps"))
        data = np.loadtxt(file, delimiter=",", usecols=columns, ndmin=2)
    return RacingLine(data[:, :2], speeds=data[:, 2] if len(columns) == 3 else None)


def load_csv(path: str | Path) -> Track:
    """Load ordered track samples with explicit boundaries or side widths in meters."""
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        headers = [name.strip() for name in (reader.fieldnames or [])]
        if headers:
            headers[0] = headers[0].removeprefix("#").strip()
        reader.fieldnames = headers
        if set(_BOUNDARY_COLUMNS).issubset(headers):
            columns = _BOUNDARY_COLUMNS
        elif set(_WIDTH_COLUMNS).issubset(headers):
            columns = _WIDTH_COLUMNS
        elif set(_TUM_WIDTH_COLUMNS).issubset(headers):
            columns = _TUM_WIDTH_COLUMNS
        else:
            raise ValueError(
                "Track CSV needs center_x, center_y and either left_x, left_y, "
                "right_x, right_y or left_width, right_width. "
                "TUMFTM x_m, y_m, w_tr_right_m, w_tr_left_m are also supported."
            )

        rows = []
        for row in reader:
            try:
                rows.append([float(row[column]) for column in columns])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid track sample on CSV line {reader.line_num}.") from exc

    data = np.asarray(rows, dtype=np.float64).reshape(-1, len(columns))
    if columns == _BOUNDARY_COLUMNS:
        return Track(data[:, :2], data[:, 2:4], data[:, 4:6])
    return Track.from_centerline(data[:, :2], data[:, 2], data[:, 3])
