"""Plot a saved racing-line plan and its acceleration and speed profiles."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from ai_racing.planning.artifacts import plan_csv_path, read_plan_summary
from ai_racing.simulation.point_mass import POINT_MASS_MODELS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Plan directory or racing_line.csv.")
    parser.add_argument("--show", action="store_true", help="Open the interactive plots.")
    args = parser.parse_args()
    csv_path = plan_csv_path(args.result)
    try:
        summary = read_plan_summary(csv_path)
        if summary is None:
            raise ValueError("Expected a saved plan with its summary.json.")
        data = np.genfromtxt(csv_path, delimiter=",", names=True, ndmin=1)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if not args.show:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    app = pg.mkQApp("AI Racing Plan")
    window = pg.GraphicsLayoutWidget(title="AI Racing Plan")
    window.resize(1440, 960)
    window.addLabel(
        f"{Path(summary['track']).stem.replace('_', ' ').title()} · "
        f"Planned lap {summary['lap_time_s']:.3f} s",
        row=0, col=0, colspan=2, size="14pt",
    )
    path = window.addPlot(row=1, col=0, title="Racing line")
    path.setAspectLocked()
    path.setLabel("bottom", "x", units="m")
    path.setLabel("left", "y", units="m")
    path.addLegend()
    for boundary in ("left", "right"):
        path.plot(
            _closed(data[f"{boundary}_x_m"]), _closed(data[f"{boundary}_y_m"]),
            pen=pg.mkPen("#bac5d1", width=1),
        )
    path.plot(
        _closed(data["center_x_m"]), _closed(data["center_y_m"]),
        pen=pg.mkPen("#7f8c9b", style=QtCore.Qt.PenStyle.DashLine), name="Centerline",
    )
    path.plot(
        _closed(data["x_m"]), _closed(data["y_m"]),
        pen=pg.mkPen("#38bdf8", width=2), name="Optimized line",
    )
    path.plot(
        [data["left_x_m"][0], data["right_x_m"][0]],
        [data["left_y_m"][0], data["right_y_m"][0]],
        pen=pg.mkPen("#f4c56b", width=3),
    )

    grip = window.addPlot(row=1, col=1, title="Traction envelope")
    grip.setAspectLocked()
    grip.setLabel("bottom", "Lateral acceleration", units="m/s²")
    grip.setLabel("left", "Longitudinal acceleration", units="m/s²")
    grip.addLegend()
    settings = summary["vehicle"]
    vehicle = POINT_MASS_MODELS[settings.get("model", "point_mass")](
        mass=settings["mass_kg"], max_fx=settings["max_fx_n"],
        min_fx=settings.get("min_fx_n"), max_fy=settings["max_fy_n"],
    )
    ax, ay = vehicle.acceleration_envelope(torch.linspace(0, 2 * np.pi, 361)).numpy().T
    grip.plot(
        ay, ax,
        pen=pg.mkPen("#f4c56b", width=2), name="Force limit",
    )
    grip.plot(
        data["ay_mps2"], data["ax_mps2"], pen=None, symbol="o", symbolSize=4,
        symbolPen=None, symbolBrush=pg.mkBrush(56, 189, 248, 145), name="Plan samples",
    )

    station = data["track_station_m"] / 1000
    speed = window.addPlot(row=2, col=0, title="Reference speed")
    speed.setLabel("bottom", "Centerline station", units="km")
    speed.setLabel("left", "Speed", units="km/h")
    speed.plot(station, data["speed_mps"] * 3.6, pen=pg.mkPen("#38bdf8", width=2))
    accel = window.addPlot(row=2, col=1, title="Acceleration along the lap")
    accel.setLabel("bottom", "Centerline station", units="km")
    accel.setLabel("left", "Acceleration", units="m/s²")
    accel.addLegend()
    accel.plot(station, data["ax_mps2"], pen=pg.mkPen("#f4c56b", width=2), name="Longitudinal")
    accel.plot(station, data["ay_mps2"], pen=pg.mkPen("#38bdf8", width=2), name="Lateral")
    accel.setXLink(speed)

    window.show()
    app.processEvents()
    output = csv_path.with_name("plots.png")
    if not window.grab().save(str(output)):
        raise OSError(f"Could not save {output}")
    print(output.resolve())
    if args.show:
        return app.exec()
    window.close()
    return 0


def _closed(values: np.ndarray) -> np.ndarray:
    return np.append(values, values[0])


if __name__ == "__main__":
    raise SystemExit(main())
