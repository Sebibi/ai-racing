"""Open a gallery of the generated tracks and the circuit CSVs."""

import argparse
import os
from pathlib import Path

import pyqtgraph as pg

from ai_racing.tracks import circle, load_csv, oval, rounded_rectangle

from .track import plot_track

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Render offscreen and replace .track-previews/latest.png.",
    )
    args = parser.parse_args()
    if args.snapshot:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    tracks = [("Circle", circle()), ("Oval", oval()), ("Rounded rectangle", rounded_rectangle())]
    circuit_names = {
        "sao_paulo": "Interlagos (São Paulo)",
        "spielberg": "Red Bull Ring (Spielberg)",
    }
    for path in sorted((_PROJECT_ROOT / "data" / "tracks").glob("*.csv")):
        name = circuit_names.get(path.stem, path.stem.replace("_", " ").title())
        tracks.append((name, load_csv(path)))

    app = pg.mkQApp("AI Racing Track Viewer")
    window = pg.GraphicsLayoutWidget(title="AI Racing Track Viewer")
    window.resize(1440, 900)
    for index, (name, track) in enumerate(tracks):
        row, column = divmod(index, 3)
        title = f"{name} · {track.lap_length.item() / 1000:.3f} km"
        plot_track(window.addPlot(row=row, col=column, title=title), track, samples=2048)
    window.show()

    if args.snapshot:
        path = _PROJECT_ROOT / ".track-previews" / "latest.png"
        path.parent.mkdir(exist_ok=True)
        app.processEvents()
        if not window.grab().save(str(path)):
            raise OSError(f"Could not save track preview to {path}")
        print(path)
        return 0

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
