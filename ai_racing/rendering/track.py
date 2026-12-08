import pyqtgraph as pg
import torch

from ai_racing.tracks import Track


def plot_track(
    plot: pg.PlotItem, track: Track, *, samples: int = 1024
) -> tuple[pg.PlotDataItem, ...]:
    """Add a circuit and its start line to a PyQtGraph plot on the GUI thread."""
    if samples < 3:
        raise ValueError("Track rendering requires at least three samples.")
    length = track.lap_length
    stations = torch.linspace(
        0, 1, samples + 1, device=length.device, dtype=length.dtype
    ) * length
    section = track.sample(stations)

    plot.setAspectLocked()
    plot.setLabel("bottom", "x", units="m")
    plot.setLabel("left", "y", units="m")
    return tuple(
        plot.plot(*points.detach().cpu().numpy().T, pen=pg.mkPen(color, width=width))
        for points, color, width in (
            (section.left, "#dde4ec", 2),
            (section.right, "#dde4ec", 2),
            (section.center, "#788895", 1),
            (track.start_finish_line, "#e6b64c", 3),
        )
    )
