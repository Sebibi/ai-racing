import math

import numpy as np

from .track import Track


def circle(
    radius: float = 685.0, track_width: float = 12.0, *, samples: int = 64
) -> Track:
    """Create a circle with the start line on the positive X axis."""
    return oval(radius, radius, track_width, samples=samples)


def oval(
    semi_major: float = 900.0,
    semi_minor: float = 450.0,
    track_width: float = 12.0,
    *,
    samples: int = 96,
) -> Track:
    """Create an ellipse with its major axis along X."""
    if not math.isfinite(semi_major) or not 0 < semi_minor <= semi_major:
        raise ValueError("Require finite axes with 0 < semi_minor <= semi_major.")
    if samples < 8:
        raise ValueError("A circle or oval requires at least eight samples.")

    half_width = _half_width(track_width, semi_minor * (semi_minor / semi_major))
    angle = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    center = np.column_stack((semi_major * np.cos(angle), semi_minor * np.sin(angle)))
    return Track.from_centerline(center, half_width, half_width)


def rounded_rectangle(
    length: float = 1400.0,
    height: float = 800.0,
    corner_radius: float = 60.0,
    track_width: float = 12.0,
    *,
    samples_per_segment: int = 128,
) -> Track:
    """Create a counterclockwise circuit with four straights and four corners."""
    if not all(math.isfinite(value) for value in (length, height)):
        raise ValueError("Rectangle dimensions must be finite.")
    if not 0 < corner_radius < min(length, height) / 2:
        raise ValueError("Corner radius must be between zero and half the shorter side.")
    if samples_per_segment < 4:
        raise ValueError("Each corner and straight requires at least four samples.")

    half_width = _half_width(track_width, corner_radius)
    x, y = length / 2 - corner_radius, height / 2 - corner_radius
    corners = np.array(((x, -y), (x, y), (-x, y), (-x, -y)))
    fraction = np.linspace(0, 1, samples_per_segment, endpoint=False)
    quarter_turn = np.pi / 2
    angles = (np.arange(4)[:, None] - 1 + fraction) * quarter_turn
    arcs = corners[:, None] + corner_radius * np.stack(
        (np.cos(angles), np.sin(angles)), axis=-1
    )
    end_angles = np.arange(4) * quarter_turn
    arc_ends = corners + corner_radius * np.column_stack(
        (np.cos(end_angles), np.sin(end_angles))
    )
    next_arc_starts = np.roll(arcs[:, 0], -1, axis=0)
    straights = arc_ends[:, None] + fraction[None, :, None] * (
        next_arc_starts - arc_ends
    )[:, None]
    center = np.concatenate((arcs, straights), axis=1).reshape(-1, 2)
    return Track.from_centerline(center, half_width, half_width)


def _half_width(track_width: float, min_radius: float) -> float:
    half_width = track_width / 2
    if not 0 < half_width < min_radius:
        raise ValueError("Half the track width must be positive and below the minimum radius.")
    return half_width
