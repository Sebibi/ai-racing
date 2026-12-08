import math
import unittest

import torch

from ai_racing.tracks import circle, oval, rounded_rectangle


class TrackShapeTests(unittest.TestCase):
    def test_default_presets_are_f1_scale(self) -> None:
        for create in (circle, oval, rounded_rectangle):
            with self.subTest(track=create.__name__):
                track = create()
                self.assertGreater(track.lap_length.item(), 4200)
                self.assertLess(track.lap_length.item(), 4500)
                stations = track.lap_length * torch.linspace(0, 1, 1024, dtype=torch.float64)
                section = track.sample(stations)
                widths = (section.left - section.right).norm(dim=-1)
                torch.testing.assert_close(
                    widths, torch.full_like(widths, 12.0), atol=0.01, rtol=0
                )

    def test_circle_geometry_and_start_finish(self) -> None:
        track = circle(radius=40, track_width=8)
        self.assertAlmostEqual(track.lap_length.item(), 2 * math.pi * 40, places=3)
        stations = track.lap_length * torch.tensor([0.0, 0.13, 0.25], dtype=torch.float64)
        section = track.sample(stations)
        for curve, radius in zip(section, (40.0, 36.0, 44.0), strict=True):
            torch.testing.assert_close(
                curve.norm(dim=-1), torch.full_like(stations, radius), atol=2e-5, rtol=0
            )
        expected = torch.tensor([[36.0, 0.0], [44.0, 0.0]], dtype=torch.float64)
        torch.testing.assert_close(track.start_finish_line, expected)
        torch.testing.assert_close(
            track.sample_start_finish(torch.tensor([0.0, 0.5, 1.0])),
            torch.tensor([[36.0, 0.0], [40.0, 0.0], [44.0, 0.0]], dtype=torch.float64),
        )

    def test_oval_and_rounded_rectangle_have_expected_dimensions(self) -> None:
        for track, dimensions, tolerance in (
            (oval(semi_major=60, semi_minor=30), (120, 60), 0.01),
            (rounded_rectangle(length=140, height=100, corner_radius=20), (140, 100), 0.1),
        ):
            stations = torch.linspace(0, 1, 1024, dtype=torch.float64) * track.lap_length
            center = track.sample(stations).center
            torch.testing.assert_close(
                center.amax(dim=0) - center.amin(dim=0),
                center.new_tensor(dimensions),
                atol=tolerance,
                rtol=0,
            )
