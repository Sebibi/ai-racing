import tempfile
import unittest
from pathlib import Path

import torch

from ai_racing.tracks import load_csv


class TrackCsvTests(unittest.TestCase):
    def test_loads_bundled_tum_circuits_with_widths_on_correct_sides(self) -> None:
        data_dir = Path(__file__).resolve().parents[2] / "data" / "tracks"
        for name, start_widths in (
            ("sao_paulo.csv", (7.513, 7.241)),
            ("spielberg.csv", (5.970, 6.167)),
        ):
            with self.subTest(circuit=name):
                track = load_csv(data_dir / name)
                start = track.sample(0.0)
                torch.testing.assert_close(start, track.sample(track.lap_length))
                widths = torch.linalg.vector_norm(
                    track.start_finish_line - start.center, dim=-1
                )
                torch.testing.assert_close(widths, widths.new_tensor(start_widths))
                self.assertGreater(track.lap_length.item(), 4000)

    def test_loads_boundaries_and_widths_with_matching_start_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "circuit.csv"
            path.write_text(
                "center_x,center_y,left_x,left_y,right_x,right_y\n"
                "10,0,8,0,13,0\n"
                "0,10,0,8,0,13\n"
                "-10,0,-8,0,-13,0\n"
                "0,-10,0,-8,0,-13\n"
                "10,0,8,0,13,0\n",
                encoding="utf-8",
            )
            explicit = load_csv(path)
            path.write_text(
                "center_x,center_y,left_width,right_width\n"
                "10,0,2,3\n"
                "0,10,2,3\n"
                "-10,0,2,3\n"
                "0,-10,2,3\n",
                encoding="utf-8",
            )
            widths = load_csv(path)

        torch.testing.assert_close(
            explicit.start_finish_line,
            torch.tensor([[8.0, 0.0], [13.0, 0.0]], dtype=torch.float64),
        )
        stations = explicit.lap_length * torch.linspace(0, 1, 37, dtype=torch.float64)
        torch.testing.assert_close(explicit.sample(stations), widths.sample(stations))

    def test_rejects_invalid_csv_values_with_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "circuit.csv"
            path.write_text(
                "center_x,center_y,left_width,right_width\n10,0,missing,3\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "CSV line 2"):
                load_csv(path)
