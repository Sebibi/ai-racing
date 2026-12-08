import unittest

import torch

from ai_racing.tracks import circle, oval, rounded_rectangle


class TrackTests(unittest.TestCase):
    def test_presets_wrap_and_are_smooth_at_start_finish(self) -> None:
        for create in (circle, oval, rounded_rectangle):
            with self.subTest(track=create.__name__):
                track = create()
                length = track.lap_length
                station = length * 0.31
                torch.testing.assert_close(track.sample(station - length), track.sample(station))
                torch.testing.assert_close(track.sample(station + length), track.sample(station))
                for order in range(3):
                    torch.testing.assert_close(
                        track.sample(-1e-7, derivative=order),
                        track.sample(1e-7, derivative=order),
                        atol=1e-6,
                        rtol=0,
                    )

    def test_batched_evaluation_and_derivatives_stay_on_rollout_device(self) -> None:
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                track = circle().to(device=device, dtype=torch.float32)
                stations = torch.arange(12, device=device, dtype=torch.float32).reshape(3, 4).T
                stations.requires_grad_()
                section = track.sample(stations)
                derivative = track.sample(stations, derivative=1)
                for points in (*section, *derivative):
                    self.assertEqual(points.shape, (4, 3, 2))
                    self.assertEqual(points.device, stations.device)
                    self.assertEqual(points.dtype, stations.dtype)
                (gradient,) = torch.autograd.grad(section.center[..., 0].sum(), stations)
                torch.testing.assert_close(gradient, derivative.center[..., 0])
