"""Run a batched point-mass rollout with Stanley centerline tracking."""

import argparse
import logging
import math

import torch
from torch import Tensor

from ai_racing.config import resolve_device
from ai_racing.controllers import StanleyController
from ai_racing.logging import configure_logging
from ai_racing.tracks import Track, circle, load_csv, oval, rounded_rectangle

from .centerline import CenterlineReference, CenterlineSimulation
from .point_mass import PointMass

logger = logging.getLogger("ai_racing.simulation")


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    presets = {"circle": circle, "oval": oval, "rounded_rectangle": rounded_rectangle}
    defaults = PointMass()
    parser.add_argument("--track", default="oval", help="Preset name or path to a circuit CSV.")
    parser.add_argument("--speed", type=float, default=18.0, help="Target speed in m/s.")
    parser.add_argument("--seconds", type=float, help="Duration in seconds. Defaults to one nominal lap.")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of independent vehicles.")
    parser.add_argument("--device", default="cpu", help="PyTorch rollout device, such as auto or cuda:0.")
    parser.add_argument("--physics-dt", type=float, default=defaults.dt, help="Physics step in seconds.")
    parser.add_argument(
        "--controller-dt", type=float, default=CenterlineSimulation.DEFAULT_CONTROLLER_DT,
        help="Controller update period in seconds.",
    )
    parser.add_argument("--mass", type=float, default=defaults.mass, help="Vehicle mass in kg.")
    parser.add_argument("--max-fx", type=float, default=defaults.max_fx, help="Forward force limit in N.")
    parser.add_argument("--min-fx", type=float, help="Braking force limit in N (negative, defaults to -max-fx).")
    parser.add_argument("--max-fy", type=float, default=defaults.max_fy, help="Lateral force limit in N.")
    parser.add_argument(
        "--plot", action="store_true", help="Show the first vehicle's path after the rollout."
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive.")

    configure_logging()
    try:
        device = resolve_device(args.device)
        track = presets[args.track]() if args.track in presets else load_csv(args.track)
        track.to(device=device, dtype=torch.float32)
        vehicle = PointMass(mass=args.mass, max_fx=args.max_fx, min_fx=args.min_fx, max_fy=args.max_fy, dt=args.physics_dt)
        reference = CenterlineReference(track, args.speed)
        simulation = CenterlineSimulation(
            vehicle, StanleyController(mass=vehicle.mass), reference, controller_dt=args.controller_dt
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    length = track.lap_length
    duration = length.item() / reference.speed if args.seconds is None else args.seconds
    steps = math.ceil(duration / vehicle.dt)
    start = length * torch.arange(args.batch_size, device=length.device, dtype=length.dtype)
    start = start / args.batch_size
    state = simulation.reset(start)
    history = [state["position"][0].clone()] if args.plot else None
    max_offset = length.new_zeros(())
    max_speed_error = length.new_zeros(())
    for _ in range(steps):
        state = simulation.step(state)
        center = track.sample(state["station"]).center
        offset = (state["position"] - center).norm(dim=-1).amax()
        speed_error = (state["velocity"].norm(dim=-1) - reference.speed).abs().amax()
        max_offset = torch.maximum(max_offset, offset)
        max_speed_error = torch.maximum(max_speed_error, speed_error)
        if history is not None:
            history.append(state["position"][0].clone())

    progress = state["station"] - start
    logger.info(
        "%d vehicles on %s, %.2f s, progress %.1f–%.1f m, max offset %.3f m, max speed error %.3f m/s",
        args.batch_size,
        device,
        steps * vehicle.dt,
        progress.amin().item(),
        progress.amax().item(),
        max_offset.item(),
        max_speed_error.item(),
    )
    if history is not None:
        return _plot_rollout(track, torch.stack(history))
    return 0


def _plot_rollout(track: Track, history: Tensor) -> int:
    import pyqtgraph as pg

    from ai_racing.rendering.track import plot_track

    app = pg.mkQApp("Centerline rollout")
    window = pg.PlotWidget(title="Stanley centerline rollout")
    window.resize(960, 720)
    plot = window.getPlotItem()
    plot_track(plot, track, samples=2048)
    plot.plot(*history.cpu().numpy().T, pen=pg.mkPen("#38bdf8", width=2))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
