"""Benchmark vehicle dynamics over identical trajectories at different batch sizes."""

from math import tau
from time import perf_counter

import torch
from tensordict import TensorDict

from ai_racing.experiments.benchmark import benchmark_parser, parse_benchmark_args, report_benchmarks, synchronize
from ai_racing.simulation.point_mass import POINT_MASS_MODELS


@torch.no_grad()
def main() -> None:
    parser = benchmark_parser(__doc__, repeats=3)
    parser.add_argument("--cars", type=int, default=512,
                        help="Total trajectories per trial, divisible by each batch size.")
    parser.add_argument("--steps", type=int, default=16, help="Physics steps per trajectory.")
    parser.add_argument("--warmup-steps", type=int, default=16, help="Untimed steps on one batch before each trial.")
    args = parse_benchmark_args(parser)
    if args.cars < 1 or args.steps < 1 or args.warmup_steps < 0:
        parser.error("Cars and steps must be positive, and warmup steps must be nonnegative.")
    if any(args.cars % size for size in args.num_envs):
        parser.error("--cars must be divisible by every --num-envs batch size.")
    try:
        vehicle = POINT_MASS_MODELS[args.vehicle](dt=args.physics_dt)
    except ValueError as exc:
        parser.error(str(exc))

    generator = torch.Generator().manual_seed(0)
    # Generate the same initial states and force commands for all batch sizes and devices.
    yaw = torch.rand(args.cars, generator=generator) * tau
    speed = 10 + 20 * torch.rand(args.cars, generator=generator)
    initial = TensorDict({
        "position": 100 * torch.rand((args.cars, 2), generator=generator),
        "velocity": speed[:, None] * torch.stack((yaw.cos(), yaw.sin()), dim=-1),
        "yaw": yaw,
    }, batch_size=[args.cars]).to(args.device)
    normalized_force = 2 * torch.rand((args.cars, 2), generator=generator) - 1
    force = (normalized_force * torch.tensor([vehicle.max_fx, vehicle.max_fy])).to(args.device)
    serial_result = None

    def measure(batch_size: int) -> float:
        nonlocal serial_result
        batches = tuple(zip(initial.split(batch_size), force.split(batch_size), strict=True))
        first, command = batches[0]
        for _ in range(args.warmup_steps):
            first = vehicle.step(first, command)
        synchronize(args.device)

        start = perf_counter()
        final = []
        for state, command in batches:
            for _ in range(args.steps):
                state = vehicle.step(state, command)
            final.append(state)
        synchronize(args.device)
        elapsed = perf_counter() - start

        combined = torch.cat(final, dim=0)
        if serial_result is None:
            serial_result = combined
        else:
            for key in combined.keys():
                torch.testing.assert_close(combined[key], serial_result[key], rtol=1e-5, atol=1e-5)
        return elapsed

    print(f"{args.vehicle} | {args.cars:,} trajectories × {args.steps} physics steps | dt={vehicle.dt:g} s")
    report_benchmarks(args, args.cars * args.steps, "vehicle steps", measure)
    print("All configurations matched the serial vehicle states within floating-point tolerance.")


if __name__ == "__main__":
    main()
