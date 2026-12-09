"""Benchmark real PPO collection and updates with equal work per trial."""

import logging
from time import perf_counter

import torch

from ai_racing.controllers import PPOController
from ai_racing.experiments.benchmark import benchmark_parser, parse_benchmark_args, report_benchmarks, synchronize
from ai_racing.experiments.ppo import PPOTraining, train_ppo
from ai_racing.logging import configure_logging
from ai_racing.simulation.point_mass import POINT_MASS_MODELS
from ai_racing.simulation.racing_env import RacingEnv
from ai_racing.tracks.catalog import load_track


def main() -> None:
    parser = benchmark_parser(__doc__, repeats=2)
    defaults = PPOTraining()
    parser.add_argument("--track", default="spielberg")
    parser.add_argument("--controller-dt", type=float, default=0.1)
    parser.add_argument("--frames-per-update", type=int, default=512,
                        help="Fixed transitions per PPO update, divisible by each environment count.")
    parser.add_argument("--updates", type=int, default=1, help="Timed PPO updates per trial.")
    parser.add_argument("--warmup-updates", type=int, default=1, help="Untimed PPO updates per trial.")
    parser.add_argument("--num-mini-batches", type=int, default=defaults.num_mini_batches)
    parser.add_argument("--ppo-epochs", type=int, default=defaults.ppo_epochs)
    parser.add_argument("--desired-kl", type=float, default=defaults.desired_kl,
                        help="Target PPO KL divergence. Use 0 for a fixed learning rate.")
    parser.add_argument("--hidden-size", type=int, default=64)
    args = parse_benchmark_args(parser)
    if min(args.updates, args.warmup_updates, args.hidden_size) < 1:
        parser.error("Updates, warmup updates, and hidden size must be positive.")
    if args.frames_per_update < 2 or any(args.frames_per_update % size for size in args.num_envs):
        parser.error("--frames-per-update must contain at least two frames and divide evenly across each batch.")
    configure_logging(logging.WARNING)
    try:
        vehicle = POINT_MASS_MODELS[args.vehicle](dt=args.physics_dt)
        track = load_track(args.track).to(device=args.device, dtype=torch.float32)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    warmup_frames = args.warmup_updates * args.frames_per_update
    total_updates = args.warmup_updates + args.updates
    total_frames = total_updates * args.frames_per_update

    def measure(num_envs: int) -> float:
        torch.manual_seed(0)
        env = RacingEnv(track, vehicle, num_envs=num_envs, controller_dt=args.controller_dt,
                        start_speed=18.0, episode_seconds=300.0)
        env.set_seed(0)
        controller = PPOController(track, vehicle.max_fx, vehicle.max_fy, hidden_size=args.hidden_size)
        settings = PPOTraining(updates=total_updates, rollout_steps=args.frames_per_update // num_envs,
                               num_mini_batches=args.num_mini_batches, ppo_epochs=args.ppo_epochs,
                               desired_kl=args.desired_kl)
        start = elapsed = None

        def record_timing(_metrics: dict[str, float], frames: int) -> None:
            nonlocal start, elapsed
            if frames == warmup_frames:
                synchronize(args.device)
                start = perf_counter()
            elif frames == total_frames and start is not None:
                synchronize(args.device)
                elapsed = perf_counter() - start

        train_ppo(controller, env, settings, record_timing)
        if elapsed is None:
            raise RuntimeError("PPO did not collect the expected number of transitions.")
        return elapsed

    print(f"PPO on {args.track} with {args.vehicle} | {args.frames_per_update:,} transitions/update | "
          f"{args.ppo_epochs} epochs | {args.num_mini_batches} minibatches per epoch | desired KL {args.desired_kl:g}")
    print(f"Physics dt={vehicle.dt:g} s | control dt={args.controller_dt:g} s | {args.warmup_updates} warmup updates")
    try:
        report_benchmarks(args, args.updates * args.frames_per_update, "transitions", measure)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
