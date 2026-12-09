"""Shared setup and reporting for the physics and PPO benchmarks."""

import argparse
import os
from collections.abc import Callable
from statistics import median

import torch

from ai_racing.simulation.point_mass import POINT_MASS_MODELS


def benchmark_parser(description: str, *, repeats: int) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--num-envs", type=int, nargs="+", default=[1, 2, 4, 8, 16, 64],
                        help="Vehicle batch sizes to compare. A batch size of 1 is always measured.")
    parser.add_argument("--cpu-threads", type=int, nargs="+",
                        help="PyTorch intra-op thread counts to compare. One thread is always measured.")
    parser.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda:0.")
    parser.add_argument("--vehicle", choices=POINT_MASS_MODELS, default="point_mass")
    parser.add_argument("--physics-dt", type=float, default=0.1, help="Physics period in seconds.")
    parser.add_argument("--repeats", type=int, default=repeats, help="Timed trials per configuration.")
    return parser


def parse_benchmark_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    try:
        args.device = torch.device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.device.type not in {"cpu", "cuda"}:
        parser.error("Choose a CPU or CUDA device.")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requires a CUDA-enabled PyTorch build and an available GPU.")
    args.cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    if args.cpu_threads is None:
        args.cpu_threads = [n for n in (1, 2, 4, 8) if n <= args.cpu_count] if args.device.type == "cpu" else [1]
    if min(*args.num_envs, *args.cpu_threads, args.repeats) < 1:
        parser.error("Batch sizes, thread counts, and repeat count must be positive.")
    args.num_envs = sorted({1, *args.num_envs})
    args.cpu_threads = sorted({1, *args.cpu_threads})
    return args


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def report_benchmarks(
    args: argparse.Namespace, work: int, unit: str, measure: Callable[[int], float],
) -> None:
    """Report batching speedup and isolate the effect of threads at each batch size."""
    print(f"PyTorch {torch.__version__} on {args.device} | {args.cpu_count} available logical CPUs")
    print(f"{work:,} {unit} per timed trial | median of {args.repeats} trials")
    print("Speedup uses 1 env and 1 thread as the baseline. Thread gain compares the same env count at 1 thread.")
    print(f"{'Envs':>5} {'Threads':>7} {'Median s':>10} {'Range s':>17} {f'{unit}/s':>19} "
          f"{'Speedup':>8} {'Thread gain':>11}", flush=True)
    baseline = 0.0
    for num_envs in args.num_envs:
        single_thread = 0.0
        for threads in args.cpu_threads:
            torch.set_num_threads(threads)
            times = [measure(num_envs) for _ in range(args.repeats)]
            elapsed = median(times)
            if threads == 1:
                single_thread = elapsed
                if num_envs == 1:
                    baseline = elapsed
            span = f"{min(times):.4f}–{max(times):.4f}"
            print(
                f"{num_envs:5d} {threads:7d} {elapsed:10.4f} {span:>17} "
                f"{work / elapsed:19,.0f} {baseline / elapsed:7.2f}× {single_thread / elapsed:10.2f}×",
                flush=True,
            )
