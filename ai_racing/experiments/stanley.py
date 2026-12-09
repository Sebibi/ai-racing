"""Evaluate and optimize Stanley parameters in batched physics rollouts."""

import logging
import math
from dataclasses import asdict, dataclass

import optuna
import torch
from optuna.distributions import FloatDistribution
from optuna.trial import TrialState
from tensordict import TensorDictBase

from ai_racing.controllers import StanleyController
from ai_racing.simulation import CenterlineReference, CenterlineSimulation, PointMass
from ai_racing.simulation.rollout import cross_track_error

logger = logging.getLogger(__name__)

_METRIC_BLOCK_STEPS = 64
DEFAULT_CONTROL_SMOOTHING = 0.05
SEARCH_SPACE = {
    "wheelbase": FloatDistribution(1.0, 12.0, log=True),
    "cross_track_gain": FloatDistribution(0.05, 20.0, log=True),
    "speed_gain": FloatDistribution(0.1, 30.0, log=True),
    "soft_speed": FloatDistribution(0.25, 20.0, log=True),
}


@dataclass(frozen=True)
class StanleyTrialMetrics:
    lap_time_s: float | None
    rms_cross_track_error_m: float | None
    max_cross_track_error_m: float | None
    progress_m: float | None
    control_slew_cost_per_s: float | None


@torch.no_grad()
def evaluate_batch(
    simulation: CenterlineSimulation, batch_size: int, max_steps: int,
) -> list[StanleyTrialMetrics]:
    """Measure each vehicle from the lap origin through its first finish or time limit."""
    reference = simulation.reference
    vehicle = simulation.vehicle
    length = reference.path.lap_length
    dt = vehicle.dt
    start_stations = length.new_zeros(batch_size)
    state = simulation.reset(start_stations)
    lap_time = torch.full_like(start_stations, torch.nan)
    max_progress = torch.zeros_like(start_stations)
    squared_error = torch.zeros_like(start_stations)
    peak_error = torch.zeros_like(start_stations)
    control_slew_cost = torch.zeros_like(start_stations)
    sample_count = torch.ones_like(start_stations, dtype=torch.int64)  # The initial error is zero.
    valid = torch.ones_like(start_stations, dtype=torch.bool)
    force_limits = length.new_tensor([max(vehicle.max_fx, -vehicle.min_fx), vehicle.max_fy])
    previous_force = None
    control_times, requested_forces = [], []

    def record_control(offset: float, observation: TensorDictBase) -> None:
        control_times.append(step * dt + offset)
        requested_forces.append(observation["requested_force"])

    for start in range(0, max_steps, _METRIC_BLOCK_STEPS):
        count = min(_METRIC_BLOCK_STEPS, max_steps - start)
        previous_station = state["station"]
        positions, stations = [], []
        control_times.clear()
        requested_forces.clear()
        for step in range(count):
            state = simulation.step(state, on_control=record_control)
            positions.append(state["position"])
            stations.append(state["station"])

        progress = torch.stack(stations)
        errors = cross_track_error(torch.stack(positions), reference.sample(progress))
        finite = progress.isfinite() & errors.square().isfinite()
        active = lap_time.isnan() & valid
        indices = torch.arange(count, device=length.device)[:, None]
        first_crossing = torch.where(progress >= length, indices, count).amin(dim=0)
        window = active & (indices <= first_crossing)
        valid &= (finite | ~window).all(dim=0)

        measured = window & finite
        errors = errors.masked_fill(~measured, 0)
        sample_count += measured.sum(dim=0)
        squared_error += errors.square().sum(dim=0)
        peak_error = torch.maximum(peak_error, errors.abs().amax(dim=0))
        max_progress = torch.maximum(max_progress, progress.masked_fill(~measured, 0).amax(dim=0))

        crossed = active & valid & (first_crossing < count)
        index = first_crossing.clamp_max(count - 1)[None]
        before = torch.cat((previous_station[None], progress[:-1])).gather(0, index).squeeze(0)
        after = progress.gather(0, index).squeeze(0)
        fraction = torch.where(crossed, length - before, 0) / torch.where(crossed, after - before, 1)
        finish_offset = (first_crossing + fraction) * dt
        lap_time = torch.where(crossed, start * dt + finish_offset, lap_time)

        if requested_forces:
            # Use applied forces at controller ticks, including ticks inside a physics step.
            applied_force = vehicle.limit_force(torch.stack(requested_forces)) / force_limits
            if previous_force is None:
                previous_force = applied_force[:1]
            force_change = applied_force.diff(dim=0, prepend=previous_force)
            previous_force = applied_force[-1:]
            tick_time = length.new_tensor(control_times)[:, None]
            control_window = active & (~crossed | (tick_time < finish_offset))
            cost = force_change.square().sum(dim=-1).masked_fill(~control_window, 0)
            control_slew_cost += cost.sum(dim=0) / simulation.controller_dt
            valid &= control_slew_cost.isfinite()

        # Check once per block to keep the per-step physics loop on the rollout device.
        if not (lap_time.isnan() & valid).any():
            break

    rms_error = (squared_error / sample_count).sqrt()
    metrics = torch.stack((lap_time, rms_error, peak_error, max_progress, control_slew_cost), dim=-1)
    metrics = metrics.masked_fill(~valid[:, None], torch.nan)
    return [
        StanleyTrialMetrics(*(value if math.isfinite(value) else None for value in row))
        for row in metrics.cpu().tolist()
    ]


def tune_stanley(
    vehicle: PointMass,
    reference: CenterlineReference,
    *,
    controller_dt: float,
    start_speed: float | None,
    max_seconds: float,
    trials: int,
    batch_size: int,
    tracking_weight: float,
    seed: int,
    control_smoothing: float = DEFAULT_CONTROL_SMOOTHING,
) -> optuna.Study:
    """Minimize lap time with penalties for tracking error and squared force slew."""
    if trials < 1 or batch_size < 1:
        raise ValueError("--trials and --batch-size must be positive.")
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("--max-seconds must be finite and positive.")
    if not math.isfinite(tracking_weight) or tracking_weight < 0:
        raise ValueError("--tracking-weight must be finite and nonnegative.")
    if not math.isfinite(control_smoothing) or control_smoothing < 0:
        raise ValueError("--control-smoothing must be finite and nonnegative.")

    study = optuna.create_study(
        study_name="stanley", direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
    )
    baseline = StanleyController(mass=vehicle.mass)
    study.enqueue_trial({name: getattr(baseline, name) for name in SEARCH_SPACE})
    max_steps = math.ceil(max_seconds / vehicle.dt)
    length = reference.path.lap_length
    complete = 0
    for start in range(0, trials, batch_size):
        batch = [study.ask(SEARCH_SPACE) for _ in range(min(batch_size, trials - start))]
        parameters = length.new_tensor([[trial.params[name] for name in SEARCH_SPACE] for trial in batch])
        settings = dict(zip(SEARCH_SPACE, parameters.unbind(dim=1), strict=True))
        controller = StanleyController(mass=vehicle.mass, **settings)
        simulation = CenterlineSimulation(
            vehicle, controller, reference, controller_dt=controller_dt, start_speed=start_speed,
        )

        for trial, metrics in zip(batch, evaluate_batch(simulation, len(batch), max_steps), strict=True):
            for name, value in asdict(metrics).items():
                trial.set_user_attr(name, value)
            if metrics.rms_cross_track_error_m is None or metrics.control_slew_cost_per_s is None:
                study.tell(trial, state=TrialState.FAIL)
            elif metrics.lap_time_s is None:
                study.tell(trial, state=TrialState.PRUNED)
            else:
                score = (
                    metrics.lap_time_s + tracking_weight * metrics.rms_cross_track_error_m
                    + control_smoothing * metrics.control_slew_cost_per_s
                )
                if not math.isfinite(score):
                    raise ValueError("Trial score overflowed. Reduce the tracking or control smoothing weight.")
                study.tell(trial, score)
                complete += 1
        logger.info("Evaluated %d/%d trials, %d laps completed", start + len(batch), trials, complete)

    return study
