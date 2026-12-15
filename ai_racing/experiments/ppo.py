import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import torch
from numpy.polynomial.hermite import hermgauss
from tensordict import TensorDictBase
from torch.distributions import Independent, Normal, kl_divergence
from torchrl.collectors import Collector
from torchrl.modules import ProbabilisticActor, ValueOperator, set_recurrent_mode
from torchrl.modules.distributions.continuous import SafeTanhTransform
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from ai_racing.controllers import PPOController, PPORNNController
from ai_racing.controllers.ppo import ppo_mlp
from ai_racing.planning.track_phases import PHASE_NAMES, TrackPhases
from ai_racing.simulation.racing_env import RacingEnv

logger = logging.getLogger(__name__)
_PHASE_CONDITIONS = (*PHASE_NAMES, "braking")
_PHASE_STD_METRICS = ("mean_policy_std_post_tanh", "mean_policy_std_post_tanh_longitudinal", "mean_policy_std_post_tanh_lateral")


class _ClipPPOLossWithKL(ClipPPOLoss):
    kl: torch.Tensor

    def _log_weight(self, tensordict: TensorDictBase, adv_shape: torch.Size):
        # The PPO forward replaces loc and scale with the current policy's outputs.
        old_loc, old_scale = tensordict["loc"], tensordict["scale"]
        result = super()._log_weight(tensordict, adv_shape)
        _, current, _, _ = result
        with torch.no_grad():
            # The tanh transform is the same for both policies.
            previous = Independent(Normal(old_loc, old_scale, validate_args=False), 1)
            self.kl = kl_divergence(previous, current.base_dist).mean()
        return result


@dataclass(frozen=True)
class PPOTraining:
    updates: int = 200
    rollout_steps: int = 128
    num_mini_batches: int = 16
    ppo_epochs: int = 4
    learning_rate: float = 3e-4
    desired_kl: float = 0.01
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    lr_update_ratio: float = 1.5
    min_lr: float = 1e-5
    max_lr: float = 1e-2
    use_clipped_value_loss: bool = True
    value_loss_coef: float = 1.0
    clip_value: float = 1.0
    eval_interval: int = 100
    eval_init_speed: float = 18.0

    def frames_per_batch(self, num_envs: int, *, recurrent: bool = False) -> int:
        for name in ("updates", "rollout_steps", "num_mini_batches", "ppo_epochs"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.eval_interval < 0:
            raise ValueError("eval_interval must be nonnegative.")
        if not math.isfinite(self.eval_init_speed) or self.eval_init_speed < 0:
            raise ValueError("eval_init_speed must be finite and nonnegative.")
        frames = num_envs * self.rollout_steps
        if frames < 2:
            raise ValueError("A rollout must contain at least two frames.")
        if self.num_mini_batches > frames:
            raise ValueError("num_mini_batches cannot exceed the number of frames per rollout.")
        if recurrent and self.num_mini_batches > num_envs:
            raise ValueError("num_mini_batches cannot exceed num_envs for ppo_rnn.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(self.desired_kl) or self.desired_kl < 0:
            raise ValueError("desired_kl must be finite and nonnegative.")
        if not math.isfinite(self.lr_update_ratio) or self.lr_update_ratio < 1:
            raise ValueError("lr_update_ratio must be finite and at least 1.")
        for name in ("min_lr", "max_lr"):
            bound = getattr(self, name)
            if not math.isfinite(bound) or bound <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.min_lr > self.max_lr:
            raise ValueError("min_lr must be less than or equal to max_lr.")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be finite and nonnegative.")
        if not math.isfinite(self.value_loss_coef) or self.value_loss_coef < 0:
            raise ValueError("value_loss_coef must be finite and nonnegative.")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive.")
        for name in ("gamma", "gae_lambda"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        if not 0 < self.clip_epsilon <= 1:
            raise ValueError("clip_epsilon must be in (0, 1].")
        if not math.isfinite(self.clip_value) or self.clip_value <= 0:
            raise ValueError("clip_value must be finite and positive.")
        return frames


def train_ppo(
    controller: PPOController, env: RacingEnv, settings: PPOTraining,
    log_metrics: Callable[[dict[str, float], int], None],
    *, resume: dict | None = None, evaluation_env: RacingEnv | None = None,
    track_phases: TrackPhases | None = None,
) -> dict:
    recurrent = isinstance(controller, PPORNNController)
    frames_per_batch = settings.frames_per_batch(env.batch_size.numel(), recurrent=recurrent)
    if recurrent:
        env.enable_recurrence(controller.hidden_size)
        if evaluation_env is not None:
            evaluation_env.enable_recurrence(controller.hidden_size)
    # Scale the Gauss-Hermite rule to integrate expectations under a standard normal.
    nodes, weights = hermgauss(32)
    normal_nodes = env.force_scale.new_tensor(nodes * math.sqrt(2))
    normal_weights = env.force_scale.new_tensor(weights / math.sqrt(math.pi))
    if track_phases is not None:
        phase_edges = env.lap_length.new_tensor(track_phases.edges[1:-1])
        phase_ids = torch.as_tensor(track_phases.phase_ids, device=env.device)
        braking = torch.as_tensor(track_phases.braking, device=env.device)
        phase_membership = torch.column_stack((torch.nn.functional.one_hot(phase_ids, len(PHASE_NAMES)).bool(), braking))
    # cuDNN needs training-mode GRU forwards to support backward during optimization.
    actor = controller.actor.train(recurrent)
    critic = ValueOperator(ppo_mlp(controller.hidden_size, 1).to(env.force_scale), in_keys=["observation"]).eval()
    advantage = GAE(gamma=settings.gamma, lmbda=settings.gae_lambda, value_network=critic).to(env.device)
    loss_type = _ClipPPOLossWithKL if settings.desired_kl > 0 else ClipPPOLoss
    loss_module = loss_type(
        actor, critic, clip_epsilon=settings.clip_epsilon,
        loss_critic_type="l2", clip_value=settings.clip_value if settings.use_clipped_value_loss else None,
        entropy_bonus=settings.entropy_coef > 0, entropy_coeff=settings.entropy_coef,
        functional=False, log_explained_variance=False,
    ).to(device=env.device, dtype=env.force_scale.dtype)
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=settings.learning_rate)
    if resume is not None and "critic" in resume:
        critic.load_state_dict(resume["critic"])
        optimizer.load_state_dict(resume["optimizer"])
        if resume.get("base_learning_rate") != settings.learning_rate or settings.desired_kl == 0:
            optimizer.param_groups[0]["lr"] = settings.learning_rate
    collector = Collector(
        env, actor, frames_per_batch=frames_per_batch, total_frames=settings.updates * frames_per_batch,
        device=env.device, track_traj_ids=False, no_cuda_sync=True, auto_register_policy_transforms=False,
    )

    frames = resume["frames"] if resume is not None else 0
    start = perf_counter()
    try:
        for update, rollout in enumerate(collector, start=1):
            env.update_reset_buffer(rollout)
            # GAE stores the old critic predictions that anchor clipping for every epoch.
            with torch.no_grad():
                advantage(rollout)
                values = rollout["advantage"]
                rollout["advantage"] = (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)
            training_batch = rollout if recurrent else rollout.reshape(-1)
            diagnostics = []
            for _ in range(settings.ppo_epochs):
                order = torch.randperm(training_batch.shape[0], device=env.device)
                for indices in order.tensor_split(settings.num_mini_batches):
                    minibatch = training_batch[indices]
                    with set_recurrent_mode(recurrent):
                        loss = loss_module(minibatch)
                    if isinstance(loss_module, _ClipPPOLossWithKL):
                        kl = loss_module.kl
                        group = optimizer.param_groups[0]
                        group["lr"] = _adapt_learning_rate(
                            group["lr"], kl.item(), settings.desired_kl,
                            lr_update_ratio=settings.lr_update_ratio, min_lr=settings.min_lr, max_lr=settings.max_lr,
                        )
                        loss.set("kl", kl)
                    total = loss["loss_objective"] + settings.value_loss_coef * loss["loss_critic"]
                    if settings.entropy_coef > 0:
                        total = total + loss["loss_entropy"]
                    optimizer.zero_grad(set_to_none=True)
                    total.backward()
                    actor_norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), settings.max_grad_norm)
                    critic_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), settings.max_grad_norm)
                    optimizer.step()
                    diagnostics.append(loss.detach().update({
                        "gradient_norm": torch.hypot(actor_norm, critic_norm),
                        "actor_gradient_norm": actor_norm,
                        "critic_gradient_norm": critic_norm,
                    }))
            collector.update_policy_weights_()

            batch = rollout.reshape(-1)
            frames += batch.numel()
            tensors = _rollout_metrics(rollout["next"], env.controller_dt)
            # The rollout stores the Gaussian scale before tanh squashes the actions.
            mean_policy_std = batch["scale"].mean(dim=0)
            post_tanh_std = _post_tanh_std(batch["loc"], batch["scale"], normal_nodes, normal_weights)
            mean_policy_std_post_tanh = post_tanh_std.mean(dim=0)
            if track_phases is not None:
                station = batch["station"].remainder(env.lap_length)
                segments = torch.bucketize(station.contiguous(), phase_edges, right=True)
                tensors.update(_phase_std_metrics(post_tanh_std, phase_membership[segments]))
            targets = batch["value_target"]
            residuals = targets - batch["state_value"]
            target_variance = targets.var(correction=0)
            eps = torch.finfo(targets.dtype).eps
            tensors.update({
                "ppo/mean_policy_std": mean_policy_std.mean(),
                "ppo/mean_policy_std_longitudinal": mean_policy_std[0],
                "ppo/mean_policy_std_lateral": mean_policy_std[1],
                "ppo/mean_policy_std_post_tanh": mean_policy_std_post_tanh.mean(),
                "ppo/mean_policy_std_post_tanh_longitudinal": mean_policy_std_post_tanh[0],
                "ppo/mean_policy_std_post_tanh_lateral": mean_policy_std_post_tanh[1],
                "ppo/explained_variance": torch.where(
                    target_variance > eps, 1 - residuals.var(correction=0) / target_variance.clamp_min(eps), 0.0,
                ),
            })
            losses = torch.stack(diagnostics).mean(0)
            # TorchRL reports ESS across cars separately at each sequence step.
            tensors["ppo/ESS_per_timestep" if recurrent else "ppo/ESS"] = losses["ESS"].mean()
            tensors.update({f"ppo/{key}": losses[key] for key in (
                "loss_objective", "loss_critic", "entropy", "clip_fraction", "value_clip_fraction", "kl", "kl_approx",
                "gradient_norm", "actor_gradient_norm", "critic_gradient_norm",
            ) if key in losses})
            metrics = dict(zip(tensors, torch.stack(list(tensors.values())).cpu().tolist(), strict=True))
            metrics["ppo/learning_rate"] = optimizer.param_groups[0]["lr"]
            if settings.desired_kl > 0:
                metrics["ppo/desired_kl"] = settings.desired_kl
            if not all(math.isfinite(value) for value in metrics.values()):
                raise RuntimeError(f"PPO produced non-finite metrics at update {update}.")
            if metrics["episode/count"] == 0:
                for key in (
                    "episode/reward_per_step", "episode/length_seconds", "episode/progress_m_per_step",
                    "episode/off_track_rate",
                ):
                    del metrics[key]
            if metrics["episode/laps_completed"] == 0:
                del metrics["episode/lap_time_seconds"]
            if track_phases is not None:
                for phase in _PHASE_CONDITIONS:
                    if metrics[f"phase/{phase}/samples"] == 0:
                        for name in _PHASE_STD_METRICS:
                            del metrics[f"phase/{phase}/{name}"]
            now = perf_counter()
            metrics["train/frames_per_second"] = batch.numel() / (now - start)
            if evaluation_env is not None and settings.eval_interval and (
                update % settings.eval_interval == 0 or update == settings.updates
            ):
                metrics.update(_evaluate_policy(actor, evaluation_env))
                now = perf_counter()
            start = now
            log_metrics(metrics, frames)
            if update % 100 == 0 or update == settings.updates:
                logger.info(
                    "Update %d/%d | %d frames | reward %.3f | speed %.1f m/s | %d laps | %.0f frames/s",
                    update, settings.updates, frames, metrics["rollout/reward"], metrics["rollout/speed_mps"],
                    metrics["episode/laps_completed"], metrics["train/frames_per_second"],
                )
    finally:
        collector.shutdown()
    return {
        "critic": critic.state_dict(), "optimizer": optimizer.state_dict(), "frames": frames,
        "base_learning_rate": settings.learning_rate,
    }


@torch.no_grad()
def _post_tanh_std(
    loc: torch.Tensor, scale: torch.Tensor, nodes: torch.Tensor, weights: torch.Tensor,
) -> torch.Tensor:
    """Estimate the action standard deviation at each rollout state."""
    actions = SafeTanhTransform()(loc.unsqueeze(-1) + scale.unsqueeze(-1) * nodes)
    means = (actions * weights).sum(dim=-1, keepdim=True)
    squared_deviations = actions.sub_(means).square_()
    variances = squared_deviations.mul_(weights).sum(dim=-1)
    return variances.sqrt()


def _phase_std_metrics(std: torch.Tensor, membership: torch.Tensor) -> dict[str, torch.Tensor]:
    metrics = {}
    for phase, mask in zip(_PHASE_CONDITIONS, membership.unbind(dim=-1), strict=True):
        count = mask.sum()
        longitudinal, lateral = (std * mask[:, None]).sum(dim=0) / count.clamp_min(1)
        prefix = f"phase/{phase}"
        metrics[f"{prefix}/samples"] = count
        for name, value in zip(_PHASE_STD_METRICS, ((longitudinal + lateral) / 2, longitudinal, lateral), strict=True):
            metrics[f"{prefix}/{name}"] = value
    return metrics


@torch.no_grad()
def _evaluate_policy(actor: ProbabilisticActor, env: RacingEnv) -> dict[str, float]:
    env.set_seed(42, static_seed=True)
    state = env.reset()
    finished = state["done"].squeeze(-1)
    lap_steps = torch.zeros_like(state["episode_steps"])
    # Check for completion once per block to avoid a device synchronization at every step.
    for step in range(1, env.max_steps + 1):
        action = actor.get_dist(state).deterministic_sample
        state = env.step(state.set("action", action))["next"]
        lap_steps = torch.where(~finished & state["lap_completed"], step, lap_steps)
        finished = finished | state["lap_completed"] | state["done"].squeeze(-1)
        if step % 16 == 0 and finished.all():
            break

    lap_times = [steps * env.controller_dt for steps in lap_steps.tolist() if steps > 0]
    metrics = {"eval/clean_lap_rate": len(lap_times) / env.batch_size.numel()}
    if lap_times:
        metrics["eval/median_lap_time_seconds"] = median(lap_times)
    return metrics


def _adapt_learning_rate(
    rate: float, kl: float, target: float, *,
    lr_update_ratio: float = PPOTraining.lr_update_ratio,
    min_lr: float = PPOTraining.min_lr,
    max_lr: float = PPOTraining.max_lr,
) -> float:
    """Apply the RSL-RL adaptive rule before each minibatch update."""
    if kl > 2 * target:
        rate /= lr_update_ratio
    elif 0 < kl < target / 2:
        rate *= lr_update_ratio
    return min(max(rate, min_lr), max_lr)


def _rollout_metrics(next_state: TensorDictBase, controller_dt: float) -> dict[str, torch.Tensor]:
    reward = next_state["reward"]
    done = next_state["done"].squeeze(-1)
    completed = next_state["lap_completed"]
    episodes = done.sum().to(reward.dtype)
    laps = completed.sum().to(reward.dtype)
    steps = next_state["episode_steps"]
    seconds = steps * controller_dt
    steps_safe = steps.clamp_min(1)
    episode_weight = done.to(reward.dtype) / episodes.clamp_min(1)
    lap_seconds = next_state["lap_steps"] * controller_dt
    progress = next_state["station"] - next_state["episode_start"]
    reward_per_step = next_state["episode_return"] / steps_safe
    progress_per_step = progress / steps_safe
    longitudinal, lateral = next_state["previous_action"].unbind(dim=-1)
    return {
        "rollout/reward": reward.mean(),
        **{f"reward/{name}": term.mean() for name, term in next_state["reward_terms"].items()},
        "rollout/speed_mps": next_state["speed_mps"].mean(),
        "rollout/mean_abs_track_offset": next_state["track_offset"].abs().mean(),
        "rollout/throttle_saturation_rate": (longitudinal >= 0.95).to(reward.dtype).mean(),
        "rollout/brake_saturation_rate": (longitudinal <= -0.95).to(reward.dtype).mean(),
        "rollout/lateral_saturation_rate": (lateral.abs() >= 0.95).to(reward.dtype).mean(),
        "episode/count": episodes,
        "episode/laps_completed": laps,
        "episode/timeouts": next_state["truncated"].sum().to(reward.dtype),
        "episode/off_track_rate": next_state["off_track"].sum() / episodes.clamp_min(1),
        "episode/reward_per_step": (reward_per_step * episode_weight).sum(),
        "episode/length_seconds": (seconds * episode_weight).sum(),
        "episode/progress_m_per_step": (progress_per_step * episode_weight).sum(),
        "episode/lap_time_seconds": (lap_seconds * completed).sum() / laps.clamp_min(1),
    }
