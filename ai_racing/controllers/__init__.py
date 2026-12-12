"""Shared interface for racing controllers."""

from .base import Controller
from .ppo import PPOController
from .ppo_rnn import PPORNNController
from .stanley import StanleyController

PPO_CONTROLLERS = {"ppo": PPOController, "ppo_rnn": PPORNNController}

__all__ = ["Controller", "PPOController", "PPORNNController", "StanleyController", "PPO_CONTROLLERS"]
