from abc import ABC, abstractmethod
from pathlib import Path

from tensordict import TensorDictBase
from torch import Tensor


class Controller(ABC):
    """Compute racing actions for one environment or a batch of environments."""

    @abstractmethod
    def step(self, observation: TensorDictBase) -> Tensor:
        """Return actions with the observation's leading batch shape and device."""

    def reset(self, mask: Tensor | None = None) -> None:
        """Clear per-episode state for the environments selected by the mask.

        Use a boolean tensor with the environment batch shape on the rollout
        device, or pass None to reset all environments. Stateless controllers
        can use this no-op.
        """

    @abstractmethod
    def save(self, path: Path) -> None:
        """Write the controller parameters needed to reproduce its behavior."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Restore controller parameters into this instance."""
