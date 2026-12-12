import torch
from tensordict import TensorDictBase
from tensordict.nn import TensorDictSequential
from torch import Tensor, nn
from torchrl.modules import GRUModule

from .ppo import PPO_FEATURES, PPO_RUNS, PPOController, _action_parameters

PPO_RNN_RUNS = PPO_RUNS.with_name("ppo_rnn")
LATEST_PPO_RNN_CHECKPOINT = PPO_RNN_RUNS / "latest.pt"


class PPORNNController(PPOController):
    """PPO with one GRU hidden state per vehicle during playback."""

    architecture = "gru"
    _hidden: Tensor | None = None

    def _actor_parameters(self, hidden_size: int) -> TensorDictSequential:
        gru = GRUModule(PPO_FEATURES, hidden_size, in_key="observation", out_key="gru_features")
        head = nn.Linear(hidden_size, 4)
        return TensorDictSequential(gru, _action_parameters(head, head, "gru_features"))

    def _deterministic_action(self, inputs: TensorDictBase) -> Tensor:
        features = inputs["observation"]
        state_shape = (*inputs.batch_size, 1, self.hidden_size)
        if self._hidden is None or self._hidden.shape != state_shape:
            self._hidden = features.new_zeros(state_shape)
        inputs.set("recurrent_state", self._hidden)
        inputs.set("is_init", features.new_zeros((*inputs.batch_size, 1), dtype=torch.bool))
        action = super()._deterministic_action(inputs)
        self._hidden = inputs["next", "recurrent_state"]
        return action

    def reset(self, mask: Tensor | None = None) -> None:
        if mask is None:
            self._hidden = None
        elif self._hidden is not None:
            self._hidden = self._hidden.masked_fill(mask[..., None, None], 0)
