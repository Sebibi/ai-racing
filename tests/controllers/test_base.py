import unittest
from pathlib import Path

import torch
from tensordict import TensorDict, TensorDictBase

from ai_racing.controllers import Controller


class StatelessController(Controller):
    def step(self, observation: TensorDictBase) -> torch.Tensor:
        return torch.zeros_like(observation["velocity"])

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> None:
        raise NotImplementedError


class ControllerTests(unittest.TestCase):
    def test_base_class_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            Controller()

    def test_stateless_controller_accepts_a_batch_and_reset_mask(self) -> None:
        controller = StatelessController()
        observation = TensorDict(
            {"velocity": torch.ones(3, 2)},
            batch_size=[3],
            device="cpu",
        )

        controller.reset()
        controller.reset(torch.tensor([True, False, True]))
        action = controller.step(observation)

        self.assertEqual(action.shape, (3, 2))
        self.assertEqual(action.device, observation.device)
