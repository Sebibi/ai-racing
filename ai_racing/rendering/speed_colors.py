"""Shared speed normalization for a replay's car, reference line, and legend."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SpeedScale:
    minimum: float
    maximum: float

    @classmethod
    def from_speeds(cls, actual: NDArray, reference: NDArray) -> "SpeedScale":
        minimum = float(min(actual.min(), reference.min()))
        maximum = float(max(actual.max(), reference.max()))
        if maximum - minimum < 1.0:
            # Use a wider range for near-constant speeds to keep the colors steady.
            minimum, maximum = 0.0, max(maximum, 1.0)
        return cls(minimum, maximum)

    def indices(self, speeds: NDArray, color_count: int) -> NDArray[np.intp]:
        fraction = np.clip((speeds - self.minimum) / (self.maximum - self.minimum), 0, 1)
        return np.rint(fraction * (color_count - 1)).astype(np.intp)
