"""Sample a recorded rollout at video frame times."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ai_racing.simulation.rollout import Rollout

DEFAULT_CAMERA_WIDTH_M = 140.0


def frame_times(start: float, end: float, *, fps: int, playback_rate: float) -> NDArray:
    return np.append(np.arange(start, end, playback_rate / fps), end)


@dataclass(frozen=True)
class PlaybackTimeline:
    time: NDArray
    position: NDArray
    yaw: NDArray
    speed: NDArray
    target_speed: NDArray
    acceleration: NDArray
    cross_track_error: NDArray
    camera_center: NDArray

    @classmethod
    def from_rollout(
        cls, rollout: "Rollout", *, fps: int, playback_rate: float, camera_width: float
    ) -> "PlaybackTimeline":
        frames = frame_times(rollout.time[0], rollout.time[-1], fps=fps, playback_rate=playback_rate)
        return cls.at_times(rollout, frames, camera_width=camera_width)

    @classmethod
    def at_times(cls, rollout: "Rollout", frames: NDArray, *, camera_width: float) -> "PlaybackTimeline":
        """Interpolate pose and speed, and hold acceleration within each interval."""
        time = rollout.time
        position = np.column_stack([np.interp(frames, time, axis) for axis in rollout.position.T])
        # Lead into the path while keeping the car within the close-up.
        ahead = frames + 0.5
        ahead_position = np.column_stack([np.interp(ahead, time, axis) for axis in rollout.position.T])
        lead = ahead_position - position
        max_lead = 0.2 * camera_width
        lead_scale = max_lead / np.maximum(np.linalg.norm(lead, axis=-1), max_lead)
        interval = np.searchsorted(time[1:-1], frames, side="right")
        return cls(
            time=frames,
            position=position,
            yaw=np.interp(frames, time, np.unwrap(rollout.yaw)),
            speed=np.interp(frames, time, rollout.speed),
            target_speed=np.interp(frames, time, rollout.target_speeds),
            acceleration=rollout.acceleration[interval],
            cross_track_error=np.interp(frames, time, rollout.cross_track_error),
            camera_center=position + lead_scale[:, None] * lead,
        )
