import numpy as np
import pytest

from ai_racing.rendering.timeline import PlaybackTimeline
from ai_racing.simulation.rollout import Rollout


def test_interpolates_pose_without_turning_through_the_yaw_seam() -> None:
    rollout = Rollout(
        time=np.array([0.0, 1.0, 2.0]),
        position=np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]]),
        speed=np.array([10.0, 20.0, 30.0]),
        progress=np.array([0.0, 100.0, 200.0]),
        cross_track_error=np.array([0.0, 1.0, 0.0]),
        target_speed=np.array([12.0, 22.0, 32.0]),
        lap_length=400.0,
        yaw=np.deg2rad([179.0, -179.0, -175.0]),
        acceleration=np.array([[3.0, -2.0], [5.0, 4.0]]),
    )
    timeline = PlaybackTimeline.from_rollout(
        rollout, fps=2, playback_rate=1, camera_width=100
    )

    np.testing.assert_array_equal(timeline.time, [0, 0.5, 1, 1.5, 2])
    np.testing.assert_array_equal(timeline.position[1], [50, 0])
    np.testing.assert_array_equal(timeline.camera_center[1], [70, 0])
    np.testing.assert_array_equal(timeline.camera_center[-1], rollout.position[-1])
    assert timeline.yaw[1] == pytest.approx(np.pi)
    assert timeline.speed[1] == pytest.approx(15)
    assert timeline.target_speed[1] == pytest.approx(17)
    assert timeline.cross_track_error[1] == pytest.approx(0.5)
    np.testing.assert_array_equal(timeline.acceleration[1], [3, -2])
    np.testing.assert_array_equal(timeline.acceleration[2:], [[5, 4], [5, 4], [5, 4]])
