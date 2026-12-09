from pathlib import Path

import numpy as np

from ai_racing.planning.track_phases import TRACK_PHASES, TrackPhases, _turn_directions, build_track_phases
from ai_racing.tracks import oval


def test_turns_join_across_short_curved_dips_including_the_lap_origin() -> None:
    curve = -0.01
    dip = -0.0008
    curvature = np.array([dip, curve, curve, dip, curve, curve, 0, curve, dip, dip, dip, curve, dip, -curve, curve])

    direction = _turn_directions(curvature, shoulder=0.0015, max_gap_samples=2)

    np.testing.assert_array_equal(direction, [-1, -1, -1, -1, -1, -1, 0, -1, 0, 0, 0, -1, 0, 1, -1])


def test_saved_track_phases_include_periodic_braking_and_turn_phases(tmp_path: Path) -> None:
    track = oval(semi_major=80, semi_minor=25)
    length = track.lap_length.item()
    station = np.linspace(0, length, 400, endpoint=False)
    braking = (station < 15) | (station > length - 15) | ((station >= 90) & (station < 170))
    acceleration = np.where(braking, -5.0, 1.0)
    plan = tmp_path / "racing_line.csv"
    np.savetxt(plan, np.column_stack((station, acceleration)), delimiter=",", header="track_station_m,ax_mps2", comments="")

    phases = build_track_phases(track, plan, max_braking_lead_m=10)
    path = tmp_path / TRACK_PHASES
    phases.save(path)
    restored = TrackPhases.load(path)
    np.testing.assert_array_equal(restored.edges, phases.edges)
    np.testing.assert_array_equal(restored.phase_ids, phases.phase_ids)
    np.testing.assert_array_equal(restored.braking, phases.braking)
    np.testing.assert_array_equal(restored.planned_braking, phases.planned_braking)
    assert set(restored.phase_ids) == {0, 1, 2, 3}
    assert restored.edges[0] == 0 and restored.edges[-1] == length
    assert restored.braking[0] and restored.braking[-1]
    assert restored.planned_braking is not None
    starts = restored.planned_braking_starts
    ends = restored.edges[:-1][~restored.planned_braking & np.roll(restored.planned_braking, 1)]
    planned_lengths = (ends[np.searchsorted(ends, starts) % len(ends)] - starts) % length
    extended_starts = restored.edges[:-1][restored.braking & ~np.roll(restored.braking, 1)]
    extended_ends = restored.edges[:-1][~restored.braking & np.roll(restored.braking, 1)]
    np.testing.assert_allclose(starts - extended_starts, np.minimum(planned_lengths * 0.2, 10))
    np.testing.assert_array_equal(extended_ends, ends)


def test_legacy_phases_use_braking_as_the_planned_zone(tmp_path: Path) -> None:
    path = tmp_path / TRACK_PHASES
    path.write_text("start_station_m,end_station_m,phase,braking\n0,10,straight,0\n10,20,corner_entry,1\n", encoding="utf-8")

    phases = TrackPhases.load(path)

    np.testing.assert_array_equal(phases.planned_braking_starts, [10])
