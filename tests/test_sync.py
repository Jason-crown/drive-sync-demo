import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync import align, clock_offset, nearest_index, off_road_glances, risky_events  # noqa: E402
import simulate  # noqa: E402


def test_nearest_index_picks_closest_neighbour():
    times = [0.0, 0.005, 0.010, 0.015]
    assert nearest_index(times, 0.0072, tolerance=0.01) == 1
    assert nearest_index(times, 0.0081, tolerance=0.01) == 2


def test_nearest_index_respects_tolerance_and_edges():
    times = [1.0, 2.0]
    assert nearest_index(times, 1.5, tolerance=0.1) is None   # gap
    assert nearest_index(times, 0.99, tolerance=0.1) == 0     # before first
    assert nearest_index(times, 2.05, tolerance=0.1) == 1     # after last
    assert nearest_index([], 1.0, tolerance=0.1) is None


def test_clock_offset_needs_exactly_one_marker():
    g = pd.DataFrame({"device_time": [5.0, 6.0], "marker": ["sync", ""]})
    v = pd.DataFrame({"sim_time": [1.0, 2.0], "marker": ["sync", ""]})
    assert clock_offset(g, v) == pytest.approx(4.0)
    v.loc[1, "marker"] = "sync"
    with pytest.raises(ValueError):
        clock_offset(g, v)


def test_short_gap_does_not_split_a_glance():
    df = pd.DataFrame({
        "sim_time": np.round(np.arange(0, 1.0, 0.05), 2),
        "gaze_state": ["off_road"] * 8 + ["unknown"] * 3 + ["off_road"] * 6 + ["on_road"] * 3,
    })
    assert off_road_glances(df) == [(0.0, 0.8)]


def test_end_to_end_flags_only_the_long_glance_during_braking():
    rng = np.random.default_rng(7)
    vehicle = simulate.make_vehicle(rng)
    gaze = simulate.make_gaze(rng)

    aligned = align(gaze, vehicle)
    assert clock_offset(gaze, vehicle) == pytest.approx(simulate.GAZE_CLOCK_OFFSET_S, abs=0.005)
    assert aligned.gaze_state.ne("unknown").mean() > 0.9

    events = risky_events(aligned)
    assert len(events) == 1  # the 0.8 s mirror check is not flagged
    e = events.iloc[0]
    assert e.start_s == pytest.approx(simulate.GLANCE_AWAY[0], abs=0.1)
    assert e.end_s == pytest.approx(simulate.GLANCE_AWAY[1], abs=0.1)
