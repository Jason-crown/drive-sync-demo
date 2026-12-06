"""Align eye-tracker gaze with simulator telemetry and flag risky glances.

Steps
1. Put both streams on one clock using the shared "sync" marker.
2. For every vehicle tick, find the nearest gaze sample (binary search),
   but only accept it if it is within a tolerance; otherwise it is a gap.
3. Classify each tick as eyes on road / off road / unknown (gap).
4. Find off-road glances of at least MIN_GLANCE_S that overlap braking.
"""

import argparse
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE_S = 0.010   # 2 gaze samples at 200 Hz; beyond that we call it a gap
MIN_GLANCE_S = 2.0
# Rough "road ahead" box in normalised scene-camera coordinates
ROAD_BOX = {"x": (0.30, 0.70), "y": (0.25, 0.65)}


def clock_offset(gaze: pd.DataFrame, vehicle: pd.DataFrame) -> float:
    """Seconds to subtract from gaze device_time to get simulator time."""
    g = gaze.loc[gaze.marker == "sync", "device_time"]
    v = vehicle.loc[vehicle.marker == "sync", "sim_time"]
    if len(g) != 1 or len(v) != 1:
        raise ValueError("expected exactly one sync marker in each file")
    return float(g.iloc[0] - v.iloc[0])


def nearest_index(sorted_times: list[float], t: float, tolerance: float) -> int | None:
    """Index of the sample closest to t, or None if nothing is within tolerance."""
    i = bisect_left(sorted_times, t)
    best = None
    for j in (i - 1, i):  # the closest is either just before or just after t
        if 0 <= j < len(sorted_times):
            if best is None or abs(sorted_times[j] - t) < abs(sorted_times[best] - t):
                best = j
    if best is None or abs(sorted_times[best] - t) > tolerance:
        return None
    return best


def align(gaze: pd.DataFrame, vehicle: pd.DataFrame,
          tolerance: float = TOLERANCE_S) -> pd.DataFrame:
    offset = clock_offset(gaze, vehicle)
    gaze = gaze.sort_values("device_time")
    g_times = (gaze.device_time - offset).tolist()

    rows = []
    for t in vehicle.sim_time:
        j = nearest_index(g_times, t, tolerance)
        if j is None:
            rows.append((np.nan, np.nan, np.nan))
        else:
            rows.append((gaze.gaze_x.iloc[j], gaze.gaze_y.iloc[j], g_times[j] - t))

    out = vehicle.drop(columns="marker").copy()
    out[["gaze_x", "gaze_y", "match_error_s"]] = rows
    out["gaze_state"] = [classify(x, y) for x, y in zip(out.gaze_x, out.gaze_y)]
    return out


def classify(x: float, y: float) -> str:
    if np.isnan(x):
        return "unknown"
    on_road = (ROAD_BOX["x"][0] <= x <= ROAD_BOX["x"][1]
               and ROAD_BOX["y"][0] <= y <= ROAD_BOX["y"][1])
    return "on_road" if on_road else "off_road"


def off_road_glances(aligned: pd.DataFrame, max_gap_s: float = 0.35) -> list[tuple[float, float]]:
    """Merge consecutive off-road ticks into glances.

    Short "unknown" gaps (a blink or lost frame) inside a glance don't end it,
    because the eyes probably didn't come back to the road in 0.3 s.
    """
    glances, start, last_off = [], None, None
    for t, state in zip(aligned.sim_time, aligned.gaze_state):
        if state == "off_road":
            if start is None:
                start = t
            last_off = t
        elif state == "on_road" or (last_off is not None and t - last_off > max_gap_s):
            if start is not None:
                glances.append((start, last_off))
            start, last_off = None, None
    if start is not None:
        glances.append((start, last_off))
    return glances


def risky_events(aligned: pd.DataFrame, min_glance_s: float = MIN_GLANCE_S) -> pd.DataFrame:
    braking = aligned.loc[aligned.brake > 0, "sim_time"]
    events = []
    for start, end in off_road_glances(aligned):
        dur = end - start
        overlaps = ((braking >= start) & (braking <= end)).any()
        if dur >= min_glance_s and overlaps:
            events.append({"start_s": round(start, 2), "end_s": round(end, 2),
                           "duration_s": round(dur, 2)})
    return pd.DataFrame(events, columns=["start_s", "end_s", "duration_s"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    data = Path(args.data)

    gaze = pd.read_csv(data / "gaze.csv", keep_default_na=False)
    vehicle = pd.read_csv(data / "vehicle.csv", keep_default_na=False)
    aligned = align(gaze, vehicle)
    aligned.to_csv(data / "aligned.csv", index=False)

    matched = aligned.gaze_state.ne("unknown")
    print(f"Clock offset (gaze - sim): {clock_offset(gaze, vehicle):.3f} s")
    print(f"Vehicle ticks matched to gaze: {matched.mean():.1%}")
    print(f"Worst match error: {aligned.match_error_s.abs().max() * 1000:.2f} ms")
    events = risky_events(aligned)
    print(f"\nOff-road glances >= {MIN_GLANCE_S:.0f} s during braking:")
    print(events.to_string(index=False) if len(events) else "  none")


if __name__ == "__main__":
    main()
