"""Generate two simulated sensor recordings for a short drive.

gaze.csv     ~200 Hz eye tracker (own clock, with offset, jitter and dropouts)
vehicle.csv   20 Hz simulator telemetry (fixed 0.05 s tick, like CARLA's
              synchronous mode with fixed_delta_seconds = 0.05)

Both devices log a "sync" marker at the same real moment, the way a lab would
press a shared button or send a trigger pulse at the start of a session.
The data is made up; it only mimics the shape of real recordings.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DURATION_S = 30.0
VEHICLE_HZ = 20
GAZE_HZ = 200
GAZE_CLOCK_OFFSET_S = 3.217  # eye tracker clock started earlier than the sim
SYNC_REAL_TIME_S = 1.0       # real moment both devices log the sync marker

# Scripted moments (real time, seconds)
GLANCE_AWAY = (11.0, 13.6)   # driver looks at the centre console
BRAKE = (12.4, 15.0)         # hard braking for a pedestrian
SHORT_GLANCE = (20.0, 20.8)  # quick mirror check (should NOT be flagged)


def make_vehicle(rng: np.random.Generator) -> pd.DataFrame:
    t = np.arange(0, DURATION_S, 1 / VEHICLE_HZ)
    brake = np.where((t >= BRAKE[0]) & (t < BRAKE[1]), 0.8, 0.0)

    speed = np.empty_like(t)
    v = 50.0  # km/h
    for i in range(len(t)):
        if brake[i] > 0:
            v = max(v - 1.6, 5.0)
        elif v < 50:
            v = min(v + 0.4, 50.0)
        speed[i] = v
    steering = 0.03 * np.sin(t / 3) + rng.normal(0, 0.005, len(t))

    df = pd.DataFrame({
        "sim_time": t.round(3),
        "speed_kmh": speed.round(2),
        "steering": steering.round(4),
        "brake": brake,
        "marker": "",
    })
    df.loc[np.isclose(df.sim_time, SYNC_REAL_TIME_S), "marker"] = "sync"
    return df


def make_gaze(rng: np.random.Generator) -> pd.DataFrame:
    # Real-time sample moments with timing jitter (eye trackers are not perfect clocks)
    real_t = np.arange(0, DURATION_S, 1 / GAZE_HZ)
    real_t = real_t + rng.normal(0, 0.0008, len(real_t))
    real_t.sort()

    # Gaze in normalised scene-camera coords: road ahead is around (0.5, 0.45)
    x = 0.5 + rng.normal(0, 0.03, len(real_t))
    y = 0.45 + rng.normal(0, 0.03, len(real_t))
    for start, end, (gx, gy) in [(*GLANCE_AWAY, (0.55, 0.92)),
                                 (*SHORT_GLANCE, (0.12, 0.30))]:
        m = (real_t >= start) & (real_t < end)
        x[m] = gx + rng.normal(0, 0.02, m.sum())
        y[m] = gy + rng.normal(0, 0.02, m.sum())

    df = pd.DataFrame({
        "device_time": (real_t + GAZE_CLOCK_OFFSET_S).round(5),
        "gaze_x": x.round(4),
        "gaze_y": y.round(4),
        "marker": "",
    })
    sync_idx = int(np.argmin(np.abs(real_t - SYNC_REAL_TIME_S)))
    df.loc[sync_idx, "marker"] = "sync"

    # Dropouts: blinks and lost tracking (rows simply missing from the file)
    keep = np.ones(len(df), dtype=bool)
    for start in rng.uniform(2, DURATION_S - 1, 12):
        keep &= ~((real_t >= start) & (real_t < start + rng.uniform(0.08, 0.3)))
    keep[sync_idx] = True
    return df[keep].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data", help="output folder")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    make_vehicle(rng).to_csv(out / "vehicle.csv", index=False)
    make_gaze(rng).to_csv(out / "gaze.csv", index=False)
    print(f"Wrote {out / 'vehicle.csv'} and {out / 'gaze.csv'}")


if __name__ == "__main__":
    main()
