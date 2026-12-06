# drive-sync-demo

A small Python tool that lines up **eye-tracker gaze data** with **driving-simulator telemetry** on one timeline, then flags moments when the driver's eyes were off the road for 2 seconds or more while braking.

I built it in a weekend to learn what multi-sensor driving data is like to work with: two devices, two clocks, two sample rates, and gaps in the data. **All data is simulated.** No real participants or recordings are involved.

![Timeline of speed, braking and gaze state](timeline.png)

## The problem

| Stream | Rate | Clock | Messiness |
| --- | --- | --- | --- |
| Eye tracker (`gaze.csv`) | ~200 Hz | its own device clock, started 3.2 s before the simulator | timing jitter, blinks and tracking dropouts |
| Simulator (`vehicle.csv`) | 20 Hz | fixed 0.05 s tick (as in CARLA's synchronous mode) | none |

You can't just join the two files on time: the clocks disagree, and the timestamps never match exactly.

## Approach

1. **Shared clock.** Both devices log a `sync` marker at the same real moment (like a trigger pulse at the start of a session). The difference between the two marker timestamps is the clock offset, which is then subtracted from every gaze timestamp.
2. **Nearest-sample matching.** For each 20 Hz vehicle tick, a binary search (`bisect`) finds the closest gaze sample in O(log n). The match is only kept if it's within **10 ms** (two gaze samples). Beyond that, the tick is marked `unknown` rather than borrowing a stale value.
3. **Gaze state.** Each matched sample is classed `on_road` or `off_road` by checking whether it falls in a rough "road ahead" box in scene-camera coordinates.
4. **Glances and events.** Consecutive off-road ticks are merged into glances. A gap shorter than 0.35 s (such as a blink) doesn't end a glance. A glance is flagged if it lasts at least 2 s **and** overlaps braking.

Result on the sample drive: 92% of ticks matched, worst match error about 6 ms, and the one long glance during braking (11.0–13.6 s) is flagged. A 0.8 s mirror check at 20 s is correctly ignored.

## Design choices

- **Downsample gaze to the vehicle rate, not the other way round.** Speed and steering change slowly, so 20 Hz is enough to answer "where was the driver looking at this tick?" Upsampling the vehicle would invent data.
- **Nearest match instead of interpolation.** Interpolating gaze between two samples can produce a point *between* the road and the console that the driver never looked at. For a "where were the eyes" question, a real sample is safer.
- **Tolerance plus `unknown`.** Being honest about gaps matters more than a complete-looking table. Real analyses would report how much data was missing per participant.
- **Hand-written `bisect` matching.** `pandas.merge_asof(direction="nearest", tolerance=...)` does the same job. I wrote it out to show the logic, and it would be the first thing I'd swap in for very large recordings.

## Limitations and next steps

- One sync marker assumes the clocks don't drift. For long sessions I'd log a marker at the start and end (or periodically) and fit a linear correction.
- The road box is fixed. Real gaze-on-road detection would map gaze into the scene using the eye tracker's world camera, or use areas of interest that move with the scene.
- Next: read a real recording format (for example an eye tracker's CSV export), and pull telemetry from a CARLA client using `world.tick()` in synchronous mode.

## Run it

```bash
pip install -r requirements.txt
python simulate.py   # writes data/gaze.csv and data/vehicle.csv
python sync.py       # aligns them, writes data/aligned.csv, prints flagged events
python plot.py       # saves timeline.png
python -m pytest -q  # 5 tests
```
