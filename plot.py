"""Plot speed, braking and gaze state on one timeline (reads data/aligned.csv)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sync import risky_events

COLORS = {"on_road": "#3a7d44", "off_road": "#c8553d", "unknown": "#b8b8b8"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="timeline.png")
    args = parser.parse_args()

    df = pd.read_csv(Path(args.data) / "aligned.csv")
    events = risky_events(df)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(df.sim_time, df.speed_kmh, color="#2b4c7e", label="Speed (km/h)")
    ax1.fill_between(df.sim_time, 0, df.brake * 60, color="#e9b44c", alpha=0.35,
                     step="mid", label="Brake pressed")
    for _, e in events.iterrows():
        ax1.axvspan(e.start_s, e.end_s, color=COLORS["off_road"], alpha=0.15)
        ax1.text(e.start_s - 0.3, 30, f"eyes off road {e.duration_s:.1f} s\nwhile braking",
                 fontsize=9, color=COLORS["off_road"], va="center", ha="right")
    ax1.set_ylabel("km/h")
    ax1.set_ylim(0, 60)
    ax1.legend(loc="lower right", frameon=False)
    ax1.set_title("Simulated drive: gaze aligned to vehicle telemetry")

    dt = df.sim_time.diff().median()
    for state, color in COLORS.items():
        t = df.sim_time[df.gaze_state == state]
        ax2.bar(t, 1, width=dt, color=color, label=state.replace("_", " "), align="center")
    ax2.set_yticks([])
    ax2.set_xlabel("Simulator time (s)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=3, frameon=False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
