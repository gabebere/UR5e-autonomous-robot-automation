"""Deterministic scalar test fixture, not a UR5e or forklift simulation.

Run: PYTHONPATH=src python3 -m ur5e_portfolio.approach_experiment --output results/approach
"""

import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from .approach import ApproachLimits, approach_speed_cap


def run_trial(scenario, governed, dt=0.01):
    """World x points toward target x=1 m; v>=0; obstacle is stationary.

    Plant tracks delayed velocity commands with bounded acceleration. Sensors
    sample every 20 ms, arrive after 40 ms, and are exact except sample age.
    No noise is injected: the uncertainty allowance is a reserve, not a test
    of robustness to measurement error. The robot cannot reverse or replan.
    """
    if scenario not in {"nominal", "obstacle", "dropout"}:
        raise ValueError("Unknown scenario")
    if not np.isfinite(dt) or abs(dt - 0.01) > 1e-12:
        raise ValueError("This discrete fixture requires dt=0.01 s")
    limits = ApproachLimits()
    x, v = 0.0, 0.0
    last_sample = None
    sensors, commands = deque(), deque()
    applied = 0.0
    rows = []
    for step in range(801):
        t = step * dt
        obstacle = 0.65 if scenario == "obstacle" and t >= 0.6 else 2.0
        # Samples carry acquisition timestamps, never arrival timestamps.
        dropout = scenario == "dropout" and 1.2 <= t < 1.8
        if step % 2 == 0 and not dropout:
            sensors.append((step + 4, t, x, obstacle - x))
        while sensors and sensors[0][0] <= step:
            _, acquired, observed_x, clearance = sensors.popleft()
            last_sample = acquired, observed_x, clearance
        age = None if last_sample is None else t - last_sample[0]
        # Both policies use the same measured position and stale-data interlock;
        # the comparison isolates obstacle-dependent speed governing.
        fresh = age is not None and age <= limits.max_sensor_age
        desired = min(limits.max_speed, max(0.0, 2 * (1 - last_sample[1]))) if fresh else 0.0
        command = min(desired, approach_speed_cap(last_sample[2], age, limits)) if governed and fresh else desired
        commands.append((step + 4, command))
        while commands and commands[0][0] <= step:
            _, applied = commands.popleft()
        rows.append({"time_s": t, "position_m": x, "speed_m_s": v,
                     "command_m_s": command, "applied_m_s": applied,
                     "sensor_age_s": age, "clearance_m": obstacle - x})
        # Exact integration for piecewise constant acceleration with saturation.
        delta = applied - v
        change_time = min(dt, abs(delta) / limits.braking)
        acceleration = float(np.sign(delta)) * limits.braking
        x += v * change_time + 0.5 * acceleration * change_time**2 + applied * (dt - change_time)
        v += acceleration * change_time
    clearances = [r["clearance_m"] for r in rows]
    summary = {"scenario": scenario, "governed": governed,
               "final_error_m": abs(1 - rows[-1]["position_m"]),
               "min_clearance_m": min(clearances),
               "collision": min(clearances) <= 0,
               "reached_target": abs(1 - rows[-1]["position_m"]) <= 0.005,
               "final_speed_m_s": rows[-1]["speed_m_s"]}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    traces = {}
    for scenario in ("nominal", "obstacle", "dropout"):
        for governed in (False, True):
            rows, summary = run_trial(scenario, governed)
            summaries.append(summary)
            traces[scenario, governed] = rows
            path = args.output / (scenario + ("_governed" if governed else "_baseline") + ".csv")
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    def git(*arguments):
        result = subprocess.run(["git", *arguments], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    metadata = {"fixture": "scalar point with bounded acceleration; no MuJoCo",
                "python": platform.python_version(), "numpy": np.__version__,
                "revision": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
                "seed": None, "randomness": "none", "dt_s": 0.01,
                "sensor_period_s": 0.02, "sensor_delay_s": 0.04,
                "actuator_delay_s": 0.04, "duration_s": 8.0,
                "position_gain_per_s": 2.0, "target_m": 1.0,
                "obstacle": {"appears_s": 0.6, "position_m": 0.65},
                "dropout_s": [1.2, 1.8], "success_tolerance_m": 0.005,
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in Path(__file__).parent.glob("*.py")},
                "limits": vars(ApproachLimits()), "trials": summaries}
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
        for column, scenario in enumerate(("nominal", "obstacle", "dropout")):
            for governed in (False, True):
                rows = traces[scenario, governed]
                times = [r["time_s"] for r in rows]
                label = "governed" if governed else "baseline"
                style = "-" if governed else "--"
                for axis, key in ((axes[0, column], "position_m"), (axes[1, column], "speed_m_s")):
                    axis.plot(times, [r[key] for r in rows], style, label=label)
                    axis.grid(alpha=0.25)
            axes[0, column].set_title(scenario)
            axes[0, column].axhline(1, color="gray", linewidth=0.7)
            axes[1, column].set_xlabel("Time (s)")
            if scenario == "obstacle":
                axes[0, column].plot([0.6, 8], [0.65, 0.65], color="red", label="obstacle")
            if scenario == "dropout":
                for axis in axes[:, column]:
                    axis.axvspan(1.2, 1.8, color="gray", alpha=0.2)
            axes[0, column].legend()
        axes[0, 0].set_ylabel("Position (m)")
        axes[1, 0].set_ylabel("Speed (m/s)")
        figure.suptitle("Scalar approach fixture — not a UR5e simulation")
        figure.tight_layout()
        figure.savefig(args.output / "comparison.png", dpi=150)
        plt.close(figure)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
