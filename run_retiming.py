"""Compare uniform and saturation-informed time schedules for one fixed path."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

from run_experiment import reference, simulate
from run_robustness import metrics, scaled_reference


METHOD = "computed_torque"
PAYLOAD_KG = 0.75
MAX_SATURATION_PERCENT = 1.0


def local_schedule(sample, base_duration, baseline):
    phase = np.linspace(0.0, 1.0, 501)
    saturation = np.any(baseline["saturated"], axis=1)
    indicator = np.interp(phase * base_duration / 4.0, baseline["time"], saturation)
    density = gaussian_filter1d(indicator, sigma=18)
    profile = cumulative_trapezoid(density, phase, initial=0)

    def schedule(gain):
        time_map = CubicSpline(phase, (phase + gain * profile) * base_duration / 4)
        duration = float(time_map(1))
        if np.min(time_map(np.linspace(0, 1, 2001), 1)) <= 0:
            raise ValueError("Local time map must be strictly increasing")

        def evaluate(time):
            if time >= duration:
                return sample(base_duration)[0], np.zeros(7), np.zeros(7)
            s = brentq(lambda x: float(time_map(x)) - time, 0, 1)
            slope, curvature = float(time_map(s, 1)), float(time_map(s, 2))
            pos, vel, acc = sample(s * base_duration)
            scale = base_duration / slope
            return pos, vel * scale, acc * scale**2 - vel * base_duration * curvature / slope**3

        return duration, evaluate

    return schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results_retiming"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base_duration, sample = reference(args.reference)
    rows = []

    def evaluate(family, setting, duration, sampler):
        run = simulate(args.model, METHOD, "nominal", duration, sampler, payload_override=PAYLOAD_KG)
        rows.append({"family": family, "setting": setting, "reference_duration_s": duration,
                     **metrics(run, duration)})
        return run

    baseline = evaluate("uniform", 4, base_duration / 4, scaled_reference(sample, 4))
    for speed in np.arange(3.75, 0.75, -0.25):
        evaluate("uniform", float(speed), base_duration / speed, scaled_reference(sample, speed))
    local = local_schedule(sample, base_duration, baseline)
    for gain in (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4):
        evaluate("local", gain, *local(gain))

    def best(family):
        candidates = [row for row in rows if row["family"] == family and
                      row["motion_saturated_cycle_percent"] <= MAX_SATURATION_PERCENT]
        return min(candidates, key=lambda row: row["reference_duration_s"], default=None)

    with (args.output / "retiming_runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"payload_kg": PAYLOAD_KG, "saturation_target_percent": MAX_SATURATION_PERCENT,
               "runs": len(rows), "baseline": rows[0], "fastest_uniform": best("uniform"),
               "fastest_local": best("local")}
    text = json.dumps(summary, indent=2)
    (args.output / "retiming_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
