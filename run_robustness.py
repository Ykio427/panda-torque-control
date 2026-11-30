"""Sweep simulated payload and reference speed with fixed controller gains."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from run_experiment import reference, simulate


LOADS = (0.0, 0.25, 0.5, 0.75)
SPEEDS = (1.0, 2.0, 3.0, 4.0)
METHODS = ("pd_gravity", "computed_torque")


def scaled_reference(sample, speed):
    def scaled(time):
        position, velocity, acceleration = sample(time * speed)
        return position, velocity * speed, acceleration * speed**2
    return scaled


def metrics(run, duration):
    error = run["actual"] - run["target"]
    moving = run["time"] < duration
    if not all(np.isfinite(run[key]).all() for key in ("actual", "target", "torque")):
        raise RuntimeError("Simulation produced nonfinite data")
    return {
        "motion_rmse_rad": float(np.sqrt(np.mean(error[moving]**2))),
        "peak_motion_error_rad": float(np.max(np.abs(error[moving]))),
        "hold_rmse_rad": float(np.sqrt(np.mean(error[~moving]**2))),
        "motion_saturated_cycle_percent": float(
            np.any(run["saturated"][moving], axis=1).mean() * 100),
    }


def plot(results, output):
    names = tuple(results)
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 4 * len(names)),
                             squeeze=False, layout="constrained")
    differences = [data["delta_rmse_rad"] * 1000 for data in results.values()]
    limit = max(0.01, max(np.max(np.abs(grid)) for grid in differences))
    max_sat = max(1.0, max(np.max(data["max_saturation_percent"]) for data in results.values()))
    for index, name in enumerate(names):
        for col, (grid, heading, options) in enumerate((
            (differences[index], "RMSE difference (mrad)", {
                "cmap": "BrBG_r", "norm": TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
            }),
            (results[name]["max_saturation_percent"], "Max saturation across controllers (%)", {
                "cmap": "YlOrRd", "vmin": 0, "vmax": max_sat,
            }),
        )):
            ax = axes[index, col]
            mesh = ax.imshow(grid, origin="lower", aspect="auto", **options)
            ax.set_title(f"{name}: {heading}", fontsize=10)
            ax.set_xticks(range(len(SPEEDS)), [f"{s:g}x" for s in SPEEDS])
            ax.set_yticks(range(len(LOADS)), [f"{load:g}" for load in LOADS])
            ax.set_xlabel("Reference speed")
            ax.set_ylabel("Unmodeled payload (kg)")
            for i, j in np.ndindex(grid.shape):
                rgb = mesh.cmap(mesh.norm(grid[i, j]))[:3]
                luminance = np.dot(rgb, [0.213, 0.715, 0.072])
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center",
                        color="white" if luminance < 0.5 else "#121212", fontsize=9)
            fig.colorbar(mesh, ax=ax, shrink=0.82)
    fig.suptitle("Panda torque control robustness • RMSE difference = computed torque − PD + gravity",
                 fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results_robustness"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, grids, summaries = [], {}, {}
    for name, path in (("Quintic", None), ("cuRobo", args.reference)):
        base_duration, sample = reference(path)
        shape = (len(LOADS), len(SPEEDS))
        delta, max_sat = np.zeros(shape), np.zeros(shape)
        for i, j in np.ndindex(shape):
            load, speed = LOADS[i], SPEEDS[j]
            duration = base_duration / speed
            pair = []
            for method in METHODS:
                run = simulate(args.model, method, "nominal", duration,
                               scaled_reference(sample, speed), payload_override=load)
                score = metrics(run, duration)
                rows.append({"reference": name, "payload_kg": load, "speed_factor": speed,
                             "method": method, **score})
                pair.append(score)
            delta[i, j] = pair[1]["motion_rmse_rad"] - pair[0]["motion_rmse_rad"]
            max_sat[i, j] = max(score["motion_saturated_cycle_percent"] for score in pair)
        grids[name] = {"delta_rmse_rad": delta, "max_saturation_percent": max_sat}
        tolerance = 0.0001
        summaries[name] = {
            "computed_torque_lower_rmse": int((delta < -tolerance).sum()),
            "pd_gravity_lower_rmse": int((delta > tolerance).sum()),
            "within_0_1_mrad": int((np.abs(delta) <= tolerance).sum()),
            "cells_with_saturation": int((max_sat > 0).sum()),
        }
    with (args.output / "sweep_runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"runs": len(rows), "payload_kg": LOADS, "speed_factor": SPEEDS,
               "comparison_tolerance_rad": 0.0001, "references": summaries}
    (args.output / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(grids, args.output / "robustness_heatmaps.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
