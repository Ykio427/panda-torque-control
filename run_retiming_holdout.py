"""Evaluate frozen retiming schedules on held-out payloads and a second path."""

import argparse
import csv
import json
from pathlib import Path

from run_experiment import reference, simulate
from run_retiming import METHOD, MAX_SATURATION_PERCENT, PAYLOAD_KG, local_schedule
from run_robustness import metrics, scaled_reference


HOLDOUT_LOADS_KG = (0.15, 0.4, 0.65, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--selection", type=Path,
                        default=Path("results_retiming/retiming_summary.json"))
    parser.add_argument("--output", type=Path, default=Path("results_retiming_holdout"))
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    uniform_speed = selection["fastest_uniform"]["setting"]
    local_gain = selection["fastest_local"]["setting"]
    base_duration, calibration_path = reference(args.reference)
    calibration = simulate(
        args.model, METHOD, "nominal", base_duration / 4,
        scaled_reference(calibration_path, 4), payload_override=PAYLOAD_KG,
    )

    rows = []
    for name, path in (("curobo", args.reference), ("quintic", None)):
        duration, sample = reference(path)
        # Transfer the calibration profile by path phase, with no new fitting.
        schedules = {
            "uniform": (duration / uniform_speed, scaled_reference(sample, uniform_speed)),
            "local": local_schedule(sample, duration, calibration)(local_gain),
        }
        for payload in HOLDOUT_LOADS_KG:
            for method, (run_duration, schedule) in schedules.items():
                run = simulate(args.model, METHOD, "nominal", run_duration, schedule,
                               payload_override=payload)
                score = metrics(run, run_duration)
                rows.append({
                    "reference": name,
                    "payload_kg": payload,
                    "schedule": method,
                    "reference_duration_s": run_duration,
                    **score,
                    "within_saturation_target":
                        score["motion_saturated_cycle_percent"] <= MAX_SATURATION_PERCENT,
                })

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "uniform_speed": uniform_speed, "local_gain": local_gain,
        "calibration_payload_kg": PAYLOAD_KG,
        "holdout_payloads_kg": HOLDOUT_LOADS_KG,
        "saturation_target_percent": MAX_SATURATION_PERCENT,
        "runs": len(rows),
    }
    for method in ("uniform", "local"):
        subset = [row for row in rows if row["schedule"] == method]
        summary[method] = {
            "passed": sum(row["within_saturation_target"] for row in subset),
            "total": len(subset),
            "failed": [{"reference": row["reference"], "payload_kg": row["payload_kg"],
                        "saturation_percent": row["motion_saturated_cycle_percent"]}
                       for row in subset if not row["within_saturation_target"]],
        }
    text = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
