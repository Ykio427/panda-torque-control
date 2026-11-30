"""Compare three Panda joint torque controllers in a MuJoCo physics loop."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline


JOINT_COLUMNS = [f"panda_joint{i}" for i in range(1, 8)]
HOME = np.array([0, -0.65, 0, -2.0, 0, 1.55, 0.7])
DELTA = np.array([0.38, -0.24, 0.32, -0.25, -0.27, 0.33, 0.3])
TORQUE_LIMIT = np.array([35, 35, 30, 30, 12, 12, 8], dtype=float)
KP = np.array([95, 95, 75, 75, 35, 25, 18], dtype=float)
KD = np.array([18, 18, 14, 14, 6, 5, 4], dtype=float)
METHODS = ("pd", "pd_gravity", "computed_torque")
SCENARIOS = {
    "nominal": (0.0, 0.0),
    "payload": (0.5, 0.0),
    "push": (0.0, 15.0),
    "payload_push": (0.5, 15.0),
}
PUSH_START, PUSH_END = 1.15, 1.35
RECOVERY_LIMIT = 0.015
RECOVERY_DWELL = 0.2


def reference(csv_path):
    if csv_path is None:
        duration = 2.5

        def sample(time):
            u = np.clip(time / duration, 0, 1)
            return (HOME + DELTA * (10*u**3 - 15*u**4 + 6*u**5),
                    DELTA * (30*u**2 - 60*u**3 + 30*u**4) / duration,
                    DELTA * (60*u - 180*u**2 + 120*u**3) / duration**2)

        return duration, sample

    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    values = np.array([[float(row["time_s"]), *[float(row[j]) for j in JOINT_COLUMNS]]
                       for row in rows])
    if (len(values) < 4 or not np.isfinite(values).all() or
            np.any(np.diff(values[:, 0]) <= 0)):
        raise ValueError("Expected at least four finite reference rows with increasing times")
    times = 2.5 * (values[:, 0] - values[0, 0]) / (values[-1, 0] - values[0, 0])
    spline = CubicSpline(times, values[:, 1:], bc_type="clamped")

    def sample(time):
        time = min(time, times[-1])
        return (spline(time), spline(time, 1),
                spline(time, 2) if time < times[-1] else np.zeros(7))

    return times[-1], sample


def load_model(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = 0.002
    joints = [model.joint(f"joint{i}") for i in range(1, 8)]
    qadr = np.array([int(j.qposadr[0]) for j in joints])
    vadr = np.array([int(j.dofadr[0]) for j in joints])
    arm_ids = {j.id for j in joints}
    for index in range(model.nu):
        if (model.actuator_trntype[index] == mujoco.mjtTrn.mjTRN_JOINT and
                model.actuator_trnid[index, 0] in arm_ids):
            # Disable the stock position servo before applying joint torques.
            model.actuator_gainprm[index, :] = 0
            model.actuator_biasprm[index, :] = 0
    return model, qadr, vadr


def simulate(path, method, scenario, duration, sample, *, payload_override=None):
    model, qadr, vadr = load_model(path)
    nominal, _, _ = load_model(path)
    data, observer = mujoco.MjData(model), mujoco.MjData(nominal)
    hand = model.body("hand").id
    payload, push = SCENARIOS[scenario]
    if payload_override is not None:
        payload = payload_override
    if payload:
        # Extra mass at the hand COM, with a small spherical inertia.
        model.body_mass[hand] += payload
        model.body_inertia[hand] += 0.4 * payload * 0.04**2
        mujoco.mj_setConst(model, data)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[qadr] = sample(0)[0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    observer.qpos[:] = data.qpos
    mujoco.mj_forward(nominal, observer)
    mass = np.empty((nominal.nv, nominal.nv))
    mujoco.mj_fullM(nominal, observer, mass)
    nominal_diag = np.diag(mass)[vadr].copy()

    times, target, actual, torques, saturated, poses = [], [], [], [], [], []
    while data.time < duration + 1.25:
        time = float(data.time)
        q, dq = data.qpos[qadr], data.qvel[vadr]
        qref, dqref, ddqref = sample(time)
        error, velocity_error = qref - q, dqref - dq
        effort = KP * error + KD * velocity_error
        if method != "pd":
            observer.qpos[:] = data.qpos
            observer.qvel[:] = data.qvel if method == "computed_torque" else 0
            mujoco.mj_forward(nominal, observer)
            bias = observer.qfrc_bias[vadr].copy()
            if method == "computed_torque":
                mujoco.mj_fullM(nominal, observer, mass)
                acceleration = ddqref + effort / nominal_diag
                effort = mass[np.ix_(vadr, vadr)] @ acceleration
            effort += bias
        clipped = np.clip(effort, -TORQUE_LIMIT, TORQUE_LIMIT)
        times.append(time)
        target.append(qref)
        actual.append(q.copy())
        torques.append(clipped)
        saturated.append(np.abs(effort) > TORQUE_LIMIT)
        poses.append(data.qpos.copy())
        data.qfrc_applied[vadr] = clipped
        data.xfrc_applied[hand, :] = 0
        if PUSH_START <= time < PUSH_END:
            data.xfrc_applied[hand, 1] = push
        mujoco.mj_step(model, data)

    arrays = [np.asarray(a) for a in (times, target, actual, torques, saturated, poses)]
    return dict(zip(("time", "target", "actual", "torque", "saturated", "qpos"), arrays))


def summarize(run, scenario):
    error = run["actual"] - run["target"]
    recovery = None
    if SCENARIOS[scenario][1]:
        after = np.flatnonzero(run["time"] >= PUSH_END)
        dwell = round(RECOVERY_DWELL / (run["time"][1] - run["time"][0]))
        good = np.max(np.abs(error), axis=1) <= RECOVERY_LIMIT
        for index in after:
            if index + dwell <= len(good) and np.all(good[index:index + dwell]):
                recovery = float(run["time"][index] - PUSH_END)
                break
    return {
        "joint_rmse_rad": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "overall_rmse_rad": float(np.sqrt(np.mean(error**2))),
        "peak_error_rad": float(np.max(np.abs(error))),
        "recovery_s": recovery,
        "saturated_cycle_percent": float(100 * np.any(run["saturated"], axis=1).mean()),
        "peak_torque_nm": np.max(np.abs(run["torque"]), axis=0).tolist(),
    }


def plot_runs(runs, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    colors = {"pd": "#566fa6", "pd_gravity": "#ca7845", "computed_torque": "#008879"}
    for ax, scenario in zip(axes.flat, SCENARIOS):
        for method in METHODS:
            run = runs[scenario, method]
            err = np.max(np.abs(run["target"] - run["actual"]), axis=1)
            ax.plot(run["time"], np.rad2deg(err), label=method.replace("_", " "),
                    color=colors[method], linewidth=1.6)
        if SCENARIOS[scenario][1]:
            ax.axvspan(PUSH_START, PUSH_END, alpha=0.15, color="red")
        ax.set_title(scenario.replace("_", " ").title())
        ax.set_ylabel("Max joint error (deg)")
        ax.set_xlabel("Simulated time (s)")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    duration, sample = reference(args.reference)
    runs, summaries = {}, []
    for scenario in SCENARIOS:
        for method in METHODS:
            run = simulate(args.model, method, scenario, duration, sample)
            summary = summarize(run, scenario)
            runs[scenario, method] = run
            summaries.append({"scenario": scenario, "method": method, **summary})
            columns = ["time_s", *[f"{prefix}_{name}" for prefix in
                       ("target", "actual", "torque", "saturated") for name in JOINT_COLUMNS]]
            np.savetxt(args.output / f"{scenario}_{method}.csv", np.column_stack((
                run["time"], run["target"], run["actual"], run["torque"], run["saturated"])),
                delimiter=",", header=",".join(columns), comments="")
            print(f"{scenario:13} {method:16} RMSE={summary['overall_rmse_rad']:.5f} rad")
    plot_runs(runs, args.output / "tracking_errors.png")
    replay = runs["push", "computed_torque"]
    np.savez_compressed(
        args.output / "replay.npz", time=replay["time"],
        pd_gravity=runs["push", "pd_gravity"]["qpos"],
        computed_torque=replay["qpos"],
        pd_gravity_error=np.max(np.abs(runs["push", "pd_gravity"]["actual"] -
                                       runs["push", "pd_gravity"]["target"]), axis=1),
        computed_torque_error=np.max(np.abs(replay["actual"] - replay["target"]), axis=1),
    )
    metadata = {"mujoco": mujoco.__version__, "timestep_s": 0.002,
                "reference": "resampled_csv" if args.reference else "quintic",
                "torque_limits_nm": TORQUE_LIMIT.tolist(), "kp": KP.tolist(), "kd": KD.tolist(),
                "scenarios_payload_kg_push_n": SCENARIOS, "runs": summaries}
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
