"""Measured joint tracking with the Menagerie UR5e's existing position servos.

Headless: python -m ur5e_portfolio.joint_tracking --output results/joint_tracking
macOS viewer: mjpython -m ur5e_portfolio.joint_tracking --viewer --output results/joint_tracking_viewer
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np

from .simulation import ARM_JOINTS, ArmMapping
from .trajectory import quintic_joint_trajectory


DEFAULT_SCENE = Path("vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml")


def run_tracking(scene=DEFAULT_SCENE, viewer=False, timestep=None):
    """One 5 s trial: 1 s home hold, 3 s motion, 1 s goal hold.

    Feedback belongs to upstream actuators: tau=Kp*(q_ref-q)-Kd*qdot,
    clipped to upstream force limits. No custom torque controller, feedforward,
    gripper, collision planner, or sensor noise/delay is introduced here.
    Every physics step is also one command/update step. Logs describe states
    at t and the command applied over [t,t+dt); final state gets no extra step.
    """
    model = mujoco.MjModel.from_xml_path(str(scene))
    if timestep is not None:
        if not np.isfinite(timestep) or timestep <= 0:
            raise ValueError("Timestep must be finite and positive")
        model.opt.timestep = timestep
    dt = model.opt.timestep
    steps = round(5.0 / dt)
    if not np.isclose(steps * dt, 5.0, atol=1e-12, rtol=0):
        raise ValueError("Timestep must divide the 5 s trial exactly")
    arm = ArmMapping.from_model(model)
    data = mujoco.MjData(model)
    arm.reset_home(model, data)
    start = data.qpos[arm.qpos].copy()
    goal = arm.validate_reference(model, start + [0.25, 0.10, -0.15, 0.10, 0.15, -0.10])
    times = np.arange(steps + 1) * dt
    reference, velocity, acceleration = quintic_joint_trajectory(start, goal, 3.0, times - 1.0)
    # Project-chosen reference limits, not manufacturer specifications.
    if np.max(np.abs(velocity)) > 0.3 or np.max(np.abs(acceleration)) > 0.5:
        raise ValueError("Reference exceeds this experiment's speed/acceleration bounds")
    records = []
    ui = None
    try:
        if viewer:
            from mujoco import viewer as mj_viewer
            ui = mj_viewer.launch_passive(model, data)
            ui.cam.distance = 2.0
            ui.cam.lookat[:] = [0.0, 0.0, 0.4]
        for index, t in enumerate(times):
            wall_start = time.monotonic()
            if ui is not None and not ui.is_running():
                raise RuntimeError("Viewer closed before trial completed; rerun to obtain a full trial")
            data.ctrl[arm.actuators] = reference[index]
            # Refresh kinematics/forces so logged forces and contacts match time t.
            mujoco.mj_forward(model, data)
            if not all(np.all(np.isfinite(a)) for a in (data.qpos, data.qvel, data.qacc, data.actuator_force)):
                raise RuntimeError("Nonfinite simulation state")
            if not np.isclose(data.time, t, atol=1e-10, rtol=0):
                raise RuntimeError("Simulation time diverged from requested step sequence")
            records.append((data.qpos[arm.qpos].copy(), data.qvel[arm.dofs].copy(),
                            data.actuator_force[arm.actuators].copy(),
                            data.site("attachment_site").xpos.copy(), data.ncon))
            if ui is not None:
                ui.sync()
            if index < steps:
                mujoco.mj_step(model, data)
            if ui is not None:
                time.sleep(max(0, dt - (time.monotonic() - wall_start)))
    finally:
        if ui is not None:
            ui.close()
    actual = np.array([r[0] for r in records])
    actual_velocity = np.array([r[1] for r in records])
    forces = np.array([r[2] for r in records])
    errors = reference - actual
    moving = (times >= 1) & (times <= 4)
    final_window = times >= 4.75
    joint_ranges = model.jnt_range[arm.joints]
    force_ranges = model.actuator_forcerange[arm.actuators]
    at_force_limit = ((forces <= force_ranges[:, 0] + 1e-6)
                      | (forces >= force_ranges[:, 1] - 1e-6))
    limit_violations = (actual < joint_ranges[:, 0] - 1e-6) | (actual > joint_ranges[:, 1] + 1e-6)
    warning_counts = [int(w.number) for w in data.warning]
    metrics = {
        "moving_rmse_rad": np.sqrt(np.mean(errors[moving]**2, axis=0)).tolist(),
        "peak_abs_error_rad": np.max(np.abs(errors), axis=0).tolist(),
        "final_window_max_abs_error_rad": np.max(np.abs(errors[final_window]), axis=0).tolist(),
        "max_actual_speed_rad_s": np.max(np.abs(actual_velocity), axis=0).tolist(),
        "force_limit_sample_counts": np.sum(at_force_limit, axis=0).tolist(),
        "joint_limit_violation_samples": int(np.count_nonzero(np.any(limit_violations, axis=1))),
        "max_contacts": max(r[4] for r in records), "mujoco_warning_counts": warning_counts,
    }
    checks = {"tracking_peak_below_0.05_rad": bool(np.max(np.abs(errors)) < 0.05),
              "final_error_below_0.02_rad": bool(np.max(np.abs(errors[final_window])) < 0.02),
              "no_joint_limit_violations": not np.any(limit_violations).item(),
              "no_contacts": metrics["max_contacts"] == 0,
              "no_force_saturation": not np.any(at_force_limit).item(),
              "no_simulator_warnings": not any(warning_counts)}
    config = {"joint_order": list(ARM_JOINTS), "timestep_s": dt,
              "control_period_s": dt, "integrator": int(model.opt.integrator),
              "gravity_m_s2": model.opt.gravity.tolist(), "hold_before_s": 1.0,
              "motion_s": 3.0, "hold_after_s": 1.0,
              "q_start_rad": start.tolist(), "q_goal_rad": goal.tolist(),
              "reference_speed_limit_rad_s": 0.3, "reference_acceleration_limit_rad_s2": 0.5,
              "servo_kp": model.actuator_gainprm[arm.actuators, 0].tolist(),
              "servo_kd": (-model.actuator_biasprm[arm.actuators, 2]).tolist(),
              "force_limits_Nm": force_ranges.tolist(), "seed": None,
              "randomness": "none", "sensing": "exact simulator joint state; no delay",
              "tool_site": "attachment_site", "tool_position_frame": "world, metres",
              "controller": "upstream position PD servos; no gravity feedforward",
              "viewer": viewer}
    arrays = {"time_s": times, "q_ref_rad": reference, "q_rad": actual,
              "qdot_ref_rad_s": velocity, "qdot_rad_s": actual_velocity,
              "qddot_ref_rad_s2": acceleration, "torque_Nm": forces,
              "tool_world_m": np.array([r[3] for r in records]),
              "contacts": np.array([r[4] for r in records])}
    return arrays, {"config": config, "metrics": metrics, "checks": checks,
                    "passed": all(checks.values())}


def save_results(output, scene, arrays, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "tracking.npz", **arrays)
    names = ["time_s"]
    columns = [arrays["time_s"]]
    for key in ("q_ref_rad", "q_rad", "qdot_ref_rad_s", "qdot_rad_s", "qddot_ref_rad_s2", "torque_Nm"):
        for j, joint in enumerate(ARM_JOINTS):
            names.append(joint + "_" + key)
            columns.append(arrays[key][:, j])
    for j, axis in enumerate("xyz"):
        names.append("tool_world_" + axis + "_m")
        columns.append(arrays["tool_world_m"][:, j])
    names.append("contacts")
    columns.append(arrays["contacts"])
    with (output / "tracking.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(zip(*columns))

    def git(directory, *args):
        result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    def hashes(directory):
        return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(directory.rglob("*")) if p.is_file()
                and "__pycache__" not in p.parts and ".git" not in p.parts}

    scene = Path(scene).resolve()
    source = Path(__file__).parent
    report["provenance"] = {
        "python": platform.python_version(), "platform": platform.platform(),
        "source_revision": git(source, "rev-parse", "HEAD"),
        "source_status": git(source, "status", "--porcelain"),
        "source_sha256": hashes(source), "model_scene": str(scene),
        "model_revision": git(scene.parent, "rev-parse", "HEAD"),
        "model_status": git(scene.parent, "status", "--porcelain"),
        "model_directory_sha256": hashes(scene.parent),
        "dependencies": {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for j, axis in enumerate(axes.flat):
        axis.plot(arrays["time_s"], arrays["q_ref_rad"][:, j], "--", label="command")
        axis.plot(arrays["time_s"], arrays["q_rad"][:, j], label="actual")
        axis.set_title(ARM_JOINTS[j])
        axis.set_ylabel("Angle (rad)")
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    for axis in axes[-1]:
        axis.set_xlabel("Simulation time (s)")
    figure.suptitle("UR5e joint tracking — upstream position servos")
    figure.tight_layout()
    figure.savefig(output / "tracking.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(10, 4))
    for j, joint in enumerate(ARM_JOINTS):
        axis.plot(arrays["time_s"], arrays["q_ref_rad"][:, j] - arrays["q_rad"][:, j], label=joint)
    axis.set(xlabel="Simulation time (s)", ylabel="Command − actual (rad)",
             title="Tracking error: initial settling, motion, final hold")
    axis.legend(ncol=2)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "error.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--output", type=Path, default=Path("results/joint_tracking"))
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--timestep", type=float)
    args = parser.parse_args()
    arrays, report = run_tracking(args.scene, args.viewer, args.timestep)
    save_results(args.output, args.scene, arrays, report)
    print(json.dumps({"passed": report["passed"], "checks": report["checks"],
                      "metrics": report["metrics"], "output": str(args.output.resolve())}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
