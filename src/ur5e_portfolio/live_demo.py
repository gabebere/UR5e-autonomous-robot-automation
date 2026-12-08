"""Repeating live teaching demo using MuJoCo's managed viewer.

Run: python -m ur5e_portfolio.live_demo
Space pauses/resumes using the native viewer controls. Close the window to stop.
This is an interactive demonstration, not a recorded benchmark.
"""

import mujoco
from mujoco import viewer

from .joint_tracking import DEFAULT_SCENE
from .simulation import ArmMapping
from .trajectory import quintic_joint_trajectory


def main():
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE))
    data = mujoco.MjData(model)
    arm = ArmMapping.from_model(model)
    arm.reset_home(model, data)
    home = data.qpos[arm.qpos].copy()
    goal = arm.validate_reference(model, home + [0.25, 0.10, -0.15, 0.10, 0.15, -0.10])
    last_phase = None

    def control(active_model, active_data):
        nonlocal last_phase
        t = active_data.time % 10.0
        if t < 1:
            command, phase = home, "1/4: Holding the known home pose"
        elif t < 4:
            command = quintic_joint_trajectory(home, goal, 3, [t - 1])[0][0]
            phase = "2/4: Following a smooth joint-space trajectory"
        elif t < 5:
            command, phase = goal, "3/4: Holding the goal"
        elif t < 8:
            command = quintic_joint_trajectory(goal, home, 3, [t - 5])[0][0]
            phase = "4/4: Returning smoothly to home"
        else:
            command, phase = home, "1/4: Holding the known home pose"
        active_data.ctrl[arm.actuators] = command
        if phase != last_phase:
            print(phase, flush=True)
            last_phase = phase

    print("LIVE UR5e: home → move out → hold goal → return → repeat", flush=True)
    print("SPACE: pause/resume | close window: stop", flush=True)
    print("Upstream position servos; no gripper or obstacle avoidance. Not a benchmark.", flush=True)
    mujoco.set_mjcb_control(control)
    try:
        viewer.launch(model, data)
    finally:
        mujoco.set_mjcb_control(None)
    print("Live demo closed. Use joint_tracking for recorded measurements.", flush=True)


if __name__ == "__main__":
    main()
