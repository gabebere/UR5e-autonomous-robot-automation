"""Named UR5e joints and the external model's position-servo interface."""

from dataclasses import dataclass

import mujoco
import numpy as np


ARM_JOINTS = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
ARM_ACTUATORS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


@dataclass(frozen=True)
class ArmMapping:
    joints: np.ndarray
    qpos: np.ndarray
    dofs: np.ndarray
    actuators: np.ndarray

    @classmethod
    def from_model(cls, model):
        joints = np.array([model.joint(name).id for name in ARM_JOINTS])
        actuators = np.array([model.actuator(name).id for name in ARM_ACTUATORS])
        if np.any(model.jnt_type[joints] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Arm joints must be hinges")
        if (np.any(model.actuator_trntype[actuators] != mujoco.mjtTrn.mjTRN_JOINT)
                or not np.array_equal(model.actuator_trnid[actuators, 0], joints)):
            raise ValueError("Expected direct named joint transmissions")
        expected_gear = np.zeros((6, 6))
        expected_gear[:, 0] = 1
        if not np.array_equal(model.actuator_gear[actuators], expected_gear):
            raise ValueError("Expected unit gears: commands are joint radians")
        kp = model.actuator_gainprm[actuators, 0]
        bias = model.actuator_biasprm[actuators]
        if (np.any(model.actuator_gaintype[actuators] != mujoco.mjtGain.mjGAIN_FIXED)
                or np.any(model.actuator_biastype[actuators] != mujoco.mjtBias.mjBIAS_AFFINE)
                or np.any(model.actuator_dyntype[actuators] != mujoco.mjtDyn.mjDYN_NONE)
                or np.any(kp <= 0) or np.any(bias[:, 0] != 0)
                or not np.array_equal(bias[:, 1], -kp) or np.any(bias[:, 2] >= 0)):
            raise ValueError("Expected upstream position PD servos")
        if not (np.all(model.jnt_limited[joints])
                and np.all(model.actuator_ctrllimited[actuators])
                and np.all(model.actuator_forcelimited[actuators])):
            raise ValueError("This baseline requires joint, command and force limits")
        return cls(joints, model.jnt_qposadr[joints], model.jnt_dofadr[joints], actuators)

    def validate_reference(self, model, reference):
        reference = np.asarray(reference, dtype=float)
        if reference.shape != (6,) or not np.all(np.isfinite(reference)):
            raise ValueError("Reference must contain six finite joint angles in radians")
        for ranges in (model.jnt_range[self.joints], model.actuator_ctrlrange[self.actuators]):
            if np.any(reference < ranges[:, 0]) or np.any(reference > ranges[:, 1]):
                raise ValueError("Reference exceeds a joint or actuator command limit")
        return reference

    def reset_home(self, model, data):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        self.validate_reference(model, data.qpos[self.qpos])
        if not np.array_equal(data.ctrl[self.actuators], data.qpos[self.qpos]):
            raise ValueError("Home keyframe must command its joint positions")
