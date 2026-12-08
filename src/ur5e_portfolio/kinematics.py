"""Independent NumPy FK for the Menagerie UR5e attachment_site.

Geometry and frame definitions are transcribed from the external ur5e.xml,
Menagerie revision 370c43965323c0944b433b202aac5058b5f907a9. This is not a
manufacturer DH model. Quaternions in that XML are scalar-first (w,x,y,z).
The geometry is shared with MuJoCo; the transform computation below is ours.
No simulator pose/kinematics function is called here.
"""

import numpy as np


def axis_rotation(axis, angle):
    """Right-handed active rotation via the standard Rodrigues formula."""
    axis = np.asarray(axis, dtype=float)
    if (axis.shape != (3,) or not np.all(np.isfinite(axis))
            or np.ndim(angle) != 0 or not np.isfinite(angle)):
        raise ValueError("Expected a finite 3D axis and finite scalar angle")
    length = np.linalg.norm(axis)
    if length == 0 or not np.isfinite(length):
        raise ValueError("Rotation axis must have nonzero finite length")
    x, y, z = axis / length
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def _transform(position, rotation=None):
    result = np.eye(4)
    result[:3, 3] = position
    if rotation is not None:
        result[:3, :3] = rotation
    return result


def _chain_geometry():
    """Fixed mounting transforms and local hinge axes from attributed MJCF."""
    identity = np.eye(3)
    ry90 = axis_rotation([0, 1, 0], np.pi / 2)
    return (
        ("shoulder_link", [0, 0, 0.163], identity, [0, 0, 1]),
        ("upper_arm_link", [0, 0.138, 0], ry90, [0, 1, 0]),
        ("forearm_link", [0, -0.131, 0.425], identity, [0, 1, 0]),
        ("wrist_1_link", [0, 0, 0.392], ry90, [0, 1, 0]),
        ("wrist_2_link", [0, 0.127, 0], identity, [0, 0, 1]),
        ("wrist_3_link", [0, 0, 0.1], identity, [0, 1, 0]),
    )


def chain_transforms(q):
    """Return world_T_frame for base, six body frames and attachment_site.

    Each transform maps coordinates in its local frame into world coordinates:
    p_world = R_world_frame @ p_frame + position_world_frame.
    q order: shoulder pan, shoulder lift, elbow, wrist 1, wrist 2, wrist 3.
    Angles are radians and translations metres. All hinge anchors/ref angles
    in this specific model are zero. FK accepts any finite six-angle vector;
    joint limits and collision feasibility are separate checks.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError("Expected six finite joint angles in radians")
    # Fixed body translation/orientation precede the body's hinge rotation.
    # Base XML quat=(0,0,0,-1) is a 180-degree rotation about world z.
    world_T_frame = _transform([0, 0, 0], axis_rotation([0, 0, 1], np.pi))
    frames = {"base": world_T_frame.copy()}
    for angle, (name, offset, fixed_rotation, axis) in zip(q, _chain_geometry()):
        world_T_frame = (world_T_frame @ _transform(offset, fixed_rotation)
                         @ _transform([0, 0, 0], axis_rotation(axis, angle)))
        frames[name] = world_T_frame.copy()
    # Site XML quat=(-1,1,0,0) is equivalent to -90 degrees about local x.
    frames["attachment_site"] = world_T_frame @ _transform(
        [0, 0.1, 0], axis_rotation([1, 0, 0], -np.pi / 2))
    return frames


def forward_kinematics(q):
    """Return the 4x4 world_T_attachment transform; no dynamics or control."""
    return chain_transforms(q)["attachment_site"]


def geometric_jacobian(q):
    """6x6 world-frame geometric Jacobian of attachment_site, linear first.

    [tool_origin_linear_velocity_world; angular_velocity_world] = J @ qdot.
    Columns follow the six q angles used by forward_kinematics. Top rows are
    metres/radian and bottom rows radians/radian; outputs are m/s and rad/s.
    Angular velocity is NOT an Euler-angle derivative. This is not the Lie
    algebra space-twist Jacobian with a different linear-velocity convention.

    For a revolute joint, standard rigid-body kinematics gives:
        J_linear[:,i] = axis_world x (tool_origin_world - joint_origin_world)
        J_angular[:,i] = axis_world
    In this model joint anchors coincide with body-frame origins. A hinge's
    own rotation leaves its axis unchanged, so the rotated body frame can be
    used to express that axis in world coordinates. No simulator APIs are used.
    """
    frames = chain_transforms(q)
    tool_origin = frames['attachment_site'][:3, 3]
    jacobian = np.zeros((6, 6))
    for i, (name, _, _, axis_local) in enumerate(_chain_geometry()):
        transform = frames[name]
        axis_world = transform[:3, :3] @ axis_local
        jacobian[:3, i] = np.cross(axis_world, tool_origin - transform[:3, 3])
        jacobian[3:, i] = axis_world
    return jacobian


def rotation_vector(rotation):
    """Principal SO(3) logarithm, axis times angle (rad), including near pi.

    At exactly pi the axis sign is ambiguous; choose a deterministic sign.
    For R_target @ R_actual.T, the returned error vector uses world axes.
    """
    r = np.asarray(rotation, dtype=float)
    if (r.shape != (3, 3) or not np.all(np.isfinite(r))
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(r), 1, atol=1e-8, rtol=0)):
        raise ValueError('Expected a proper finite rotation matrix')
    vee = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if angle < 1e-7:
        return 0.5 * vee
    if np.pi - angle < 1e-5:
        _, eigenvectors = np.linalg.eigh(0.5 * (r + r.T))
        axis = eigenvectors[:, -1]
        if np.linalg.norm(vee) > 1e-10:
            if np.dot(axis, vee) < 0:
                axis = -axis
        elif axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        return angle * axis
    return angle * vee / (2 * np.sin(angle))
