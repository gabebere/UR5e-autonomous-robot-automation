"""Capture verified sorting states and render documentary views without OpenGL.

The task still uses its original top-down RGB-D camera. These extra views are
for the report only. Images use MuJoCo ray intersections and simple lighting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ur5e_portfolio import circular_sorting as task


def ray_view(model, data, eye, target, width=1000, height=750, fovy=40):
    eye, target = np.asarray(eye), np.asarray(target)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    y, x = np.mgrid[:height, :width]
    scale = 2 * np.tan(np.deg2rad(fovy) / 2) / height
    rays = (forward + (x - (width - 1) / 2)[..., None] * scale * right
            - (y - (height - 1) / 2)[..., None] * scale * up)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = np.ascontiguousarray(rays.reshape(-1, 3))
    ids = np.full(len(rays), -1, dtype=np.int32)
    distance = np.full(len(rays), -1., dtype=float)
    normals = np.zeros_like(rays)
    # Visual and collision surfaces are documentary geometry, not policy input.
    groups = np.array([1, 1, 0, 1, 1, 0], dtype=np.uint8)
    mujoco.mj_multiRay(model, data, eye, rays.ravel(), groups, True, -1,
                      ids, distance, normals.ravel(), len(rays), 5.)
    colors = model.geom_rgba[:, :3].copy()
    for i, material in enumerate(model.geom_matid):
        if material >= 0:
            colors[i] = model.mat_rgba[material, :3]
    valid = ids >= 0
    rgb = np.full((len(rays), 3), .97)
    normal = normals[valid]
    normal *= np.where(np.sum(normal * rays[valid], axis=1) > 0, -1., 1.)[:, None]
    light = np.array([.3, -.4, 1.]); light /= np.linalg.norm(light)
    fill = np.array([-.6, .2, .8]); fill /= np.linalg.norm(fill)
    brightness = .50 + .35 * np.maximum(normal @ light, 0) + .15 * np.maximum(normal @ fill, 0)
    rgb[valid] = colors[ids[valid]] * brightness[:, None]
    return Image.fromarray(np.uint8(np.clip(rgb.reshape(height, width, 3), 0, 1) * 255))


def capture(blocks, output):
    output.mkdir(parents=True, exist_ok=True)
    captured = {}
    step = mujoco.mj_step

    def record_step(model, data, *args, **kwargs):
        captured["model"], captured["data"] = model, data
        if data.time >= 1. and "initial" not in captured:
            captured["initial"] = (data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), data.time)
        return step(model, data, *args, **kwargs)

    # Only this process is affected; the original task and its criteria are unchanged.
    mujoco.mj_step = record_step
    try:
        summary = task.run(seed=0, blocks=blocks, output=output, verbose=False)
    finally:
        mujoco.mj_step = step
    if not summary["success"]:
        raise RuntimeError("The physical trial failed. Do not present its images as a successful result.")
    model, data = captured["model"], captured["data"]
    final = (data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), data.time)
    np.savez_compressed(output / "states.npz", initial_qpos=captured["initial"][0],
                        initial_qvel=captured["initial"][1], initial_ctrl=captured["initial"][2],
                        final_qpos=final[0], final_qvel=final[1], final_ctrl=final[2])
    views = []
    for label, state in (("initial", captured["initial"]), ("final", final)):
        data.qpos[:], data.qvel[:], data.ctrl[:], data.time = state
        mujoco.mj_forward(model, data)
        name = f"circular_{blocks}_{label}_oblique.png"
        ray_view(model, data, [2.2, -.9, 1.9], [0, 0, .3], fovy=40).save(output / name)
        views.append(name)
    for color, xy in zip(("red", "green", "yellow", "blue"), task.DESTINATIONS):
        center = np.r_[xy, .18 + (blocks // 4) * .04 / 2]
        radial = np.r_[xy / np.linalg.norm(xy), 0.]
        tangent = np.array([-radial[1], radial[0], 0.])
        eye = center + .32 * radial + .13 * tangent + [0, 0, .18]
        name = f"circular_{blocks}_{color}_closeup.png"
        ray_view(model, data, eye, center, width=600, height=700, fovy=32).save(output / name)
        views.append(name)
    metadata = dict(blocks=blocks, seed=0, success=True,
                    image_type="MuJoCo ray intersections, flat albedo and directional lighting",
                    purpose="Documentation only; not additional policy sensors",
                    state="Full final qpos/qvel/ctrl from a fresh verified physical trial",
                    time_s=final[3], camera_assumptions="Perspective pinhole, no lens distortion",
                    overview_eye_m=[2.2, -.9, 1.9], overview_target_m=[0, 0, .3],
                    overview_vertical_fov_deg=40,
                    image_sha256={n: hashlib.sha256((output/n).read_bytes()).hexdigest() for n in views})
    (output / "image_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved verified {blocks}-block report views", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, choices=(8, 16), nargs="+", default=[8, 16])
    parser.add_argument("--output", type=Path, default=Path("results/report_views"))
    args = parser.parse_args()
    for count in args.blocks:
        capture(count, args.output / str(count))
