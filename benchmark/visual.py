"""RGB-D/proprioception and 16-position servo probe for MuJoCo only.

Separate from the RUA skill benchmark. The CLI can also sample synchronized
observations from a 50 Hz motion.npz, without publishing hidden scene state.
"""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .scenes import SCENES, build_model, build_scene

JOINTS = 16
SUBSTEPS = 10


class _Camera:
    """Forward kinematics for rendering use scratch data, never the solver state."""

    def __init__(self, m, camera, width, height):
        if not (1 <= width <= m.vis.global_.offwidth and 1 <= height <= m.vis.global_.offheight):
            raise ValueError("camera resolution outside framebuffer")
        try:
            c = m.cam(camera)
        except KeyError as err:
            raise ValueError(f"Camera {camera!r} unavailable") from err
        self.m, self.cam = m, camera
        self.data = mj.MjData(m)
        self.line = m.nu == 18
        self.renderer = mj.Renderer(m, height=height, width=width)
        focal = height / (2 * math.tan(math.radians(float(c.fovy[0])) / 2))
        self.calibration = dict(
            name=camera,
            width=width,
            height=height,
            K=[[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]],
            position_m=c.pos.tolist(),
            quaternion_wxyz=c.quat.tolist(),
            axes="MuJoCo: right +X, up +Y, view -Z",
        )

    def close(self):
        self.renderer.close()

    def observe(self, time, qpos, qvel, moving):
        d = self.data
        d.time, d.qpos[:], d.qvel[:] = float(time), qpos, qvel
        mj.mj_forward(self.m, d)
        if self.line:
            # Replicate only the visible station lights. No status flags leave this method.
            for i in (0, 1):
                self.m.geom(f"lamp{i}").rgba[:] = [0.06, 1, 0.18, 1] if moving else [1, 0.78, 0.015, 1]
        r = self.renderer
        r.update_scene(d, camera=self.cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        try:
            depth = r.render().copy()
        finally:
            r.disable_depth_rendering()
        return dict(
            time_s=float(time),
            rgb=rgb,
            depth_m=depth,
            qpos=np.array(qpos[:JOINTS]),
            qvel=np.array(qvel[:JOINTS]),
        )


class VisionCell:
    """Clean servo probe. Pass only observe()/step() results to a policy.

    The two hands each have six joint angles in radians and two independent
    finger slides in metres. A target is linearly interpolated across ten
    2 ms physics ticks. No cart controller or task score is provided here.
    """

    def __init__(self, scene, route, item, seed=0, *, camera="wide", width=320, height=180):
        self._sim = build_scene(scene, route, item, seed, "clean").sim
        self._line = route == "conveyor"
        self._camera = _Camera(self._sim.m, camera, width, height)
        self._target = self._sim.d.ctrl[:JOINTS].copy()
        self._limits = self._sim.m.jnt_range[:JOINTS].copy()
        self._slew = np.tile([0.04] * 6 + [0.006] * 2, 2)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._camera.close()

    def observe(self):
        s = self._sim
        return self._camera.observe(s.d.time, s.d.qpos, s.d.qvel, self._line and s.running)

    def step(self, target):
        u = np.asarray(target, dtype=float)
        if u.shape != (JOINTS,) or not np.all(np.isfinite(u)):
            raise ValueError("expected 16 finite absolute position targets")
        if np.any(u < self._limits[:, 0]) or np.any(u > self._limits[:, 1]):
            raise ValueError("joint limit")
        if np.any(np.abs(u - self._target) > self._slew + 1e-10):
            raise ValueError("target change exceeds servo probe limit")
        s = self._sim
        if s.errors:
            raise RuntimeError("probe stopped")
        for k in range(1, SUBSTEPS + 1):
            s.d.ctrl[:JOINTS] = self._target + (u - self._target) * (k / SUBSTEPS)
            if self._line:
                s.tick()
            else:
                mj.mj_step(s.m, s.d)
                s.steps += 1
                s.sensor()
            s.hist.clear()
            if s.errors:
                raise RuntimeError("probe stopped on a physical constraint")
        self._target = u.copy()
        return self.observe()


def _validate(archive, model):
    arrays = {k: archive[k] for k in ("time", "qpos", "qvel", "ctrl", "flags")}
    n = len(arrays["time"])
    shapes = {
        "time": (n,),
        "qpos": (n, model.nq),
        "qvel": (n, model.nv),
        "ctrl": (n, model.nu),
        "flags": (n, 7 if model.nu == 18 else 4),
    }
    if not n or any(a.shape != shapes[k] or not np.isfinite(a).all() for k, a in arrays.items()):
        raise ValueError("motion archive does not match this layout or is invalid")
    if n > 1 and not np.allclose(np.diff(arrays["time"]), 0.02, atol=1e-6, rtol=0):
        raise ValueError("expected motion sampled at 50 Hz")
    return arrays


def export_motion(
    path, out, *, scene, route, item, camera="wide", width=320, height=180, start=0, frames=3, stride=1
):
    """Write observations separately from sparse servo samples, never raw fixture or payload data."""
    if route not in SCENES.get(scene, ()) or start < 0 or frames < 0 or stride < 1:
        raise ValueError("invalid route or frame selection")
    model = build_model(scene, item)
    with np.load(path, allow_pickle=False) as archive:
        tape = _validate(archive, model)
    n = len(tape["time"])
    indices = list(range(start, min(n, start + frames * stride) if frames else n, stride))
    if not indices:
        raise ValueError("no selected frames")
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    (out / "observations").mkdir()
    cam = _Camera(model, camera, width, height)
    try:
        for i in indices:
            obs = cam.observe(
                tape["time"][i],
                tape["qpos"][i],
                tape["qvel"][i],
                route == "conveyor" and bool(tape["flags"][i, 3]),
            )
            np.savez_compressed(out / "observations" / f"{i:06d}.npz", **obs)
        np.savez_compressed(
            out / "controls.npz",
            time_s=tape["time"][indices],
            sampled_ctrl=tape["ctrl"][indices, :JOINTS],
        )
        meta = dict(
            kind="recorded_motion",
            camera=cam.calibration,
            source_frames=indices,
            cadence_s=0.02 * stride,
            joints=[model.joint(i).name for i in range(JOINTS)],
            controls="Current 50 Hz actuator samples, not full 500 Hz commands or next-action targets.",
        )
        (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    finally:
        cam.close()
    return len(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scene", choices=SCENES, default="conveyor")
    parser.add_argument("--route", choices=("direct", "relay", "conveyor"), default="conveyor")
    parser.add_argument("--item", default="018")
    parser.add_argument("--camera", default="wide")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--frames", type=int, default=3, help="0 for all remaining archived frames")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    kwargs = dict(
        scene=a.scene, route=a.route, item=a.item, camera=a.camera, width=a.width, height=a.height
    )
    if a.motion:
        n = export_motion(a.motion, a.out, **kwargs, start=a.start, frames=a.frames, stride=a.stride)
    else:
        if a.frames <= 0 or a.start or a.stride != 1:
            parser.error("live probe requires positive --frames, no --start or --stride")
        n = a.frames
        with VisionCell(**kwargs, seed=a.seed) as cell:
            a.out.mkdir(parents=True, exist_ok=False)
            obs = cell.observe()
            hold = obs["qpos"]
            for i in range(n):
                if i:
                    obs = cell.step(hold)
                np.savez_compressed(a.out / f"{i:06d}.npz", **obs)
    print("Exported RGB-D observations:", n)


if __name__ == "__main__":
    main()
