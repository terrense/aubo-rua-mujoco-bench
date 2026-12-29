"""Trusted A01 optical reconstruction. Keep this module outside policy workers.

The physics backend supplies one private measured state in the shared AUBO
scene coordinates. MuJoCo projects it using the station's fixed overhead
camera. Only the PNG and public calibration belong in the sensor exchange.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

WIDTH, HEIGHT = 960, 720
CAMERA = "overhead"


def _transform(rotation, origin):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = origin
    return matrix


def _calibration(m, d):
    """Read only static camera, base and table calibration. World units are m."""
    cam = m.cam(CAMERA).id
    if (m.cam_bodyid[cam] != 0 or m.cam_mode[cam] != mj.mjtCamLight.mjCAMLIGHT_FIXED
            or m.cam_orthographic[cam] or m.cam_sensorsize[cam].any()):
        raise ValueError("expected a fixed, symmetric perspective camera with a vertical FOV")
    f = .5 * HEIGHT / np.tan(.5 * np.deg2rad(m.cam_fovy[cam]))
    K = np.array([[f, 0., .5 * (WIDTH-1)], [0., f, .5 * (HEIGHT-1)], [0., 0., 1.]])
    # MuJoCo optical axes are +X right, +Y up, -Z forward. RGB emitted by
    # Renderer.render is already top-to-bottom. Do not flip the image again.
    rotation = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
    world_T_camera = _transform(rotation, d.cam_xpos[cam])
    top = m.geom("bench")
    if (top.bodyid[0] != 0 or m.geom_type[top.id] != mj.mjtGeom.mjGEOM_BOX
            or not np.allclose(d.geom_xmat[top.id].reshape(3, 3)[:, 2], [0., 0., 1.])):
        raise ValueError("expected a static horizontal work surface")
    table_z_m = float(d.geom_xpos[top.id, 2] + top.size[2])
    bases = {}
    for name in ("i10H_base_link", "i5H_base_link"):
        b = m.body(name)
        if b.parentid[0] != 0 or b.jntnum[0] or b.mocapid[0] >= 0:
            raise ValueError("base is not fixed")
        bases[name] = _transform(d.xmat[b.id].reshape(3, 3), d.xpos[b.id]).tolist()
    public = dict(profile="A01-overhead-rgb-v1", source="reconstructed optical sensor",
                  renderer="MuJoCo", camera_id=CAMERA, width=WIDTH, height=HEIGHT,
                  format="RGB8", projection="pinhole", distortion="none",
                  pixels="centres, top-left (0,0)", frame="OpenCV: +X right, +Y down, +Z forward",
                  units="m", K=K.tolist(), world_T_camera=world_T_camera.tolist(),
                  table_z_m=table_z_m, world_T_base=bases)
    return K, world_T_camera, public


def _scene(qpos, layout, seed):
    from benchmark.stage3 import bench

    m = bench.model("A01", layout, seed)
    q = np.asarray(qpos, dtype=float)
    if q.shape != (m.nq,) or not np.isfinite(q).all():
        raise ValueError("expected one finite native state")
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    return m, d


def capture(qpos, *, layout, seed, backend, output):
    """Return (uint8 RGB[H,W,3], K, world_T_camera, public_calibration).

    Use a fresh neutral sensor directory. The trusted caller records the
    backend, timestamps, snapshot ID, state version and hashes separately.
    This function never advances the scene or reads object state for inference.
    """
    if backend not in ("mujoco", "isaac"):
        raise ValueError("unsupported physics backend")
    root = Path(output)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("sensor exchange must be a dedicated empty directory")
    m, d = _scene(qpos, layout, seed)
    K, world_T_camera, public = _calibration(m, d)
    from PIL import Image
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        renderer.update_scene(d, camera=CAMERA)
        rgb = renderer.render().copy()
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected RGB8")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "rgb.png").open("xb") as stream:
        Image.fromarray(rgb).save(stream, format="PNG")
    with (root / "calibration.json").open("x", encoding="utf-8") as stream:
        json.dump(public, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
    return rgb, K, world_T_camera, public
