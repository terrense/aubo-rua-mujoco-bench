"""Export structural PCD, occupancy map and a small set of synchronized real MuJoCo sensor samples."""
import argparse
from pathlib import Path
import json
import math
import numpy as np
from .navigation import (
    GRID,
    ORIGIN,
    START,
    GOAL,
    plan_path,
    occupancy,
    inflate,
    prior_points,
    clearance,
    parking_margin,
)
from .sensors import Camera, FOV_Y, MOUNT, OPTICAL_XYZW, backproject, kinematics
from .camera import PITCH


def maps(root):
    p = prior_points()
    file = root / "structure.pcd"
    header = (
        "# .PCD v0.7\nVERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(p)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(p)}\nDATA binary\n"
    )
    file.write_bytes(header.encode("ascii") + p.tobytes())
    grid = occupancy(p)
    for name, cost in (("map", grid), ("guard", inflate(grid))):
        h, w = cost.shape
        pixels = np.where(cost[::-1], 0, 254).astype("u1")
        (root / (name + ".pgm")).write_bytes(f"P5\n{w} {h}\n255\n".encode() + pixels.tobytes())
        desc = (
            f"image: {name}.pgm\nresolution: {GRID}\norigin: [{ORIGIN[0]}, {ORIGIN[1]}, 0.0]\n"
            "mode: trinary\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
        )
        (root / (name + ".yaml")).write_bytes(desc.encode("ascii"))
    return len(p)


def export(root, motion, item, frames=5):
    from ..workshop.geometry import model
    from PIL import Image

    if frames < 2:
        raise ValueError("at least two frames")
    m = model(item)
    with np.load(motion) as z:
        time, q, v, flags = [z[k] for k in ("time", "qpos", "qvel", "flags")]
    if m.nq != q.shape[1] or m.nv != v.shape[1] or flags.shape[1] != 9 or not np.all(np.diff(time) > 0):
        raise ValueError("expected monotonic workshop trajectory")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(v)):
        raise ValueError("invalid recorded trajectory")
    moved = np.flatnonzero(np.linalg.norm(v[:, 16:19], axis=1) > 0.005)
    if not len(moved):
        raise ValueError("motion contains no AGV travel")
    end = min(len(time), int(moved[-1] + 14))
    idx = np.unique(np.linspace(0, end - 1, frames, dtype=int))
    derivative = np.gradient(v[:end, 16:19], time[:end], axis=0)
    kin = [kinematics(q[i, 16:19], v[i, 16:19], derivative[i]) for i in range(end)]
    root.mkdir(parents=True, exist_ok=False)
    count = maps(root)
    np.savez_compressed(
        root / "odometry_imu.npz",
        time_s=time[:end],
        **{k: np.array([r[k] for r in kin]) for k in kin[0]},
    )
    pose = q[:end, 16:19] + START
    coords = np.array([clearance(x) for x in pose])
    cloud = prior_points()
    route = plan_path(cloud=cloud)
    summary = dict(
        item=item,
        prior_count=count,
        origin_m=ORIGIN,
        cell_m=GRID,
        door_pose=START,
        parking_pose=GOAL,
        planned_waypoints=route.waypoints,
        imu_frames=end,
        stop_pose=pose[-1].tolist(),
        parking_margin_m=parking_margin(pose[-1]),
        min_clearance_m=float(coords.min()),
        path_length_m=float(np.linalg.norm(np.diff(pose[:, :2], axis=0), axis=1).sum()),
        camera_to_base_xyz=MOUNT,
        camera_optical_xyzw=OPTICAL_XYZW,
        depth_fovy=FOV_Y,
        depth_clip_m=[0.2, 3.0],
        pitch_down_deg=round(math.degrees(PITCH)),
        frames=[],
    )
    with Camera(m) as cam:
        for j, i in enumerate(idx):
            f = cam.observe(time[i], q[i], v[i], derivative[i], flags[i, 3], flags[i, 8])
            points = backproject(f["depth_m"], f["K"], stride=2)
            if points.shape[0] < 50:
                raise ValueError("insufficient depth samples")
            np.savez_compressed(root / f"frame_{j:02}.npz", **f)
            Image.fromarray(f["rgb"]).save(root / f"rgb_{j:02}.png")
            summary["frames"].append(
                dict(index=int(i), time_s=f["time_s"], valid_subsampled_points=len(points))
            )
    (root / "sensors.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    )
    print(count, "points,", len(idx), "RGB-D,", end, "IMU; final margin", summary["parking_margin_m"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--item", default="018_microphone")
    p.add_argument("--frames", type=int, default=5)
    a = p.parse_args()
    export(a.out, a.motion, a.item, a.frames)
