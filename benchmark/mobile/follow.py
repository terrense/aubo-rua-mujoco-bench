"""Track the NavFn plan in MuJoCo, then execute the common straight docking manoeuvre."""
import argparse
import json
from pathlib import Path
import numpy as np

from .navigation import START, APPROACH, GOAL, WALLS, Route, clearance, control


def simplify(p, tolerance=0.035):
    """Douglas-Peucker compression for the stop-at-waypoint controller."""
    if len(p) <= 2:
        return p
    v = p[-1] - p[0]
    w = p[1:-1] - p[0]
    t = np.clip(w @ v / max(v @ v, 1e-12), 0.0, 1.0)
    distances = np.linalg.norm(w - t[:, None] * v, axis=1)
    if max(distances) <= tolerance:
        return p[[0, -1]]
    i = int(np.argmax(distances)) + 1
    return np.concatenate([simplify(p[: i + 1], tolerance)[:-1], simplify(p[i:], tolerance)])


def nav2_route(plan):
    p = np.asarray(plan["path_m"], dtype=float)
    if (
        plan["frame"] != "map"
        or p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 2
        or not np.all(np.isfinite(p))
        or np.linalg.norm(p[0] - START[:2]) > 0.08
        or np.linalg.norm(p[-1] - APPROACH[:2]) > 0.08
        or np.any(p[:, 0] < WALLS[0])
        or any(clearance(q) < 0.01 for q in p)
    ):
        raise ValueError("expected a map path from the doorway to pre-dock")
    p = simplify(np.vstack([START[:2], p, APPROACH[:2]]))
    waypoints = [(*xy, 0.0) for xy in p.tolist()] + [GOAL]
    for a, b in zip(waypoints, waypoints[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(np.subtract(a, b)) / 0.005)))
        if min(map(clearance, np.linspace(a, b, 1 + n))) < 0.01:
            raise ValueError("unsafe compressed route")
    return Route(waypoints)


def execute(plan):
    from ..workshop.cell import Workcell

    path = nav2_route(plan)
    world = Workcell("018_microphone", 0, "clean")
    start = world.d.time
    for _ in range(2400):
        v = control(world.pose, world.d.qvel[16:19], path, 0.02)
        world.drive(v)
        if path.done or world.errors:
            break
    world.d.ctrl[16:19] = world.d.qpos[16:19]
    world.wait(0.25)
    parked, margin = world.parked()
    if world.errors or not (path.done and parked) or world.surf != 1:
        raise RuntimeError(("failed to park with payload", world.errors, world.pose))
    xy = np.array([q[16:18] for _, q, *_ in world.hist])
    return dict(
        planner=plan["planner"],
        path_m=path.waypoints,
        local_control="map velocity 50Hz",
        route_length_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        duration_s=round(world.d.time - start, 4),
        min_clearance_m=world.min_clearance,
        stop_pose=world.pose.tolist(),
        payload_on_cart=True,
        parked=parked,
        parking_margin_m=margin,
        errors=world.errors,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose a fresh output")
    plan = json.loads(a.probe.read_text(encoding="utf8"))["nav2"]
    report = execute(plan)
    print(report)
    a.out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf8"))
