"""A second simulated embodiment. Two independent XYZ-yaw gantries on the V1 tabletop."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from ..scenes import _bind
from .bench import SURFACE, extract_witness
from .roles import Binding
from .process import ProcessJudge
from oldcell import (
    ITEMS,
    model_for,
    elem,
    box,
    decor,
    fixture,
    STEEL,
    NAVY,
    GOLD,
    GOAL,
    PICK,
    Z,
    OPEN,
    SHIFT,
    FINGER,
    REACH,
    DT,
)
from baseline import sample_pose

IDS = ("rail_blue", "rail_gold")
BINDING = Binding("dual_cartesian_xyzyaw_v1", dict(zip(("giver", "receiver"), IDS)), {})


def install(root, name, base, angle):
    """Replace the entire articulated chain, retaining the calibrated jaw pair and workpieces."""
    i = IDS.index(name)
    side = 1 - 2 * i
    w = root.find("worldbody")
    motors = root.find("actuator")
    paint = GOLD if i else ".055 .36 .73 1"
    silver = ".53 .65 .74 1"
    y = -side * 0.277
    for x in (-0.77, 0.69):
        decor(w, [x, y, 0.68], [0.025, 0.025, 0.68], STEEL)
        decor(w, [x, y, 0.02], [0.05, 0.05, 0.02], NAVY)
        decor(w, [x, y - 0.026, 1.20], [0.022, 0.002, 0.031], paint)
    decor(w, [-0.04, y, 1.36], [0.757, 0.026, 0.027], silver)
    decor(w, [-0.04, y - 0.027, 1.36], [0.757, 0.001, 0.005], NAVY)
    decor(w, [-0.04, y - 0.027, 1.372], [0.757, 0.001, 0.003], paint)

    def motor(parent, label, axis, limits, kp, kv):
        jid = name + "_" + label
        b = elem(parent, "body", name=jid, gravcomp=1)
        elem(
            b,
            "joint",
            name=jid,
            type="hinge" if label == "yaw" else "slide",
            axis=axis,
            range=limits,
            armature=".002" if label == "yaw" else ".07",
        )
        elem(motors, "position", name=jid, joint=jid, kp=kp, kv=kv)
        return b

    carriage = motor(w, "x", [1, 0, 0], [-0.69, 0.61], 5200, 195)
    traverse = motor(carriage, "y", [0, 1, 0], [-0.098, 0.098], 4600, 165)
    lift = motor(traverse, "z", [0, 0, 1], [0.86, 1.17], 4600, 155)
    wrist = motor(lift, "yaw", [0, 0, 1], [-0.97, 0.97], 70, 1.7)
    attrs = dict(contype=2 << i, conaffinity=1 | (4 >> i))
    box(carriage, [0, y, 1.36], [0.050, 0.036, 0.035], paint, mass=0.19, **attrs)
    box(carriage, [0, y * 0.3, 1.366], [0.026, 0.17, 0.018], silver, mass=0.16, **attrs)
    box(traverse, [0, 0, 1.366], [0.044, 0.046, 0.048], paint, mass=0.17, **attrs)
    box(traverse, [0, 0, 1.315], [0.036, 0.037, 0.006], NAVY, mass=0.03, **attrs)
    box(lift, [0, 0, 0.306], [0.015, 0.015, 0.306], silver, mass=0.23, **attrs)
    box(lift, [0, 0, 0.608], [0.021, 0.021, 0.011], NAVY, mass=0.04, **attrs)
    elem(
        wrist,
        "geom",
        type="cylinder",
        size=[0.032, 0.024],
        pos=[0, 0, 0.024],
        rgba=paint,
        mass=0.14,
        **attrs,
    )
    return elem(wrist, "body", name=name + "_flange", quat=[0, 1, 0, 0]), []


def workspace(root):
    _bind(fixture, BASE=[])(root)
    cam = root.find("worldbody/camera[@name='detail']")
    cam.set("pos", "-.52 -1.82 1.52")
    cam.set("xyaxes", ".965 -.253 0 .071 .270 .960")
    cam.set("fovy", "34")


def run(route, seed=47, frame=None, *, reverse=False, object_id="018_microphone"):
    item = next(t for t in ITEMS if t["object_id"] == object_id)
    giver, receiver = (1, 0) if reverse else (0, 1)
    mapping = {"giver": IDS[giver], "receiver": IDS[receiver]}
    binding = Binding(BINDING.embodiment, mapping, {})
    surfaces = dict(SURFACE, cart="destination", table_B="source") if reverse else SURFACE
    target = PICK if reverse else GOAL
    m = _bind(model_for, ARMS=IDS, add_arm=install, fixture=workspace)(item)
    d = mj.MjData(m)
    z0 = Z + item["extents"][2] / 2
    s = SimpleNamespace(d=d, center_z=z0, errors=[])
    x, y, theta = sample_pose(item, seed)
    if reverse:
        x = GOAL + (x - PICK)
    yaw = np.deg2rad(theta)
    d.qpos[-7:-5] = x, y
    d.qpos[-4:] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
    q = np.array([[-0.58, 0, 1.11, 0, OPEN, OPEN], [0.46, 0, 1.11, 0, OPEN, OPEN]])
    d.qpos[:12] = q.ravel()
    d.ctrl[:] = q.ravel()
    mj.mj_forward(m, d)
    for _ in range(90):
        mj.mj_step(m, d)
    initial = d.qpos[-7:].tolist()
    judge = ProcessJudge(binding, route, m.opt.timestep, d.time)
    pads = [{m.geom(f"{actor}_jaw{j}_pad").id for j in range(2)} for actor in IDS]
    payload = {m.geom(f"slice{n}").id for n in range(5)}
    supports = {m.geom(label).id: label for label in ("cart", "table_A", "table_B", "floor")}
    digest = hashlib.sha256()
    peak = False

    def record():
        nonlocal peak
        touch = set()
        for a, b in d.contact.geom:
            if a in payload or b in payload:
                touch.add(a if b in payload else b)
            elif not s.errors:
                s.errors.append(f"unexpected collision {m.geom(a).name} / {m.geom(b).name}")
        s.touch = [bool(pair & touch) for pair in pads]
        s.grip = [pair <= touch for pair in pads]
        if touch - set(supports) - pads[0] - pads[1] and not s.errors:
            s.errors.append("unapproved object contact")
        s.surf = next((label for k, label in supports.items() if k in touch), "air")
        if np.any(d.ctrl < m.jnt_range[:12, 0]) or np.any(d.ctrl > m.jnt_range[:12, 1]):
            if "out-of-range target" not in s.errors:
                s.errors.append("out-of-range target")
        judge.observe(extract_witness(s, IDS, goal_x=target, surfaces=surfaces))
        digest.update(d.ctrl)
        digest.update(d.qpos)
        if "both" in judge.events and frame and not peak:
            from PIL import Image

            with mj.Renderer(m, width=1280, height=720) as r:
                r.update_scene(d, camera="detail")
                Image.fromarray(r.render()).save(frame)
            peak = True

    def ramp(i, seconds, pose=None, gap=None):
        start = q.copy()
        if pose is not None:
            xx, yy, zz, a = pose
            offset = (2 * i - 1) * SHIFT
            q[i, :4] = xx + offset * np.cos(a), yy + offset * np.sin(a), zz + REACH, a
        if gap is not None:
            q[i, 4:] = gap
        n = round(seconds / DT)
        for t in np.linspace(1 / n, 1, n):
            d.ctrl[:] = (start + (q - start) * t ** 3 * (10 + t * (-15 + 6 * t))).ravel()
            mj.mj_step(m, d)
            record()

    def pose(i, z, x0=0, y0=0, a=0):
        u = (2 * i - 1) * 0.24 * item["extents"][0]
        v = item["sections"][1 + 2 * i][1]
        return x0 + u * np.cos(a) - v * np.sin(a), y0 + u * np.sin(a) + v * np.cos(a), z, a

    def grasp(i):
        ramp(i, 0.30, gap=item["sections"][1 + 2 * i][0] / 2 + FINGER - 0.0047)
        ramp(i, 0.26)

    def release(i, x0=0):
        ramp(i, 0.12)
        ramp(i, 0.24, gap=OPEN)
        ramp(i, 0.16)
        ramp(i, 0.80, pose(i, 0.94, x0))

    ramp(giver, 0.55, pose(giver, 0.91, x, y, yaw))
    ramp(giver, 0.8, pose(giver, z0, x, y, yaw))
    ramp(giver, 0.10)
    grasp(giver)
    ramp(giver, 0.9, pose(giver, 0.91, x, y, yaw))
    ramp(giver, 1.8, pose(giver, 0.91))
    height = z0 + (0.122 if route == "direct" else 0)
    ramp(giver, 0.95, pose(giver, height))
    if route == "relay":
        release(giver)
    ramp(receiver, 1.45, pose(receiver, 0.93))
    ramp(receiver, 0.8, pose(receiver, height))
    ramp(receiver, 0.10)
    grasp(receiver)
    if route == "direct":
        release(giver)
    ramp(receiver, 0.85, pose(receiver, 0.93))
    ramp(receiver, 1.55, pose(receiver, 0.93, target))
    ramp(receiver, 0.95, pose(receiver, z0, target))
    release(receiver, target)
    ramp(receiver, 0.55)
    score = judge.grade(fixture_ok=not s.errors and not m.neq)
    return dict(
        embodiment=binding.embodiment,
        actors=binding.actors,
        policy="scripted_reset_pose",
        object_id=item["object_id"],
        seed=seed,
        initial_xyz_wxyz=initial,
        final_xyz_wxyz=d.qpos[-7:].tolist(),
        actuators=m.nu,
        equality_constraints=m.neq,
        physics_ticks=judge.ticks,
        period_s=m.opt.timestep,
        ctrl_qpos_sha256=digest.hexdigest(),
        grade=score,
    )


def matrix(out):
    report = out / "gantry_matrix.json"
    if report.exists():
        raise FileExistsError("choose an unused output directory")
    records = []
    totals = {}
    for reverse in (False, True):
        for route in ("direct", "relay"):
            name = ("reverse" if reverse else "forward") + "_" + route
            samples = [run(route, reverse=reverse, object_id=t["object_id"]) for t in ITEMS]
            for result in samples:
                result.update(
                    direction="reverse" if reverse else "forward", goal="cart" if reverse else "table_B"
                )
            records.extend(samples)
            totals[name] = sum(int(x["grade"]["success"]) for x in samples)
            print(name, totals[name], "/", len(samples), flush=True)
    data = dict(engine="MuJoCo", version=mj.__version__, success_counts=totals, records=records)
    report.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--matrix", action="store_true", help="both directions and both routes on all 11 objects"
    )
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.matrix:
        matrix(out)
        return
    report = out / "gantry.json"
    frame = out / "gantry.png"
    if report.exists() or frame.exists():
        raise FileExistsError("choose an unused output directory")
    samples = [run("direct", frame=frame), run("relay")]
    if not all(x["grade"]["success"] for x in samples):
        raise RuntimeError(samples)
    report.write_bytes((json.dumps(samples, indent=2) + "\n").encode("utf8"))
    print("Reproduced direct and relay on the 12-actuator gantry")


if __name__ == "__main__":
    main()
