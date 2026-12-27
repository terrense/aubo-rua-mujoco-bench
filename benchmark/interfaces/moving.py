"""Independent simulated moving-stage interception. No vehicle, workshop or hardware transport."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .bench import extract_witness, SURFACE
from .gantry import BINDING, IDS, install, workspace
from .process import ProcessJudge, Witness
from ..scenes import _bind
from oldcell import (
    ITEMS,
    model_for,
    elem,
    box,
    decor,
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

SPEED = 0.049
START = -0.09
COLUMNS = [
    "time_s",
    "stage_y_m",
    "stage_v_m_s",
    "payload_y_m",
    "payload_v_m_s",
    "payload_z_m",
    "tool_y_m",
    "tool_v_m_s",
    "source_support",
    "giver_grip",
]
WARMUP = 90


def fixture(root):
    workspace(root)
    w = root.find("worldbody")
    for g in list(w.findall("geom")):
        if float(g.get("pos", "0 0 0").split()[0]) < -0.23:
            w.remove(g)
    for sign in (-1, 1):
        x = PICK + sign * 0.121
        decor(w, [x, 0, 0.654], [0.012, 0.241, 0.012], STEEL)
        decor(w, [x, 0, 0.667], [0.007, 0.241, 0.001], GOLD)
        for j in (-1, 1):
            decor(w, [x, j * 0.213, 0.32], [0.018, 0.018, 0.32], NAVY)
        for j in range(-10, 11):
            decor(
                w,
                [PICK + sign * 0.19, j * 0.02, 0.655],
                [0.016 if j % 5 == 0 else 0.009, 0.001, 0.002],
                GOLD,
            )
        decor(w, [PICK + sign * 0.19, 0, 0.644], [0.018, 0.218, 0.009], NAVY)
    table = elem(w, "body", name="stage", pos=[PICK, 0, 0])
    elem(table, "joint", type="slide", name="feed_y", axis=[0, 1, 0], range=[-0.125, 0.125])
    box(
        table,
        [0, 0, Z - 0.014],
        [0.164, 0.078, 0.014],
        ".24 .48 .59 1",
        name="deck",
        mass=1.4,
        contype=1,
        conaffinity=31,
    )
    for j in (-1, 1):
        decor(table, [0, j * 0.072, Z + 0.0004], [0.158, 0.002, 0.0004], GOLD)
    elem(root.find("actuator"), "velocity", joint="feed_y", name="feed_drive", kv=520)
    cam = w.find("camera[@name='detail']")
    cam.set("pos", "-.75 -.69 1.52")
    cam.set("xyaxes", ".921 -.39 0 .275 .648 .710")
    cam.set("fovy", "32")


def score(trace, readings):
    """Judge only from contact evidence and measured velocities at the same physics ticks."""
    judge = ProcessJudge(BINDING, "direct", DT, WARMUP * DT)
    run = longest = 0
    aligned = None
    index = 0
    for entry in trace:
        data = entry.copy()
        n = data.pop("ticks")
        if type(n) is not int or not 0 < n <= len(readings) - index:
            raise ValueError("invalid contact interval")
        w = Witness(**data)
        for _ in range(n):
            t, sy, sv, oy, ov, oz, ty, tv, support, grip = readings[index]
            index += 1
            if (
                abs(t - (index + WARMUP) * DT) > 1e-7
                or support != (w.support == "source")
                or grip != w.contact[IDS[0]][1]
            ):
                raise ValueError("unsynchronized evidence")
            judge.observe(w)
            moving = abs(sv - SPEED) < 0.004 and abs(ov - sv) < 0.004 and abs(tv - sv) < 0.004
            run = run + 1 if moving and grip and support and abs(ty - oy) < 0.004 else 0
            longest = max(longest, run)
            if run >= 40 and aligned is None:
                aligned = round(float(t), 6)
    if index != len(readings):
        raise ValueError("truncated evidence")
    grade = judge.grade(fixture_ok=aligned is not None and aligned < judge.events.get("giver", 0))
    grade.update(intercept_s=aligned, longest_moving_grip_s=round(longest * DT, 6))
    return grade


def run(follow, frame=None):
    item = next(i for i in ITEMS if i["object_id"] == "018_microphone")
    m = _bind(model_for, ARMS=IDS, add_arm=install, fixture=fixture)(item)
    if m.neq or m.nu != 13 or m.joint("feed_y").qposadr[0] != 0:
        raise RuntimeError("unexpected stage configuration")
    d = mj.MjData(m)
    z0 = Z + item["extents"][2] / 2
    dx = 0.24 * item["extents"][0]
    q = np.array([[-0.58, START, 1.11, 0, OPEN, OPEN], [0.46, 0, 1.11, 0, OPEN, OPEN]])
    d.qpos[0] = d.qpos[-6] = START
    d.qpos[1:13] = q.ravel()
    d.ctrl[1:] = q.ravel()
    mj.mj_forward(m, d)
    for j in range(WARMUP):
        d.ctrl[0] = SPEED * (j + 1) / WARMUP
        mj.mj_step(m, d)
    initial = d.qpos.copy()
    q[0, 1] = float(d.qpos[0])
    s = SimpleNamespace(d=d, center_z=z0, errors=[])
    pads = [{m.geom(f"{actor}_jaw{k}_pad").id for k in range(2)} for actor in IDS]
    payload = {m.geom(f"slice{k}").id for k in range(5)}
    support = {m.geom(k).id: k for k in ("deck", "table_A", "table_B", "floor")}
    readings = []
    trace = []
    digest = hashlib.sha256()

    def record():
        touch = set()
        for a, b in d.contact.geom:
            if a in payload or b in payload:
                touch.add(a if b in payload else b)
            elif not s.errors:
                s.errors.append("unexpected contact")
        if not s.errors and touch - set(support) - pads[0] - pads[1]:
            s.errors.append("unapproved payload contact")
        if d.qpos[-5] < Z - 0.06 and not s.errors:
            s.errors.append("payload dropped")
        if not s.errors and (
            np.any(d.ctrl[1:] < m.jnt_range[1:13, 0]) or np.any(d.ctrl[1:] > m.jnt_range[1:13, 1])
        ):
            s.errors.append("out-of-range target")
        s.grip = [pair <= touch for pair in pads]
        s.touch = [bool(pair & touch) for pair in pads]
        s.surf = next((name for idx, name in support.items() if idx in touch), "air")
        w = extract_witness(s, IDS, surfaces=dict(SURFACE, deck="source"))
        if not trace or trace[-1][1] != w:
            trace.append([1, w])
        else:
            trace[-1][0] += 1
        readings.append(
            [
                d.time,
                d.qpos[0],
                d.qvel[0],
                d.qpos[-6],
                d.qvel[-5],
                d.qpos[-5],
                d.qpos[2],
                d.qvel[2],
                s.surf == "deck",
                s.grip[0],
            ]
        )
        digest.update(d.ctrl)
        digest.update(d.qpos)

    def ramp(i, seconds, tip=None, gap=None, tracking=False):
        start = q.copy()
        if tip is not None:
            x, y, z = tip
            q[i, :3] = x + (2 * i - 1) * SHIFT, y, z + REACH
        if gap is not None:
            q[i, 4:] = gap
        count = round(seconds / DT)
        for u in np.linspace(1 / count, 1, count):
            target = start + (q - start) * u ** 3 * (10 + u * (-15 + 6 * u))
            if tracking:
                # Public stage encoder, with first-order feedforward for the lateral servo.
                target[0, 1] = (d.qpos[0] + d.qvel[0] * 165 / 4600) if follow else initial[0]
                q[0, 1] = target[0, 1]
            d.ctrl[0] = SPEED * np.clip((3.88 - d.time) / 0.18, 0, 1)
            d.ctrl[1:] = target.ravel()
            mj.mj_step(m, d)
            record()

    ramp(0, 1.23, [PICK - dx, 0, 0.91], tracking=True)
    ramp(0, 0.8, [PICK - dx, 0, z0], tracking=True)
    ramp(0, 0.10, tracking=True)
    ramp(0, 0.30, gap=item["sections"][1][0] / 2 + FINGER - 0.0047, tracking=True)
    ramp(0, 0.26, tracking=True)
    ramp(0, 0.42, [PICK - dx, 0, 0.825], tracking=True)
    if frame:
        from PIL import Image

        with mj.Renderer(m, width=1280, height=720) as r:
            r.update_scene(d, camera="detail")
            Image.fromarray(r.render()).save(frame)
    ramp(0, 0.48, [PICK - dx, 0, 0.91], tracking=True)
    # The same contact-based abort applies to either controller.
    if s.grip[0]:
        ramp(0, 1.8, [-dx, 0, 0.91])
        ramp(0, 0.95, [-dx, 0, z0 + 0.122])
        ramp(1, 1.45, [dx, 0, 0.93])
        ramp(1, 0.8, [dx, 0, z0 + 0.122])
        ramp(1, 0.10)
        ramp(1, 0.30, gap=item["sections"][3][0] / 2 + FINGER - 0.0047)
        ramp(1, 0.38)
        ramp(0, 0.24, gap=OPEN)
        ramp(0, 0.16)
        ramp(0, 0.8, [-dx, 0, 0.94])
        ramp(1, 0.85, [dx, 0, 0.93])
        ramp(1, 1.55, [GOAL + dx, 0, 0.93])
        ramp(1, 0.95, [GOAL + dx, 0, z0])
        ramp(1, 0.12)
        ramp(1, 0.24, gap=OPEN)
        ramp(1, 0.16)
        ramp(1, 0.80, [GOAL + dx, 0, 0.94])
        ramp(1, 0.55)
    else:
        ramp(0, 0.24, gap=OPEN)
        ramp(0, 0.32)
    evidence = [dict(ticks=n, **asdict(w)) for n, w in trace]
    values = np.array(readings, dtype=np.float64)
    grade = score(evidence, values)
    return (
        dict(
            grade=grade,
            initial_qpos=initial.tolist(),
            physics_ticks=len(values),
            evidence=evidence,
            final_xyz_wxyz=d.qpos[-7:].tolist(),
            ctrl_qpos_sha256=digest.hexdigest(),
            measured_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
        ),
        values,
    )


def audit(folder):
    report = json.loads((folder / "summary.json").read_bytes())
    records = report["records"]
    if (
        set(records) != {"follow", "frozen"}
        or report["columns"] != COLUMNS
        or report["period_s"] != DT
        or report["target_speed_m_s"] != SPEED
        or records["follow"]["initial_qpos"] != records["frozen"]["initial_qpos"]
    ):
        raise ValueError("reset drift")
    for key, r in records.items():
        with np.load(folder / (key + ".npz"), allow_pickle=False) as tape:
            values = tape["measured"]
        if (
            values.shape != (r["physics_ticks"], len(COLUMNS))
            or not np.isfinite(values).all()
            or hashlib.sha256(values.tobytes()).hexdigest() != r["measured_sha256"]
            or score(r["evidence"], values) != r["grade"]
            or r["grade"]["success"] != (key == "follow")
        ):
            raise ValueError("interception mismatch")
        print(key, r["grade"])


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.audit:
        return audit(args.audit)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    for key in ("follow", "frozen"):
        records[key], values = run(key == "follow", frame=out / (key + ".png"))
        np.savez_compressed(out / (key + ".npz"), measured=values)
    report = dict(
        engine="MuJoCo",
        version=mj.__version__,
        object_id="018_microphone",
        policy="scripted_stage_encoder",
        embodiment=BINDING.embodiment,
        target_speed_m_s=SPEED,
        period_s=DT,
        columns=COLUMNS,
        records=records,
    )
    (out / "summary.json").write_bytes(
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf8")
    )
    audit(out)


if __name__ == "__main__":
    main()
