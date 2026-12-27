"""Three simultaneous free bodies, three assigned lanes, one uninterrupted MuJoCo rollout."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .bench import SURFACE
from .gantry import BINDING, IDS, install, workspace
from .process import ProcessJudge, Witness
from ..scenes import _bind
from oldcell import ITEMS, DT, SHIFT, REACH, FINGER, OPEN, Z, GOAL, PICK, elem, decor, box, model_for

# Category, dimensions, source row, required destination row, display color.
SPACING = 0.092
BLOCKS = {
    "red": ((0.128, 0.028, 0.034), 0, 1, ".86 .09 .09 1"),
    "cyan": ((0.144, 0.036, 0.040), 1, -1, ".00 .68 .82 1"),
    "yellow": ((0.158, 0.042, 0.046), -1, 0, ".98 .68 .025 1"),
}
ORDER = ("red", "cyan", "yellow")
CASES = ("correct", "wrong_order", "wrong_lanes")


def build():
    """Reuse gantry kinematics and fingers. Replace the entire payload before compiling the MJCF."""

    def scene(xml):
        root = ET.fromstring(xml)
        w = root.find("worldbody")
        w.remove(w.find("body[@name='payload']"))
        assets = root.find("asset")
        assets.remove(assets.find("mesh[@name='source']"))
        for name, (dims, src, dst, color) in BLOCKS.items():
            h = dims[2]
            b = elem(w, "body", name=name, pos=[PICK, src * SPACING, Z + h / 2 + 0.0004])
            elem(b, "freejoint", name=name + "_free")
            box(
                b,
                [0, 0, 0],
                np.array(dims) / 2,
                color,
                name=name + "_shape",
                mass=np.prod(dims) * 520,
                contype=1,
                conaffinity=7,
            )
            for sign in (-1, 1):
                decor(w, [GOAL, dst * SPACING + sign * 0.038, Z + 0.0008], [0.137, 0.002, 0.0008], color)
                decor(w, [GOAL + sign * 0.135, dst * SPACING, Z + 0.0008], [0.002, 0.038, 0.0008], color)
            decor(w, [GOAL + 0.154, dst * SPACING, Z + 0.0008], [0.011, 0.033, 0.0008], color)
        for arm in IDS:
            w.find(".//joint[@name='" + arm + "_y']").set("range", "-.12 .12")
        cam = w.find("camera[@name='detail']")
        cam.set("pos", "-.045 -1.15 2.15")
        cam.set("xyaxes", "1 0 0 0 .769 .639")
        cam.set("fovy", "32")
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    compiler = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=scene))
    return _bind(model_for, ARMS=IDS, add_arm=install, fixture=workspace, mj=compiler)(ITEMS[0])


class BatchJudge:
    """Measure all three bodies on every tick. The controller schedule is private to the actor."""

    def __init__(self, m, d):
        self.track = {k: ProcessJudge(BINDING, "direct", DT, d.time) for k in BLOCKS}
        self.pad = {a: {m.geom(f"{a}_jaw{i}_pad").id for i in range(2)} for a in IDS}
        self.support = {m.geom(k).id: k for k in ("table_A", "table_B", "cart", "floor")}
        self.obj = {m.geom(k + "_shape").id: k for k in BLOCKS}
        self.q = {k: m.joint(k + "_free").qposadr[0] for k in BLOCKS}
        self.v = {k: m.joint(k + "_free").dofadr[0] for k in BLOCKS}
        self.faults = []
        self.initial = {k: d.qpos[j : j + 7].tolist() for k, j in self.q.items()}
        self.digest = hashlib.sha256()
        self.settle_count = {k: 0 for k in BLOCKS}
        self.first_stable = {}
        self.trace = {k: [] for k in BLOCKS}

    def flag(self, why):
        if why not in self.faults:
            self.faults.append(why)

    def tick(self, m, d):
        self.digest.update(d.ctrl)
        self.digest.update(d.qpos)
        if np.any(d.ctrl < m.jnt_range[:12, 0]) or np.any(d.ctrl > m.jnt_range[:12, 1]):
            self.flag("out-of-range target")
        contacts = {k: set() for k in BLOCKS}
        for a, b in d.contact.geom:
            if a in self.obj and b in self.obj:
                self.flag("block collision")
            elif a in self.obj or b in self.obj:
                body, other = (a, b) if a in self.obj else (b, a)
                contacts[self.obj[body]].add(other)
            else:
                self.flag("unexpected robot collision")
        for k, touch in contacts.items():
            if touch - set(self.support) - self.pad[IDS[0]] - self.pad[IDS[1]]:
                self.flag("unexpected block contact")
            surface = next((label for g, label in self.support.items() if g in touch), "air")
            j = self.q[k]
            x, y, z = d.qpos[j : j + 3]
            v = d.qvel[self.v[k] : self.v[k] + 6]
            quiet = v[:3] @ v[:3] < 0.015 ** 2 and v[3:] @ v[3:] < 0.13 ** 2
            z0 = Z + BLOCKS[k][0][2] / 2
            if z < Z - 0.06:
                self.flag("drop")
            pose = (
                abs(x - GOAL) < 0.026 and abs(y - SPACING * BLOCKS[k][2]) < 0.022 and abs(z - z0) < 0.006
            )
            aligned = abs(d.qpos[j + 3]) > np.cos(np.deg2rad(1.5))
            witness = Witness(
                contact={a: (bool(s & touch), s <= touch) for a, s in self.pad.items()},
                support=SURFACE.get(surface, "other"),
                lifted=bool(z > z0 + 0.035),
                settled_intermediate=False,
                settled_destination=bool(pose and quiet and aligned),
            )
            self.track[k].observe(witness)
            runs = self.trace[k]
            if not runs or runs[-1][1] != witness:
                runs.append([1, witness])
            else:
                runs[-1][0] += 1
            # Keep serialization orthogonal to category correctness.
            free = not any(pair[0] for pair in witness.contact.values())
            at_table = surface == "table_B" and free and quiet
            self.settle_count[k] = self.settle_count[k] + 1 if at_table else 0
            if self.settle_count[k] * DT >= 0.50:
                self.first_stable.setdefault(k, round(d.time, 6))

    def result(self, m, d):
        grades = {
            k: track.grade(fixture_ok=not self.faults and not m.neq) for k, track in self.track.items()
        }
        starts = {k: g["events"]["giver"] for k, g in grades.items() if "giver" in g["events"]}
        observed = sorted(starts, key=starts.get)
        order_ok = observed == list(ORDER)
        serial = len(observed) == len(ORDER) and all(
            self.first_stable.get(a, float("inf")) < starts[b] for a, b in zip(observed, observed[1:])
        )
        final = {k: d.qpos[j : j + 7].tolist() for k, j in self.q.items()}
        lanes = {
            k: next(
                (
                    n
                    for n, (_, _, row, _) in BLOCKS.items()
                    if abs(p[0] - GOAL) < 0.026 and abs(p[1] - row * SPACING) < 0.022
                ),
                None,
            )
            for k, p in final.items()
        }
        return dict(
            success=bool(order_ok and serial and all(g["success"] for g in grades.values())),
            order_ok=order_ok,
            serial_ok=serial,
            observed_order=observed,
            actual_lane=lanes,
            objects=grades,
            violations=self.faults,
            settled_B_s=self.first_stable,
            evidence={k: [dict(ticks=n, **asdict(w)) for n, w in runs] for k, runs in self.trace.items()},
            physics_ticks=self.track[ORDER[0]].ticks,
            period_s=DT,
            initial_xyz_wxyz=self.initial,
            final_xyz_wxyz=final,
            ctrl_qpos_sha256=self.digest.hexdigest(),
        )


def run(case, frame=None, detail=None):
    if case not in CASES:
        raise ValueError("unknown batch case")
    m = build()
    d = mj.MjData(m)
    q = np.array([[-0.58, 0, 1.11, 0, OPEN, OPEN], [0.46, 0, 1.11, 0, OPEN, OPEN]])
    d.qpos[:12] = q.ravel()
    d.ctrl[:] = q.ravel()
    mj.mj_forward(m, d)
    for _ in range(90):
        mj.mj_step(m, d)
    audit = BatchJudge(m, d)

    def render(path):
        from PIL import Image

        with mj.Renderer(m, width=1280, height=720) as r:
            r.update_scene(d, camera="detail")
            Image.fromarray(r.render()).save(path)

    def ramp(i, seconds, tip=None, gap=None):
        start = q.copy()
        if tip is not None:
            x, y, z = tip
            q[i, :3] = x + (2 * i - 1) * SHIFT, y, z + REACH
        if gap is not None:
            q[i, 4:] = gap
        n = round(seconds / DT)
        for t in np.linspace(1 / n, 1, n):
            d.ctrl[:] = (start + (q - start) * t ** 3 * (10 + t * (-15 + 6 * t))).ravel()
            mj.mj_step(m, d)
            audit.tick(m, d)

    def grasp(i):
        ramp(i, 0.3, gap=width / 2 + FINGER - 0.0047)
        ramp(i, 0.26)

    def release(i, tip):
        ramp(i, 0.12)
        ramp(i, 0.24, gap=OPEN)
        ramp(i, 0.16)
        ramp(i, 0.8, tip)

    order = ("cyan", "red", "yellow") if case == "wrong_order" else ORDER
    lanes = {k: b[2] for k, b in BLOCKS.items()}
    if case == "wrong_lanes":
        lanes["cyan"], lanes["yellow"] = lanes["yellow"], lanes["cyan"]
    for k in order:
        (length, width, height), src, _, _ = BLOCKS[k]
        dx = 0.24 * length
        source_y = src * SPACING
        target_y = lanes[k] * SPACING
        z0 = Z + height / 2
        ramp(0, 1.35, [PICK - dx, source_y, 0.91])
        ramp(0, 0.8, [PICK - dx, source_y, z0])
        ramp(0, 0.10)
        grasp(0)
        ramp(0, 0.9, [PICK - dx, source_y, 0.91])
        ramp(0, 1.8, [-dx, 0, 0.91])
        ramp(0, 0.95, [-dx, 0, z0 + 0.122])
        ramp(1, 1.45, [dx, 0, 0.93])
        ramp(1, 0.8, [dx, 0, z0 + 0.122])
        ramp(1, 0.10)
        grasp(1)
        if detail and k == order[1]:
            render(detail)
        release(0, [-dx, 0, 0.94])
        ramp(1, 0.85, [dx, 0, 0.93])
        ramp(1, 1.55, [GOAL + dx, target_y, 0.93])
        ramp(1, 0.95, [GOAL + dx, target_y, z0])
        release(1, [GOAL + dx, target_y, 0.94])
        ramp(1, 0.55)
    ramp(0, 1.5, [-0.54, 0, 0.94])
    ramp(1, 1.0, [0.50, 0, 0.94])
    if frame:
        render(frame)
    return audit.result(m, d)


def verify(report):
    """Rescore the archived evidence without invoking the actor or stepping the solver."""
    samples = report["records"]
    if set(samples) != set(CASES) or tuple(report["requested_order"]) != ORDER:
        raise ValueError("unexpected batch protocol")
    if len({x["ctrl_qpos_sha256"] for x in samples.values()}) != len(CASES):
        raise ValueError("counterexamples must be distinct actions")
    for name, row in samples.items():
        if row["initial_xyz_wxyz"] != samples["correct"]["initial_xyz_wxyz"] or row["period_s"] != DT:
            raise ValueError("reset mismatch")
        pickups = {}
        passing = []
        for k in BLOCKS:
            judge = ProcessJudge(BINDING, "direct", DT, 90 * DT)
            for entry in row["evidence"][k]:
                data = entry.copy()
                ticks = data.pop("ticks")
                if not isinstance(ticks, int) or not 0 < ticks <= 25115:
                    raise ValueError("invalid physical interval")
                w = Witness(**data)
                for _ in range(ticks):
                    judge.observe(w)
            grade = judge.grade(fixture_ok=not row["violations"])
            if judge.ticks != row["physics_ticks"] or grade != row["objects"][k]:
                raise ValueError("physical evidence differs for " + k)
            pickups[k] = grade["events"]["giver"]
            if grade["success"]:
                passing.append(k)
            x, y = row["final_xyz_wxyz"][k][:2]
            lane = next(
                (
                    c
                    for c, (_, _, r, _) in BLOCKS.items()
                    if abs(x - GOAL) < 0.026 and abs(y - r * SPACING) < 0.022
                ),
                None,
            )
            if lane != row["actual_lane"][k]:
                raise ValueError("lane mismatch")
        order = sorted(pickups, key=pickups.get)
        serial = all(row["settled_B_s"][a] < pickups[b] for a, b in zip(order, order[1:]))
        valid = serial and tuple(order) == ORDER and len(passing) == len(BLOCKS)
        if (
            order != row["observed_order"]
            or row["order_ok"] != (tuple(order) == ORDER)
            or serial != row["serial_ok"]
            or valid != row["success"]
            or valid != (name == "correct")
        ):
            raise ValueError("batch decision mismatch")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.audit:
        verify(json.loads((args.audit / "summary.json").read_bytes()))
        print("Verified 3 batch decisions and 9 body trajectories.")
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    records = {
        k: run(
            k,
            frame=out / (k + ".png") if k != "wrong_order" else None,
            detail=out / (k + "_second.png") if k != "wrong_lanes" else None,
        )
        for k in CASES
    }
    report = dict(
        engine="MuJoCo",
        version=mj.__version__,
        embodiment=BINDING.embodiment,
        policy="scripted_known_pose",
        requested_order=ORDER,
        spacing_m=SPACING,
        definitions=BLOCKS,
        records=records,
    )
    verify(report)
    (out / "summary.json").write_bytes(
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )
    for k, r in records.items():
        print(k, r["success"], r["observed_order"], r["actual_lane"], r["violations"])


if __name__ == "__main__":
    main()
