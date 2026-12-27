"""A passive spring lid opened and held by the left AUBO while the right retrieves the load."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from benchmark.scenes import ITEMS, _bind
import oldcell as cell
from baseline import Episode
from oldcell import DT, Z, GOAL

ITEM = ITEMS["018_microphone"]
AXIS = np.array([-0.125, 0, 0.83])
SPAN = 0.292
ANGLE = np.deg2rad(73)


def model():
    def mount(root, arm, *args):
        wrist, names = cell.add_arm(root, arm, *args)
        if arm == cell.ARMS[1]:
            world = root.find("worldbody")
            # Insert a passive DOF after the sixteen driven arm DOFs, before the payload.
            lid = cell.elem(world, "body", name="spring_lid", pos=AXIS)
            cell.elem(
                lid,
                "joint",
                type="hinge",
                name="hinge",
                axis=[0, -1, 0],
                range=[0, 1.44],
                stiffness=0.19,
                damping=0.095,
                armature=0.001,
                solreflimit=[0.005, 1],
            )
            attr = dict(contype=1, conaffinity=7, friction=".42 .001 .0001")
            cell.box(
                lid,
                [SPAN / 2, 0, 0],
                [SPAN / 2, 0.118, 0.006],
                ".17 .59 .71 .70",
                name="cover",
                mass=0.135,
                **attr
            )
            cell.box(
                lid, [-0.056, 0, 0], [0.056, 0.075, 0.006], cell.GOLD, name="lever", mass=0.042, **attr
            )
            cell.elem(
                lid,
                "geom",
                type="cylinder",
                size=[0.011, 0.135],
                quat=[0.7071, 0.7071, 0, 0],
                rgba=cell.NAVY,
                mass=0.016,
                contype=0,
                conaffinity=0,
            )
            for sign in [-1, 1]:
                cell.box(world, [0.019, sign * 0.127, 0.765], [0.153, 0.008, 0.065], cell.STEEL, **attr)
                cell.decor(world, [AXIS[0], sign * 0.138, 0.83], [0.012, 0.005, 0.012], cell.GOLD)
            cell.box(world, [0.161, 0, 0.758], [0.006, 0.119, 0.058], ".35 .57 .64 .45", **attr)
        return wrist, names

    return _bind(cell.model_for, add_arm=mount)(ITEM)


class Trial(Episode):
    def __init__(self):
        self.raw = []
        self.ctrl = []
        self.poses = []
        m = model()
        self.lever = m.geom("lever").id
        self.cover = m.geom("cover").id
        _bind(Episode.__init__, sample_pose=lambda *_: (0.035, 0.0, 0.0))(
            self, m, ITEM, "direct", "clean", 11
        )

    def sensor(self):
        contacts = self.d.contact.geom
        load = set()
        left = set()
        blocked = False
        unsafe = False
        for a, b in contacts:
            if a >= self.prop or b >= self.prop:
                load.add(min(a, b))
            elif self.lever in (a, b) and (a in self.jaws[0] or b in self.jaws[0]):
                left.add(b if a == self.lever else a)
            elif self.cover in (a, b) and (a in self.jaws[1] or b in self.jaws[1]):
                blocked = True
            else:
                unsafe = True
        unsafe |= bool(load - set(self.jaws[1]) - set(self.support))
        self.grip = [set(pair) <= load for pair in self.jaws]
        self.touch = [bool(set(pair) & load) for pair in self.jaws]
        self.surf = next((self.support[c] for c in self.support if c in load), "air")
        for i in (0, 1):
            key = "grip" + str(i)
            self.counts[key] = self.counts.get(key, 0) + 1 if self.grip[i] else 0
        d = self.d
        x, y, z = d.qpos[-7:-4]
        self.raw.append(
            (
                np.rad2deg(d.qpos[16]),
                len(left),
                blocked,
                self.grip[1],
                self.touch[1],
                x,
                y,
                z,
                np.linalg.norm(d.qvel[-6:-3]),
                np.linalg.norm(d.qvel[-3:]),
                self.surf == "table_A",
                self.surf == "table_B",
                unsafe,
                d.qvel[16],
            )
        )
        self.ctrl.append(d.ctrl.copy())
        self.poses.append(d.qpos.copy())

    def press(self, release=False):
        # The right edge of the downward-facing fingertip follows the lever's upper face.
        def target(a):
            c, s = np.cos(a), np.sin(a)
            return AXIS + [-0.095 * c - 0.006 * s - 0.0125, 0, -0.095 * s + 0.006 * c + 0.003]

        if not release:
            self.ramp(0.32, 0, gap=0.007)
            self.move(0, target(0) + [0, 0, 0.05])
            self.move(0, target(0), 0.5)
        n = 650
        u = np.arange(1, n + 1) / n
        for v in u ** 3 * (10 + u * (-15 + 6 * u)):
            self.move(0, target((1 - v if release else v) * ANGLE), DT)
        self.wait(0.22)
        if release:
            self.up(0)
            self.wait(0.4)

    def probe(self):
        self.move(1, [0.072, 0, 0.893])
        for i in range(1, 42):
            self.move(1, [0.072, 0, 0.893 - i * 0.002], 0.025)
            if self.raw[-1][2]:
                break
        self.up(1)
        self.wait(0.5)

    def run(self, early):
        self.press()
        if early:
            self.press(True)
            self.probe()
        else:
            for action in ("observe", "pick", "verify_grasp", "deliver"):
                self.execute(dict(skill=action, arm="i5H", args=dict(camera=self.camera, retry=0)))
            self.press(True)
        return np.asarray(self.raw)


COLUMNS = "lid_deg left_pads blocked right_grip right_touch x y z speed spin table_A table_B collision hinge_speed".split()


def first(mask, ticks=1):
    # Require a continuous interval. Report the completion sample, zero-based.
    starts = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return next((int(a + ticks - 1) for a, b in starts if b - a >= ticks), None)


def grade(r):
    """Only read measurements. No commands, labels, policy results or simulator handles."""
    if r.ndim != 2 or r.shape[1] != len(COLUMNS) or not np.isfinite(r).all() or len(r) < 250:
        raise ValueError("invalid physical evidence")
    deg, left, blocked, grip, touch, x, y, z, v, w, A, B, bad, omega = r.T
    ticks = np.arange(len(r))
    propped = (deg >= 65) & (left == 2)
    closed = (np.abs(deg) < 2) & (left == 0) & (np.abs(omega) < 0.1)
    stable = (v < 0.015) & (w < 0.13)
    height = Z + ITEM["extents"][2] / 2
    placed = (
        stable
        & (B == 1)
        & (touch == 0)
        & (np.abs(x - GOAL) < 0.026)
        & (np.abs(y) < 0.022)
        & (np.abs(z - height) < 0.006)
    )
    held = (grip == 1) & (touch == 1)
    at_source = (A == 1) & (np.abs(x - 0.035) < 0.015) & (np.abs(y) < 0.015)
    opened = first(propped, 100)
    pick = first(held & at_source, 50)
    lift = first(held & (A == 0) & (B == 0) & (z > 0.88) & (x < 0.095), 50)
    clear = first(held & (x > 0.255) & (z > 0.88), 50)
    finished = first(placed, 250)
    impact = first(blocked == 1)
    marks = {
        "opened": opened,
        "grasped": pick,
        "raised": lift,
        "clear": clear,
        "delivered": finished,
        "obstructed": impact,
    }
    errors = []
    if not (closed[:50].all() and at_source[50:80].all()):
        errors.append("bad_reset")
    if bad.any():
        errors.append("unexpected_contact")
    if impact is not None:
        errors.append("right_hit_cover")
    if opened is None:
        errors.append("opening_not_sustained")
    if pick is None:
        errors.append("no_grasp_in_bin")
    if lift is None or clear is None:
        errors.append("no_extraction")
    if finished is None or not placed[-250:].all():
        errors.append("delivery_unstable")
    if not closed[-100:].all():
        errors.append("lid_not_released")
    milestones = [opened, pick, lift, clear, finished]
    if None not in milestones:
        if not opened < pick < lift < clear < finished:
            errors.append("wrong_sequence")
        first_touch = first(touch == 1)
        if first_touch <= opened or not propped[opened : clear + 1].all():
            errors.append("lost_lid_support")
        if (
            not held[pick : clear + 1].all()
            or ((A == 0) & (B == 0) & ~held & (ticks >= pick) & (ticks < finished)).any()
        ):
            errors.append("lost_payload")
    return dict(
        success=not errors,
        violations=errors,
        events_s={k: round((i + 1) * DT, 3) for k, i in marks.items() if i is not None},
        maximum_deg=round(float(deg.max()), 3),
        duration_s=round(len(r) * DT, 3),
        cover_contact_ms=int(blocked.sum() * 2),
        joint_hold_ms=int((propped & held).sum() * 2),
        final_m=np.round(r[-1, 5:8], 6).tolist(),
    )


def simulate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name, early in [("hold", False), ("release", True)]:
        trial = Trial()
        signals = trial.run(early)
        summary[name] = grade(signals)
        np.savez_compressed(folder / (name + ".npz"), signals=signals, ctrl=trial.ctrl, columns=COLUMNS)
    (folder / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    return summary


def audit(folder, render=False):
    summary = json.loads((folder / "summary.json").read_bytes())
    shots = []
    for name in ("hold", "release"):
        with np.load(folder / (name + ".npz")) as archive:
            signals, ctrl = archive["signals"], archive["ctrl"]
            if archive["columns"].tolist() != COLUMNS or grade(signals) != summary[name]:
                raise ValueError("evidence mismatch")
        # Reset once. Replay the saved actuator stream, never the recorded physical states.
        trial = Trial()
        if not np.array_equal(ctrl[: trial.steps], trial.ctrl):
            raise ValueError("initial state mismatch")
        for u in ctrl[trial.steps :]:
            trial.d.ctrl[:] = u
            mj.mj_step(trial.m, trial.d)
            trial.steps += 1
            trial.sensor()
        np.testing.assert_allclose(trial.raw, signals, atol=1e-7, rtol=1e-6)
        if render:
            idx = first(signals[:, 7] > 0.843) if name == "hold" else first(signals[:, 2] == 1)
            if idx is None:
                raise ValueError("missing key frame")
            shots.append(capture(trial, idx))
    if (
        not summary["hold"]["success"]
        or summary["release"]["success"]
        or "right_hit_cover" not in summary["release"]["violations"]
    ):
        raise ValueError("reference pair did not reproduce")
    if render:
        from PIL import Image

        Image.fromarray(np.hstack(shots)).save(folder / "pair.jpg", quality=94, subsampling=0)
    print(json.dumps(summary))


def capture(trial, idx):
    d = mj.MjData(trial.m)
    d.qpos[:] = trial.poses[idx]
    mj.mj_forward(trial.m, d)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [-0.035, 0, 0.849]
    cam.azimuth = 81
    cam.elevation = -17
    cam.distance = 0.73
    with mj.Renderer(trial.m, height=540, width=896) as renderer:
        renderer.update_scene(d, camera=cam)
        return renderer.render()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--audit", type=Path)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    if args.out:
        simulate(args.out)
    audit(args.out or args.audit, args.render)
