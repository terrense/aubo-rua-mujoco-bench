"""MuJoCo T-plug handoff, guarded insertion and fixture re-registration."""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from ..interfaces.gantry import IDS, install, workspace
from ..scenes import _bind
from oldcell import ITEMS, DT, SHIFT, REACH, FINGER, OPEN, Z, GOAL, PICK, elem, decor, box, model_for

RIM = Z + 0.060
HEAD = 0.019
STEM = 0.028
DX = 0.042
HALF = 0.020
CLEAR = 0.0015
SKY = ".14 .51 .74 1"
DARK = ".12 .20 .28 1"
GOLD = ".99 .52 .12 1"
BRIGHT = ".25 .96 .78 1"
METAL = ".68 .78 .82 1"
SHIFT_MM = (0, -9, -6, 6, 9)
MODES = ("guarded", "retry", "blind")
COLUMNS = (
    "time_s",
    "left_hold",
    "right_hold",
    "any_left",
    "any_right",
    "source",
    "rim",
    "x_error_m",
    "y_error_m",
    "depth_m",
    "angle_rad",
    "speed_m_s",
    "spin_rad_s",
    "peg_N",
    "seated_N",
    "forbidden",
    "tool_z_m",
    "tool_y_m",
    "bad_peg_contact",
)


def model(offset_mm):
    """The key and its handle form one free body. Nothing attaches it to a wrist."""
    y = offset_mm / 1000

    def scene(xml):
        root = ET.fromstring(xml)
        w = root.find("worldbody")
        w.remove(w.find("body[@name='payload']"))
        assets = root.find("asset")
        assets.remove(assets.find("mesh[@name='source']"))
        root.find("visual/map").set("znear", ".002")
        rigid = dict(contype=1, conaffinity=7)
        for i, side in enumerate((-1, 1)):
            box(
                w,
                [PICK + side * 0.059, 0, Z + 0.03],
                [0.018, 0.047, 0.03],
                SKY,
                name=f"rack{i}",
                **rigid,
            )
            decor(w, [PICK + side * 0.059, -0.047, Z + 0.047], [0.014, 0.001, 0.003], BRIGHT)

        # 24 x 18 mm rectangular stem passes through a 27 x 21 mm aperture.
        for i, sign in enumerate((-1, 1)):
            width = (0.092 - 0.012 - CLEAR) / 2
            length = (0.067 - 0.009 - CLEAR) / 2
            box(
                w,
                [GOAL + sign * (0.092 - width), y, Z + 0.03],
                [width, 0.067, 0.03],
                DARK,
                name=f"socket_x{i}",
                **rigid,
            )
            box(
                w,
                [GOAL, y + sign * (0.067 - length), Z + 0.03],
                [0.012 + CLEAR, length, 0.03],
                DARK,
                name=f"socket_y{i}",
                **rigid,
            )
            # These fiducials are rigidly attached to the stationary die.
            decor(w, [GOAL + sign * 0.076, y, RIM + 0.00005], [0.006, 0.051, 0.00005], BRIGHT)
            decor(w, [GOAL, y + sign * 0.048, RIM + 0.00005], [0.061, 0.001, 0.00005], SKY)
            for k in range(-4, 5):
                decor(
                    w,
                    [GOAL + sign * 0.086, y + 0.01 * k, RIM + 0.00005],
                    [0.004 if k == 0 else 0.002, 0.0007, 0.00005],
                    METAL,
                )
            for k in (-1, 1):
                elem(
                    w,
                    "geom",
                    type="cylinder",
                    pos=[GOAL + sign * 0.081, y + k * 0.059, RIM + 0.0004],
                    size=[0.004, 0.0004],
                    rgba=METAL,
                    contype=0,
                    conaffinity=0,
                )
        body = elem(w, "body", name="plug", pos=[PICK, 0, RIM + HEAD + 0.0002])
        elem(body, "freejoint", name="plug_free")
        box(body, [0, 0, 0], [0.074, HALF, HEAD], GOLD, name="handle", mass=0.092, **rigid)
        box(
            body,
            [0, 0, -HEAD - STEM / 2],
            [0.012, 0.009, STEM / 2],
            METAL,
            name="peg",
            mass=0.021,
            **rigid,
        )
        for side in (-1, 1):
            decor(body, [side * DX, 0, HEAD + 0.00006], [0.013, 0.018, 0.00006], DARK)
            decor(body, [side * DX, 0, HEAD + 0.00015], [0.002, 0.011, 0.00006], BRIGHT)
        decor(body, [0, 0, HEAD + 0.00006], [0.012, 0.009, 0.00006], METAL)
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    compiler = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=scene))
    return _bind(model_for, ARMS=IDS, add_arm=install, fixture=workspace, mj=compiler)(ITEMS[0])


class Cell:
    def __init__(self, offset_mm):
        m = self.m = model(offset_mm)
        self.d = d = mj.MjData(m)
        if m.nu != 12 or m.neq or m.opt.timestep != DT:
            raise RuntimeError("invalid press model")
        q = self.q = np.array([[-0.58, 0, 1.11, 0, OPEN, OPEN], [0.46, 0, 1.11, 0, OPEN, OPEN]])
        d.qpos[:12] = d.ctrl[:] = q.ravel()
        mj.mj_forward(m, d)
        self.pad = [{m.geom(f"{k}_jaw{i}_pad").id for i in range(2)} for k in IDS]
        self.source = {m.geom(f"rack{i}").id for i in range(2)}
        self.rim = {m.geom(f"socket_{k}{i}").id for i in range(2) for k in "xy"}
        self.handle, self.peg = [m.geom(k).id for k in ("handle", "peg")]
        self.marker = float(m.geom("socket_x0").pos[1])
        self.history, self.steps, self.frames, self.commands = [], [], [], []
        self.wrench = np.zeros(6)
        self.initial = d.qpos.copy()

    def step(self, target):
        m, d = self.m, self.d
        d.ctrl[:] = target
        mj.mj_step(m, d)
        # Contacts, poses and the logged reaction are evaluated at the same time.
        mj.mj_forward(m, d)
        touch = set()
        force = [0.0, 0.0]
        forbidden = False
        peg_touch = False
        for j, (a, b) in enumerate(d.contact.geom):
            if a in (self.handle, self.peg):
                a, b = b, a
            if b not in (self.handle, self.peg):
                forbidden = True
                continue
            touch.add(a)
            if a in self.rim:
                mj.mj_contactForce(m, d, j, self.wrench)
                force[int(b == self.handle)] += float(self.wrench[0])
            elif a not in self.source and a not in self.pad[0] and a not in self.pad[1]:
                forbidden = True
            elif b == self.peg:
                peg_touch = True
        l, r = self.pad
        x, y, z, qw = d.qpos[-7:-3]
        ang = 2 * np.arccos(min(1.0, abs(qw)))
        v = d.qvel[-6:]
        self.history.append(
            [
                d.time,
                l <= touch,
                r <= touch,
                bool(l & touch),
                bool(r & touch),
                bool(touch & self.source),
                bool(touch & self.rim),
                x - GOAL,
                y - self.marker,
                RIM + HEAD + STEM - z,
                ang,
                np.linalg.norm(v[:3]),
                np.linalg.norm(v[3:]),
                *force,
                forbidden,
                d.qpos[8] - REACH,
                d.qpos[7],
                peg_touch,
            ]
        )
        self.commands.append(d.ctrl.copy())
        self.frames.append(d.qpos.copy())
        return force[0] + force[1]

    def ramp(self, arm, sec, pose=None, gap=None, guard=None):
        q = self.q
        base = q.copy()
        if pose is not None:
            x, y, z = pose
            side = 2 * arm - 1
            q[arm, :3] = x + side * (SHIFT + DX), y, z + REACH
        if gap is not None:
            q[arm, 4:] = gap
        n = round(sec / DT)
        if np.any(q.ravel() < self.m.jnt_range[:12, 0]) or np.any(q.ravel() > self.m.jnt_range[:12, 1]):
            raise ValueError("target outside travel")
        for u in np.linspace(1 / n, 1, n):
            cmd = base + (q - base) * (u ** 3 * (10 + u * (-15 + 6 * u)))
            normal = self.step(cmd.ravel())
            if guard is not None and normal >= guard:
                q[:] = cmd
                return float(normal)
        return None

    def note(self, name, **fields):
        self.steps.append(dict(t=round(self.d.time, 5), name=name, **fields))

    def transfer(self):
        ramp = self.ramp
        gap = HALF + FINGER - 0.0047
        ramp(0, 0.20)
        ramp(0, 0.62, (PICK, 0, 0.93))
        ramp(0, 0.80, (PICK, 0, RIM + HEAD))
        ramp(0, 0.12)
        ramp(0, 0.30, gap=gap)
        ramp(0, 0.20)
        self.note("grip_source")
        ramp(0, 0.85, (PICK, 0, 0.925))
        ramp(0, 1.9, (0, 0, 0.925))
        ramp(1, 1.50, (0, 0, 0.925))
        ramp(1, 0.30, gap=gap)
        ramp(1, 0.22)
        self.note("handoff")
        ramp(0, 0.30, gap=OPEN)
        ramp(0, 0.60, (0, 0, 0.976))
        ramp(1, 1.80, (GOAL, 0, 0.925))
        ramp(1, 0.85, (GOAL, 0, 0.821))
        self.note("approach")

    def read_marker(self):
        """Idealized local sensor channel, exposed only by an explicit fixture read."""
        return round(self.marker, 3)

    def run(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.transfer()
        y = 0.0
        for attempt in range(2):
            self.ramp(1, 0.42, (GOAL, y, 0.813))
            force = self.ramp(1, 0.90, (GOAL, y, 0.804), guard=12.0 if mode == "blind" else 1.8)
            if force is None:
                force = self.ramp(1, 0.90, (GOAL, y, RIM + HEAD + 0.0032), guard=12.0)
            if force is None:
                self.ramp(1, 0.20)
                self.note("release", requested_y_mm=round(y * 1000, 2))
                self.ramp(1, 0.26, gap=OPEN)
                self.ramp(1, 0.60, (GOAL, y, 0.94))
                break
            self.note("load_trip", normal_N=round(force, 4))
            if mode == "blind" or attempt:
                break
            self.ramp(1, 0.47, (GOAL, y, 0.830))
            # Simulated fiducial reader, quantized to a millimetre. No ground-truth object pose.
            if mode == "guarded":
                y = self.read_marker()
                self.note("register", fiducial_y_mm=round(y * 1000))
            else:
                self.note("repeat_old_target")
            self.ramp(1, 0.40, (GOAL, y, 0.830))
        return np.asarray(self.history)
