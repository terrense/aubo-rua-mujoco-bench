"""Industrial line reference cells. Every stroke is a position setpoint, never a state edit."""
from __future__ import annotations


from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj

DT = 0.002
INK = ".075 .145 .208 1"
STEEL = ".37 .48 .56 1"
WHITE = ".83 .9 .92 1"
GOLD = "1 .52 .054 1"
BLUE = ".035 .41 .9 1"
RED = ".98 .195 .095 1"
MINT = ".055 .78 .59 1"
GREY = ".19 .29 .36 1"
AXES = dict(x="1 0 0", y="0 1 0", z="0 0 1")


def vec(x):
    return " ".join(map(str, x))


def node(parent, kind, **kw):
    return ET.SubElement(parent, kind, {k: str(v) for k, v in kw.items()})


class Cell:
    """One independent model, additive slide coordinates in metres and hinge angles in radians."""

    def __init__(self, seed, task):
        self.seed = seed
        self.shift = ((seed * 137) % 101) / 50.5 - 1
        self.sign = -1 if (seed * 17) % 31 < 15 else 1
        self.instruction = task["goal"]
        self.root = root = ET.Element("mujoco", model=type(self).__name__)
        node(root, "compiler", angle="radian")
        node(
            root, "option", timestep=DT, integrator="implicitfast", cone="elliptic", gravity="0 0 -9.81"
        )
        default = node(root, "default")
        node(default, "geom", friction=".25 .002 .0001", solref=".006 1", solimp=".97 .995 .001")
        vis = node(root, "visual")
        node(vis, "global", offwidth=1440, offheight=900)
        node(vis, "headlight", ambient=".40 .42 .43", diffuse=".56 .55 .56")
        self.world = w = node(root, "worldbody")
        self.act = node(root, "actuator")
        node(w, "light", pos="-.4 -.3 1.55", dir=".23 .18 -1", cutoff=55, diffuse=".65 .65 .65")
        self.box(w, "floor", (0, 0, -0.055), (1.65, 1.65, 0.025), INK, solid=False)
        self.camera = "line"
        node(w, "camera", name=self.camera, pos="0 -.95 1.36", xyaxes="1 0 0 0 .79 .613", fovy=39)
        self.events = {}
        self.violations = []
        self.runlength = {}
        self.ticks = 0
        self.skills = {}
        self.build()
        self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mj.MjData(self.m)
        self._j = {self.m.joint(i).name: i for i in range(self.m.njnt)}
        self._u = {self.m.actuator(i).name: i for i in range(self.m.nu)}
        self._g = {self.m.geom(i).name: i for i in range(self.m.ngeom) if self.m.geom(i).name}
        mj.mj_forward(self.m, self.d)

    def box(self, parent, name, pos, half, color=STEEL, solid=True, mass=0, angle=0, **kw):
        attrs = dict(pos=vec(pos), size=vec(half), rgba=color, mass=mass, euler=vec((0, 0, angle)))
        if name:
            attrs.update(name=name)
        if not solid:
            attrs.update(contype=0, conaffinity=0)
        return node(parent, "geom", type="box", **attrs, **kw)

    def static(self, name, pos, half, color=STEEL, **kw):
        return self.box(self.world, name, pos, half, color, **kw)

    def mark(self, pos, half, color, angle=0):
        return self.box(self.world, None, pos, half, color, False, angle=angle)

    def track(self, center, half, axis="x", z=0.045):
        x, y = center
        a, b = half
        self.mark((x, y, z - 0.013), (a, b, 0.012), GREY)
        for s in [-1, 1]:
            if axis == "x":
                self.mark((x, y + s * (b - 0.007), z), (a, 0.004, 0.001), WHITE)
            else:
                self.mark((x + s * (a - 0.007), y, z), (0.004, b, 0.001), WHITE)

    def body(self, name, pos, half, color, mass=1.0, grav=False, **kw):
        b = node(self.world, "body", name=name, pos=vec(pos), gravcomp=int(grav))
        self.box(b, name, (0, 0, 0), half, color, mass=mass, **kw)
        return b

    def joint(self, b, name, axis, active=True, rot=False, damp=1.0, kp=2300.0, kv=85.0, **kw):
        node(
            b, "joint", name=name, type="hinge" if rot else "slide", axis=AXES[axis], damping=damp, **kw
        )
        if active:
            node(self.act, "position", name=name, joint=name, kp=kp, kv=kv)

    def label(self, b, z, half=0.028, color=WHITE):
        self.box(b, None, (0, 0, z + 0.001), (half, half * 0.69, 0.001), color, False)
        for i in range(-2, 3):
            self.box(
                b,
                None,
                (half * i * 0.28, 0, z + 0.0025),
                (half * 0.065, half * 0.46, 0.0007),
                INK,
                False,
            )

    def q(self, name):
        return float(self.d.qpos[self._j[name]])

    def v(self, name):
        return float(self.d.qvel[self._j[name]])

    def touching(self, a, b):
        x, y = self._g[a], self._g[b]
        for i, j in self.d.contact.geom:
            if (i == x and j == y) or (i == y and j == x):
                return True
        return False

    def pos(self, name):
        return self.d.geom_xpos[self._g[name]]

    def stable(self, *names, eps=0.012):
        return all(abs(self.v(n)) < eps for n in names)

    def dwell(self, name, ok, seconds=0.06):
        count = self.runlength[name] = self.runlength.get(name, 0) + 1 if ok else 0
        if count * DT >= seconds:
            self.event(name)

    def event(self, name):
        self.events.setdefault(name, round(self.ticks * DT, 4))

    def fail(self, why):
        if why not in self.violations:
            self.violations.append(why)

    def tick(self):
        mj.mj_step(self.m, self.d)
        self.ticks += 1
        self.sample()

    def move(self, advance, seconds, pause=0.19, **targets):
        idx = [self._u[k] for k in targets]
        old = self.d.ctrl[idx].copy()
        target = np.array(list(targets.values()))
        n = max(1, round(seconds / DT))
        for i in range(1, n + 1):
            t = i / n
            self.d.ctrl[idx] = old + (target - old) * (t * t * (3 - 2 * t))
            advance()
        for _ in range(round(pause / DT)):
            advance()

    def hold(self, advance, seconds):
        for _ in range(round(seconds / DT)):
            advance()

    def step(self, name, advance):
        if not isinstance(name, str) or name not in self.skills:
            return dict(status="rejected", detail="未知工位技能")
        if self.violations:
            return dict(status="rejected", detail="故障锁存")
        self.perform(name, advance)
        return dict(status="completed", sensors=self.observe())

    def grade(self):
        return dict(
            passed=bool(not self.violations and self.success()),
            events=dict(self.events),
            violations=list(self.violations),
            end_s=round(self.ticks * DT, 4),
            values={n: round(self.q(n), 7) for n in self._j},
        )
