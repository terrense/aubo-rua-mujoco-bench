"""Packaging cell. A sprung cover, split tote, two-layer stack, replacement and bridge lid."""
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from benchmark.transfer import assist
from benchmark.scenes import _bind
from .coop import movie, sequence, expand, CAM, DT
from baseline import Episode, yaw_deg
import oldcell as cell

Z, PICK, GOAL = cell.Z, cell.PICK, cell.GOAL
HINGES = ("F01", "F02")


def dwell(mask, seconds):
    """First tick index concluding an uninterrupted measured interval."""
    return assist.first(mask, int(round(seconds / DT)))


def ordered(*indices):
    return None not in indices and all(i < j for i, j in zip(indices, indices[1:]))


def hinge_trial(code, seed):
    """The spring is passive. Left gripper and lever contact physically support the cover."""
    gen = np.random.default_rng([seed, int(code[1:]), 916])
    inbound = code == "F02"
    x, y, yaw = gen.uniform([-.010, -.012, -7], [.010, .012, 7])
    pose = x + (GOAL if inbound else .035), y, yaw

    class Bin(assist.Trial):
        def __init__(self):
            self.raw, self.ctrl, self.poses = [], [], []
            m = assist.model()
            self.lever = m.geom("lever").id
            self.cover = m.geom("cover").id
            _bind(Episode.__init__, sample_pose=lambda *_: pose)(self, m, assist.ITEM, "direct", "clean", seed)

    s = Bin()
    events = [[0., "检查闭盖与货物"]]

    def label(name):
        events.append([round(s.d.time, 4), name])

    label("i10H 下压杠杆并持续撑盖")
    s.press()
    label("i5H 取台上物品" if inbound else "i5H 伸入箱内取件")
    for name in ("observe", "pick", "verify_grasp"):
        receipt = s.execute(dict(skill=name, arm="i5H", args=dict(camera=s.camera, retry=0)))
    if receipt["held"]:
        label("i5H 越过箱壁入箱" if inbound else "i5H 垂直提离并放稳至 B 台")
        if inbound:
            s.up(1, .223)
            target = [.035 + s.dx[1], s.cy[1]]
            s.move(1, [*target, Z + .223], angle=0.)
            s.move(1, [*target, s.center_z], 1.0)
            s.wait(.18)
            s.open(1)
            label("右臂退出闭盖空间")
            s.up(1)
            s.move(1, s.start[1])
        else:
            s.execute(dict(skill="deliver", arm="i5H", args={}))
    label("受控放下弹簧盖，检查稳态")
    s.press(True)
    s.wait(.42)
    # Contact and kinematic predicates, stored per 2 ms tick with lossless run-length coding.
    a, left, blocked, grip, touch, x, y, z, v, w, A, B, bad, omega = np.asarray(s.raw).T
    propped = (a >= 65) & (left == 2)
    closed = (np.abs(a) < 2) & (left == 0) & (np.abs(omega) < .1)
    at_a = (A == 1) & (np.abs(x - .035) < .015) & (np.abs(y) < .015)
    at_b = (B == 1) & (np.abs(x - GOAL) < .026) & (np.abs(y) < .022)
    quiet = (v < .015) & (w < .13) & (np.abs(z - s.center_z) < .006)
    raised = (A == 0) & (B == 0) & (z > .88)
    track = np.column_stack([propped, closed, at_a, at_b, quiet, raised & (x < .095),
                             raised & (x > .255), grip, touch, bad, blocked, (A == 0) & (B == 0)])
    evidence = dict(samples=sequence(track), maximum_deg=float(a.max()),
                    hold_s=round(float((propped & (grip == 1)).sum() * DT), 4),
                    final_m=s.d.qpos[-7:-4].tolist())
    return movie(s.poses, dict(item="018_microphone", x_y_yaw_deg=pose), events, evidence,
                 [0.03, 0., .86, 1.57, 83, -29])


def hinge_judge(code, e):
    propped, closed, a, b, quiet, above_bin, above_b, grip, touch, bad, hit, air = expand(e["samples"]).astype(bool).T
    src, dst, lift, cross = (a, b, above_bin, above_b) if code == "F01" else (b, a, above_b, above_bin)
    t0, t1 = dwell(propped, .2), dwell(grip & src, .10)
    t2, t3 = dwell(grip & lift, .10), dwell(grip & cross, .10)
    placed = dst & ~touch & quiet
    t4 = dwell(placed, .32)
    t5 = dwell(closed & placed, .20)
    return {
        "初态闭盖且物品在源区": len(closed) >= 250 and closed[:50].all() and src[50:80].all(),
        "撑盖后再夹持": ordered(t0, assist.first(touch), t1),
        "持续撑开且持物越过箱沿": ordered(t0, t1, t2, t3, t4) and propped[t0:t4+1].all()
                                      and grip[t1:t3+1].all() and not (air & ~grip)[t1:t4].any(),
        "货物稳放后合盖": ordered(t4, t5) and placed[-250:].all() and closed[-100:].all(),
        "无意外碰撞或夹盖": not (hit | bad).any(),
    }


# Each multi-part job has two freely simulated products. All lengths are in metres.
PACK = {
    "F03": ((.049, .028, .023), (.042, .031, .020)),
    "F04": ((.067, .041, .026), (.050, .033, .020)),
    "F05": ((.047, .030, .024), (.046, .028, .023)),
    "F06": ((.062, .034, .021), (.128, .117, .007)),
}
HEIGHT = .068
TEAL = ".12 .69 .58 1"
BLUE = ".14 .45 .95 1"
RED = ".90 .12 .08 1"
SAND = ".76 .52 .31 .78"


def _layout(code, seed):
    """Sample two poses with independent translations and rotations."""
    gen = np.random.default_rng([int(code[1:]), 3025, seed])
    init, targets = [], []
    for i, (_, _, half) in enumerate(PACK[code]):
        x, y, angle = gen.uniform([-.019, -.025, -19.], [.019, .025, 19.])
        if i == 1 and code == "F06":
            # The lid is longer and starts on the narrower B table.
            angle *= .45
        x += (0 if code == "F05" else PICK) if not i else GOAL
        init.append([x, y, Z + half + .0005, angle])
        target_x = (-.076 if not i else .076) if code == "F03" else (PICK if not i and code == "F05" else 0.)
        base = Z
        if i and code == "F04":
            base += 2 * PACK[code][0][2]
        if i and code == "F06":
            base += HEIGHT
        targets.append([target_x, 0., base + half])
    return init, targets


def _pack_model(code, seed):
    from benchmark.duopilot.station import _xml
    root, asset, b0 = _xml()
    w = root.find("worldbody")
    init, _ = _layout(code, seed)
    coll = dict(contype=1, conaffinity=7, condim=6, friction=".9 .005 .002")
    rim = .164 if code == "F03" else .107
    for i, sign in enumerate((-1, 1)):
        cell.box(w, [sign*rim, 0, Z+HEIGHT/2], [.007, .123, HEIGHT/2], SAND,
                 name="wall" + str(i), **coll)
        cell.box(w, [0, sign*.116, Z+HEIGHT/2], [rim-.007, .007, HEIGHT/2], SAND,
                 name="edge" + str(i), **coll)
    if code == "F03":
        cell.box(w, [0, 0, Z+HEIGHT/2], [.005, .109, HEIGHT/2], SAND, name="divider", **coll)
        for x, rgba in ((-.076, BLUE), (.076, TEAL)):
            cell.decor(w, [x, -.124, Z+.034], [.042, .0015, .013], rgba)
    elif code == "F05":
        for y in (-.08, .08):
            cell.decor(w, [PICK, y, Z+.0001], [.102, .002, .0001], RED)
        cell.decor(w, [0, -.124, Z+.034], [.066, .0015, .012], TEAL)
    for i, (half, pose) in enumerate(zip(PACK[code], init)):
        if i:
            b = cell.elem(w, "body", name="second")
            cell.elem(b, "freejoint", name="second_free")
        else:
            b = b0
        x, y, z, yaw = pose
        a = np.radians(yaw) / 2
        b.set("pos", cell.vec([x, y, z]))
        b.set("quat", cell.vec([np.cos(a), 0, 0, np.sin(a)]))
        color = TEAL if i else (RED if code == "F05" else BLUE)
        cell.box(b, [0, 0, 0], half, color, mass=.084, name=f"part{i}", **coll)
        if i and code == "F06":
            # A graspable handle built into the lid. The panel actually rests on both walls.
            cell.box(b, [0, 0, half[2]+.021], [.035, .024, .021], cell.GOLD,
                     name="handle", mass=.025, **coll)
        else:
            cell.box(b, [0, 0, half[2]+.00005], [.019, .012, .00005], ".93 .96 1 1",
                     mass=0, contype=0, conaffinity=0)
            for j, a in enumerate((.0025, .0012, .0018, .003, .001)):
                cell.box(b, [-.012+j*.006, 0, half[2]+.00018], [a, .008, .00004],
                         cell.NAVY, mass=0, contype=0, conaffinity=0)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if m.neq or m.nq != 30 or m.nu != 16:
        raise ValueError("need two free parts and two AUBO arms")
    return m


class Packers(Episode):
    """Use the archived jerk-limited AUBO servo layer, with two independently tracked free bodies."""

    def __init__(self, code, seed):
        self.code = code
        self.init, self.targets = _layout(code, seed)
        self.m = m = _pack_model(code, seed)
        self.d = d = mj.MjData(m)
        self.start = [np.array([PICK, 0, Z+.245]), np.array([GOAL-.02, 0, Z+.238])]
        self.p = [p.copy() for p in self.start]
        self.angle = [0., 0.]
        self.q = np.concatenate([np.r_[cell.ik(i, self.start[i]), cell.OPEN, cell.OPEN] for i in (0, 1)])
        self.kv = -m.actuator_biasprm[:, 2] / m.actuator_gainprm[:, 0]
        d.qpos[:16] = self.q
        d.ctrl[:] = self.q
        mj.mj_forward(m, d)
        self.jaws = [[m.geom(a+"_jaw"+str(j)+"_pad").id for j in (0, 1)] for a in cell.ARMS]
        self.geoms = {m.geom("part0").id: 0, m.geom("part1").id: 1}
        if code == "F06":
            self.geoms[m.geom("handle").id] = 1
        self.names = [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        self.walls = [m.geom("wall"+str(i)).id for i in (0, 1)]
        self.tables = [m.geom(s).id for s in ("cart", "table_A", "table_B")]
        self.steps = 0
        self.frames, self.raw, self.errors, self.picks = [], [], [], []
        self.events = [[0., "双件定位与箱内状态检查"]]
        self.wrench = np.zeros(6)
        self.wait(.3)

    def note(self, text):
        self.events.append([round(self.d.time, 4), text])

    def violation(self, name):
        if name not in self.errors:
            self.errors.append(name)

    def sensor(self):
        d = self.d
        contact = [set(), set()]
        force = [[0., 0.], [0., 0.]]
        stacked = False
        for k, (a,b) in enumerate(d.contact.geom):
            if a in self.geoms and b in self.geoms:
                stacked = True
                if self.code != "F04":
                    self.violation("products collided")
                continue
            if a in self.geoms:
                i, g = self.geoms[a], b
            elif b in self.geoms:
                i, g = self.geoms[b], a
            else:
                self.violation("fixture contact " + self.names[a] + "/" + self.names[b])
                continue
            contact[i].add(g)
            if g in self.jaws[i]:
                mj.mj_contactForce(self.m, d, k, self.wrench)
                force[i][self.jaws[i].index(g)] += max(0., float(self.wrench[0]))
            elif g not in self.tables:
                if not (self.code == "F06" and i and self.names[g] in {"wall0","wall1","edge0","edge1"}):
                    self.violation("unexpected load contact " + self.names[g])
        bits = []
        for i in range(2):
            p = d.qpos[16+i*7:23+i*7]
            v = d.qvel[16+i*6:22+i*6]
            hold = min(force[i]) > .1
            touch = any(g in contact[i] for g in self.jaws[i])
            stable = v[:3] @ v[:3] < .015**2 and v[3:] @ v[3:] < .13**2
            tgt = self.targets[i]
            in_zone = (abs(p[0]-tgt[0]) < .012 and abs(p[1]-tgt[1]) < .012 and abs(p[2]-tgt[2]) < .004
                       and abs(p[3]) > .999657325)
            if p[2] < Z - .04:
                self.violation("dropped product")
            bits += [hold, touch, stable, in_zone, p[2] > Z+.135, *[t in contact[i] for t in self.tables]]
        bits += [stacked, all(t in contact[1] for t in self.walls)]
        self.raw.append(bits)
        self.frames.append(d.qpos.copy())

    def pack(self, i):
        pos = self.d.qpos[16+i*7:23+i*7]
        p = np.round(pos[:3], 4)
        a = np.radians(round(yaw_deg(pos[3:]), 2))
        half = PACK[self.code][i]
        lid = self.code == "F06" and i
        dz = half[2]+.021 if lid else 0.
        p[2] += dz
        width = .024 if lid else half[1]
        operation = {
            "F03": ("蓝件放入左格", "绿件放入右格"),
            "F04": ("定位底件", "对中放置上件"),
            "F05": ("抽出红件退料", "补入绿件"),
            "F06": ("装入内件", "桥盖两侧箱沿"),
        }[self.code][i]
        arm = cell.ARMS[i]
        self.note(arm + (" 抓取盖板提手" if lid else " 抓取包装件"))
        self.picks.append(dict(arm=arm, center_m=p.tolist(), width_m=2*width, yaw_deg=float(np.degrees(a))))
        self.move(i, [*p[:2], Z+.18], angle=a)
        self.move(i, p, .95)
        self.wait(.08)
        self.ramp(.32, i, gap=width + cell.FINGER-.0048)
        self.wait(.16)
        if not all(row[8*i] for row in self.raw[-50:]):
            self.violation("no bilateral grasp")
            return False
        self.note(arm + " " + operation)
        self.up(i, .229)
        x, y, z = self.targets[i]
        self.move(i, [x, y, Z+.23], angle=0.)
        self.wait(.10)
        # Compensate actual relative slip just before lowering.
        slip = self.p[i] - self.d.qpos[16+i*7:19+i*7]
        self.move(i, np.array([x, y, z+.001])+slip, 1.0)
        self.wait(.12)
        self.open(i)
        self.up(i, .24)
        self.move(i, self.start[i], angle=0.)
        self.wait(.22)
        return True


def _multi(code, seed):
    s = Packers(code, seed)
    if s.pack(0):
        s.pack(1)
    s.note("检查脱手及最终接触关系")
    s.wait(.6)
    evidence = dict(samples=sequence(s.raw), errors=s.errors, grasps=s.picks, targets_m=s.targets,
                    final_poses=s.d.qpos[16:].reshape(2,7).tolist())
    return movie(s.frames, dict(products_xyz_yaw_deg=s.init), s.events, evidence,
                 [-.04, .0, .81, 1.61, 91, -34])


def _multi_judge(code, e):
    a = expand(e["samples"]).astype(bool)
    g0,t0,q0,goal0,up0,cart0,A0,B0, g1,t1,q1,goal1,up1,cart1,A1,B1,stack,both_rims = a.T
    # Each grasp must begin at its source and lift before gaining a destination.
    src0 = A0 if code == "F05" else cart0
    dst0 = cart0 if code == "F05" else A0
    dst1 = {"F04": stack & ~A1, "F06": both_rims & ~stack}.get(code, A1)
    left = dst0 & goal0 & ~t0 & q0
    right = dst1 & goal1 & ~t1 & q1
    p0 = dwell(g0 & src0, .08)
    p1 = dwell(g1 & B1, .08)
    h0 = dwell(g0 & up0, .10)
    h1 = dwell(g1 & up1, .10)
    l0, l1 = dwell(left, .20), dwell(right, .20)
    controls = ordered(p0, h0, l0) and ordered(p1, h1, l1)
    result = {
        "两件源位正确": len(a) >= 250 and (src0 & B1)[50:100].all(),
        "对应双指夹持后实际举升": controls and not ((up0 & ~g0) | (up1 & ~g1)).any(),
        "无夹具碰撞或掉落": not e["errors"],
        "两件均松开并稳放500ms": len(a) >= 250 and (left & right)[-250:].all(),
    }
    if code == "F03":
        result["分格装箱无相叠"] = l0 is not None and l1 is not None and not stack.any() and A0[-1] and A1[-1]
    if code == "F04":
        result["先装底件再叠放上件"] = ordered(l0,p1,l1) and stack[-250:].all() and not A1[-250:].any()
    if code == "F05":
        result["清空错件后再补件"] = ordered(l0,p1,l1) and dwell(cart0 & ~A0 & B1, .2) is not None
    if code == "F06":
        result["装完再封盒且盖板两侧支撑"] = ordered(l0,p1,l1) and both_rims[-250:].all() and not stack.any()
    return result


def run(code, seed):
    return hinge_trial(code, seed) if code in HINGES else _multi(code, seed)


def model(code, seed):
    return assist.model() if code in HINGES else _pack_model(code, seed)


def judge(code, evidence):
    return hinge_judge(code, evidence) if code in HINGES else _multi_judge(code, evidence)
