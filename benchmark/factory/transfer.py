"""Twin electromagnetic gantries. Coils couple only after a real pad contact.
The payload is a convex solid on an instrumented steel cassette, not a free loose part.
"""
import math
import numpy as np
import mujoco as mj
from xml.etree.ElementTree import Element, SubElement, tostring

DESCRIPTIONS = [
    ("跨沟空中换手", "从西区提箱，在沟上方交给东臂，放至东区。", "两臂独持之间有连续悬空共持且东区稳定。", "抛接、借支撑、跳过共持。"),
    ("转台换向上料", "放到中央转台，撤离后分度90度，换臂接取。", "由台面带动实物旋转，东侧以纵向落座。", "空转转台或物体朝向错误。"),
    ("双端同步越梁", "两臂从两端同步吊起长托具，越过中部门槛。", "起升、过梁和落座前保持双端吸合且倾角受限。", "单端带载或擦碰门槛。"),
    ("托盘叠码", "把工件盒叠放在东侧独立的底座托盘上。", "底座未移，盒在底座上静置。", "落在台面、错层、挤走底座。"),
    ("拆垛取底件", "先把压在目标盒上的周转盖移至北侧暂存，再将底件送到东区。", "上盖已隔离，目标件被独立取出，二者都稳定。", "盖子掉落、同时提走两层。"),
    ("低顶料架抽取", "沿导轨平抽出西侧货架，再举升运至东区。", "低位出架，脱离架口后举升并交付。", "在架内强行起吊、碰顶。"),
    ("双面读码分流", "在中央悬停，正反两面分别朝向扫码头。按读回的码送往南区或北区。", "两次不同朝向的驻留并按工单分区。", "漏读、放错区。"),
    ("双工位换箱", "把东侧空盒和西侧满盒对调。中间有一处缓存位，不许两盒相撞。", "两只独立刚体完成互换并都静置。", "只换一件或两件相撞。"),
    ("无夹持靠尺齐边", "吸附禁用，使用推头将工件沿台面向北推至实体靠尺，再退开。", "有推头接触、靠尺接触和脱离，物品留在容差内。", "抬起、未对齐或未撤头。"),
    ("包装落冲检测", "将工件送到中央试验垫上方，从规定高度释放，退开并待其静止。", "在规定落高自由下落，满足触垫前速度、冲击与落区条件。", "轻放、超高释放、漏检冲击。"),
]
TASKS = {
    f"A{i:02d}": dict(zip(("title", "goal", "success", "failure"), v))
    for i, v in enumerate(DESCRIPTIONS, 1)
}
BLUE = ".14 .51 .94 1"
GOLD = "1 .52 .11 1"
DARK = ".13 .20 .28 1"
SILVER = ".68 .78 .82 1"
GREEN = ".08 .71 .60 1"
DT = 0.002
SEP = 0.071
TAB = 0.048
MOVE = 0.161
START = -0.302
END = 0.302
PAD = 0.01
MID = 0.0


def vec(values):
    return " ".join(f"{float(x):.9g}" for x in np.ravel(values))


def box(parent, name, xyz, h, color, kind=1, **kw):
    return SubElement(
        parent,
        "geom",
        type="box",
        name=name,
        pos=vec(xyz),
        size=vec(h),
        rgba=color,
        contype=str(kind),
        conaffinity=str(kind),
        **kw,
    )


def scene(task, asset, source, seed, visual=False):
    item, verts, faces = asset
    root = Element("mujoco", model="dual magnetic pallet")
    SubElement(root, "compiler", angle="radian")
    SubElement(
        root, "option", timestep=".002", integrator="implicitfast", cone="elliptic", iterations="28"
    )
    defaults = SubElement(root, "default")
    SubElement(defaults, "geom", solref=".006 1", solimp=".97 .99 .001", friction=".82 .005 .0001")
    visualset = SubElement(root, "visual")
    SubElement(visualset, "global", offwidth="1440", offheight="900")
    SubElement(visualset, "map", znear=".002")
    assets = SubElement(root, "asset")
    SubElement(assets, "mesh", name="load", vertex=vec(verts), face=vec(faces))
    if visual:
        from .assets import surface_mesh

        v, f = surface_mesh(item["id"])
        SubElement(assets, "mesh", name="outer", vertex=vec(v), face=vec(f))
    w = SubElement(root, "worldbody")
    SubElement(w, "light", pos="-.5 -.4 1.5", dir=".2 .15 -1", diffuse=".78 .81 .85")
    motors = SubElement(root, "actuator")
    eq = SubElement(root, "equality")
    for i, sign in enumerate((-1, 1)):
        clr = (BLUE, GOLD)[i]
        y = sign * 0.34
        box(w, "rail%d" % i, (0, y, 0.44), (0.516, 0.018, 0.019), SILVER, 0)
        for side in (-1, 1):
            box(w, f"leg{i}{side}", (side * 0.504, y, 0.182), (0.014, 0.018, 0.26), DARK, 0)
        b = SubElement(w, "body", name=f"head{i}", gravcomp="1")
        SubElement(b, "inertial", mass=".38", diaginertia=".00064 .00064 .0007", pos="0 0 .01")
        for j, axis in enumerate(("1 0 0", "0 1 0", "0 0 1", "0 0 1")):
            name = f"servo{i}{j}"
            SubElement(
                b,
                "joint",
                type="hinge" if j == 3 else "slide",
                name=name,
                axis=axis,
                damping=".01" if j == 3 else "1",
                armature=".002" if j == 3 else ".01",
            )
            SubElement(
                motors,
                "position",
                joint=name,
                kp="90" if j == 3 else "8500",
                kv="1.3" if j == 3 else "110",
            )
        if task == "A09" and i == 0:
            box(b, "tool0", (0, 0, 0.015), (0.085, 0.008, 0.015), BLUE)
        else:
            SubElement(
                b, "geom", name=f"tool{i}", type="cylinder", pos="0 0 .009", size=".013 .009", rgba=DARK
            )
        box(b, f"coil{i}", (0, 0, 0.039), (0.017, 0.017, 0.019), clr, 0)
        box(b, f"guide{i}", (0, 0, 0.160), (0.008, 0.008, 0.102), SILVER, 0)
        box(b, f"label{i}", (0, -0.017, 0.038), (0.01, 0.001, 0.003), DARK, 0)
    if task == "A02":
        ring = SubElement(w, "body", name="turntable", pos="0 0 .021")
        SubElement(ring, "joint", name="phase", type="hinge", axis="0 0 1", damping=".05")
        SubElement(ring, "geom", type="box", size=".105 .053 .011", rgba=GREEN, name="rotor", mass="1")
        SubElement(motors, "position", joint="phase", kp="30", kv="1.25")
        for sign in (-1, 1):
            box(ring, f"lip{sign}", (0, 0.056 * sign, 0.019), (0.094, 0.003, 0.008), GOLD)
    if task == "A01":
        for i, x in enumerate((START, END)):
            box(w, f"bench{i}", (x, 0, -0.04), (0.171, 0.315, 0.04), SILVER)
    else:
        box(w, "table", (0, 0, -0.04), (0.51, 0.316, 0.04), SILVER)
    box(w, "floor", (0, 0, -0.295), (1.8, 1.4, 0.01), DARK)
    if task == "A03":
        box(w, "sill", (0, 0, 0.048), (0.024, 0.31, 0.048), GOLD)
    if task == "A06":
        for i, sign in enumerate((-1, 1)):
            box(w, f"roof{i}", (-0.335, sign * 0.052, 0.096), (0.146, 0.032, 0.006), BLUE)
            box(w, f"side{i}", (-0.335, sign * 0.081, 0.047), (0.146, 0.008, 0.047), DARK)
    if task == "A07":
        box(w, "reader", (0, 0.17, 0.155), (0.044, 0.022, 0.035), DARK)
        box(w, "laser", (0, 0.147, 0.155), (0.039, 0.001, 0.003), GREEN, 0)
    if task == "A09":
        box(w, "stop", (0, 0.187, 0.019), (0.23, 0.008, 0.019), GOLD)
    if task == "A10":
        box(w, "loadcell", (0, 0, 0.009), (0.14, 0.13, 0.009), GREEN)
    for j, (x, y) in enumerate([(END, 0), (START, 0), (0, 0.182), (END, 0.178), (END, -0.178)]):
        if j >= 2 and task not in ("A05", "A07", "A08"):
            continue
        for u in (-1, 1):
            box(
                w,
                f"mark{j}_{u}",
                (x + 0.104 * u, y, 0.0002),
                (0.002, 0.064, 0.0002),
                GREEN if j != 4 else GOLD,
                0,
            )
            box(
                w,
                f"edge{j}_{u}",
                (x, y + 0.064 * u, 0.0002),
                (0.104, 0.002, 0.0002),
                GREEN if j != 4 else GOLD,
                0,
            )
    sx, sy, _ = source
    boxes = [source]
    if task == "A04":
        boxes.append((END, 0, PAD))
    if task == "A05":
        boxes.append((sx, sy, 0.106))
    if task == "A08":
        boxes.append((END, 0, PAD))
    for k, pos in enumerate(boxes):
        obj = SubElement(w, "body", name=f"tray{k}", pos=vec(pos))
        SubElement(obj, "freejoint", name=f"part{k}")
        box(obj, f"base{k}", (0, 0, 0), (0.094, 0.05, PAD), DARK if k == 0 else GREEN, mass=".18")
        for i, sign in enumerate((-1, 1)):
            box(obj, f"tab{k}_{i}", (sign * SEP, 0, 0.029), (0.018, 0.026, 0.019), SILVER, mass=".028")
            box(
                obj,
                f"stripe{k}_{i}",
                (sign * SEP, -0.026, 0.028),
                (0.012, 0.001, 0.004),
                (BLUE, GOLD)[i],
                0,
                mass="0",
            )
            SubElement(
                eq,
                "weld",
                name=f"join{i}_{k}",
                body1=f"head{i}",
                body2=f"tray{k}",
                active="false",
                solref=".012 1" if task == "A03" else ".005 1",
                torquescale=".16",
            )
        if k == 0:
            z = PAD + (float(np.max(verts[:, 2])) - float(np.min(verts[:, 2]))) / 2
            SubElement(
                obj,
                "geom",
                name="cargo",
                type="mesh",
                mesh="load",
                mass=str(item["mass_kg"]),
                pos=vec((0, 0, z)),
                rgba=GOLD if not visual else "0 0 0 0",
            )
            if visual:
                SubElement(
                    obj,
                    "geom",
                    name="skin",
                    type="mesh",
                    mesh="outer",
                    mass="0",
                    contype="0",
                    conaffinity="0",
                    pos=vec((0, 0, z)),
                    rgba=GOLD,
                )
        if task == "A05" and not k:
            for i in (-1, 1):
                for side in (-1, 1):
                    box(
                        obj,
                        f"post{i}_{side}",
                        (i * 0.044, 0.040 * side, 0.047),
                        (0.007, 0.006, 0.039),
                        GOLD,
                        mass=".005",
                    )
    return mj.MjModel.from_xml_string(tostring(root, encoding="unicode"))


PI = math.pi
ACTIONS = {
    "latch_left": "西臂移到满盒左端，靠实后吸合。",
    "latch_right": "东臂吸合满盒右端。",
    "lift": "升起所有已吸合的工装。",
    "to_mid": "水平运至中央。",
    "to_east": "水平运至东侧工位。",
    "to_west": "水平运至西侧工位。",
    "to_north": "水平运至东北分区。",
    "to_south": "水平运至东南分区。",
    "to_buffer": "水平运至北侧缓存位。",
    "off_left": "西端退磁并收回。",
    "off_right": "东端退磁并收回。",
    "lower": "降至当前工位承托面。",
    "turn": "中央转台旋转九十度。",
    "grip_lid": "东臂吸合上盖或空盒。",
    "pull": "低位水平抽出料架。",
    "inspect_a": "旋转至第一读码姿态并驻留。",
    "inspect_b": "旋转至对侧读码姿态并驻留。",
    "straight": "恢复长轴朝向。",
    "approach": "推头下探至物品南侧。",
    "push": "沿 Y 向北低速进给。",
    "retract": "推头向南退开。",
    "drop_test": "当前吸合载荷原位退磁，记录冲击。",
    "settle": "保持指令，等待稳定传感器。",
}
SCRIPTS = {
    "A01": "latch_left lift to_mid latch_right off_left to_east lower off_right",
    "A02": "latch_left lift to_mid lower off_left turn latch_right lift to_east lower off_right",
    "A03": "latch_left latch_right lift to_east lower off_left off_right",
    "A04": "latch_left lift to_east lower off_left",
    "A05": "grip_lid lift to_buffer lower off_right latch_left lift to_east lower off_left",
    "A06": "latch_left pull lift to_east lower off_left",
    "A07": "latch_left lift to_mid inspect_a inspect_b straight lane lower off_left",
    "A08": "grip_lid lift to_buffer lower off_right latch_left lift to_east lower off_left grip_lid lift to_west lower off_right",
    "A09": "approach push retract",
    "A10": "latch_left lift to_mid drop_test",
}
ROUTES = {
    "A01": "lift dual right east",
    "A02": "indexed right east",
    "A03": "paired transit east",
    "A04": "lift stacked",
    "A05": "isolated lift east",
    "A06": "extracted lift east",
    "A07": "front rear routed",
    "A08": "buffer east swapped",
    "A09": "pushed datum clear",
    "A10": "fall impact settled",
}


def asset_for(object_id):
    from .assets import catalog, mesh

    item = next(t for t in catalog() if t["id"] == object_id)
    v, f = mesh(object_id)
    return item, v, f


class Cell:
    def __init__(self, task, seed, object_id, visual=False, asset=None):
        self.task = task
        self.asset = asset if asset is not None else asset_for(object_id)
        self.item = self.asset[0]
        rng = np.random.default_rng(seed)
        x = float(START + rng.uniform(-0.018, 0.018))
        y = float(rng.uniform(-0.024, 0.024)) if task != "A06" else float(rng.uniform(-0.003, 0.003))
        if task == "A09":
            x = float(rng.uniform(-0.022, 0.022))
            y = float(rng.uniform(-0.163, -0.103))
        self.source = (x, y, PAD)
        self.lane = int(rng.choice([-1, 1]))
        self.m = m = scene(task, self.asset, self.source, seed, visual)
        self.d = d = mj.MjData(m)
        self.pair = task in ("A04", "A05", "A08")
        self.targets = np.array([[-0.416, -0.23, 0.237, 0.0], [0.416, -0.23, 0.237, 0.0]])
        d.qpos[:8] = d.ctrl[:8] = self.targets.reshape(-1)
        self.attached = [None, None]
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.lookat[:] = [0, 0, 0.055]
        self.cam.elevation = -38.0
        self.cam.azimuth = 79.0
        self.cam.distance = 1.05
        self.camera = self.cam
        self.history = []
        self.errors = []
        self.events = {}
        self.counts = {}
        self.contact = set()
        self.worst_down = 0.0
        self.impact = 0.0
        self.lift_height = 0.0
        self.num = 0
        self.ids = [m.geom(i).name for i in range(m.ngeom)]
        self.geoms = [int(v) for v in m.geom_bodyid]
        self.obj_ids = [m.body(f"tray{k}").id for k in range(1 + int(self.pair))]
        self.joints = [[m.eq(f"join{i}_{k}").id for k in range(1 + int(self.pair))] for i in (0, 1)]
        self.addr = m.joint("part0").qposadr[0]
        self.veladdr = m.joint("part0").dofadr[0]
        self.instruction = TASKS[task]["goal"] + "满盒内为" + self.item["label"] + "。待放稳再结束。"
        allowed = set(SCRIPTS[task].split()) | {"settle"}
        if "lane" in allowed:
            allowed.update(("to_north", "to_south"))
            allowed.remove("lane")
        if task == "A10":
            allowed.update(("lower", "off_left"))
        if task == "A02":
            allowed.update(("off_right", "latch_left", "off_left"))
        if task == "A01":
            allowed.update(("off_right", "latch_right"))
        self.skills = {k: ACTIONS[k] for k in sorted(allowed)}
        for _ in range(100):
            self.tick()

    def pos(self, k=0):
        return self.d.qpos[self.addr + k * 7 : self.addr + k * 7 + 3]

    def yaw(self, k=0):
        a = self.addr + k * 7
        q = self.d.qpos[a + 3 : a + 7]
        return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    def flag(self, key, ok, n=1):
        if key in self.events:
            return
        v = self.counts.get(key, 0) + 1 if ok else 0
        self.counts[key] = v
        if v >= n:
            self.events[key] = round(float(self.d.time), 4)

    def fail(self, reason):
        if reason not in self.errors:
            self.errors.append(reason)

    def has(self, u, v):
        return (u, v) in self.contact or (v, u) in self.contact

    def tick(self):
        d = self.d
        mj.mj_step(self.m, d)
        self.num += 1
        x, y, z = self.pos()
        self.lift_height = max(self.lift_height, float(z))
        c = self.contact = set()
        a = False
        impact = False
        for j, (u, v) in enumerate(d.contact.geom):
            g, h = self.ids[u], self.ids[v]
            c.add((g, h))
            if g.startswith("roof") or h.startswith("roof"):
                self.fail("roof_contact")
            if g == "sill" or h == "sill":
                self.fail("sill_contact")
            if g == "floor" or h == "floor":
                self.fail("fell")
            if g == "reader" or h == "reader":
                self.fail("scanner_collision")
            if g.startswith("tool") and h.startswith("tool"):
                self.fail("heads_collided")
            if self.pair and {self.geoms[u], self.geoms[v]} == set(self.obj_ids):
                a = True
            if g == "loadcell" or h == "loadcell":
                impact = True
        k = self.task
        left, right = [bool(d.eq_active[self.joints[i][0]]) for i in (0, 1)]
        self.anchors = (left, right)
        loose = not (left or right)
        v = d.qvel[self.veladdr : self.veladdr + 6]
        quiet = v[:3] @ v[:3] < 0.012 ** 2 and v[3:] @ v[3:] < 0.1 ** 2
        self.quiet = bool(quiet)
        t = self.events
        self.flag("lift", left and (k != "A01" or not right) and z > 0.10 and x < 0.075, 30)
        east = abs(x - END) < 0.014 and abs(y) < 0.014 and abs(z - PAD) < 0.003 and quiet and loose
        east = east and self.has("base0", "bench1" if k == "A01" else "table")
        self.flag("east", east, 120)
        if k == "A01":
            self.flag("dual", "lift" in t and left and right and abs(x) < 0.02 and z > 0.13, 40)
            self.flag("right", "dual" in t and right and not left and z > 0.12, 50)
            if "lift" in t and x < 0.16 and z < 0.06:
                self.fail("lost_above_gap")
        elif k == "A02":
            self.flag(
                "indexed",
                loose
                and self.has("rotor", "base0")
                and abs(self.yaw() - PI / 2) < 0.043
                and abs(d.qpos[8] - PI / 2) < 0.02
                and quiet,
                55,
            )
            self.flag("right", "indexed" in t and right and z > 0.095, 40)
            if east and abs(self.yaw() - PI / 2) > 0.055:
                self.fail("wrong_yaw")
        elif k == "A03":
            if 0.05 < z and (not left or not right):
                self.fail("single_end_load")
            if abs(d.qpos[self.addr + 4]) + abs(d.qpos[self.addr + 5]) > 0.045:
                self.fail("excess_tilt")
            self.flag("paired", left and right and x < -0.18 and z > 0.12, 50)
            self.flag("transit", left and right and abs(x) < 0.055 and z > 0.13, 20)
        elif k in ("A04", "A05", "A08"):
            xx, yy, zz = self.pos(1)
            dv = d.qvel[self.veladdr + 6 : self.veladdr + 12]
            rest = dv @ dv < 0.017 ** 2 and not any(d.eq_active[u[1]] for u in self.joints)
            buffered = rest and abs(xx) < 0.012 and abs(yy - 0.182) < 0.014 and abs(zz - PAD) < 0.004
            if k == "A04":
                if abs(xx - END) > 0.012 or abs(yy) > 0.012:
                    self.fail("displaced_base")
                self.flag(
                    "stacked",
                    rest
                    and a
                    and loose
                    and quiet
                    and abs(z - 0.068) < 0.003
                    and abs(x - xx) < 0.01
                    and abs(y - yy) < 0.01,
                    125,
                )
            if k == "A05":
                self.flag("isolated", buffered, 90)
                if z > 0.04 and "isolated" not in t:
                    self.fail("lift_under_lid")
                if "isolated" in t and not buffered:
                    self.fail("lid_lost")
            if k == "A08":
                if a:
                    self.fail("boxes_collided")
                self.flag("buffer", buffered, 80)
                self.flag(
                    "swapped",
                    east
                    and rest
                    and abs(xx - START) < 0.013
                    and abs(yy) < 0.014
                    and abs(zz - PAD) < 0.003,
                    125,
                )
        elif k == "A06":
            self.flag("extracted", x > -0.087 and z < 0.022 and left, 20)
            if z > 0.035 and "extracted" not in t:
                self.fail("raised_inside_rack")
        elif k == "A07":
            pose = left and z > 0.14 and abs(x) < 0.02 and abs(y) < 0.02 and quiet
            self.flag("front", pose and abs(self.yaw() - PI / 2) < 0.035, 65)
            self.flag("rear", pose and abs(self.yaw() + PI / 2) < 0.035, 65)
            self.flag(
                "routed",
                loose
                and quiet
                and abs(x - END) < 0.014
                and abs(y - self.lane * 0.178) < 0.014
                and abs(z - PAD) < 0.003
                and abs(self.yaw()) < 0.044,
                120,
            )
        elif k == "A09":
            if z > 0.02:
                self.fail("lifted")
            self.flag("pushed", self.has("base0", "tool0"), 16)
            self.flag("datum", self.has("base0", "stop"), 10)
            self.flag(
                "clear",
                abs(y - 0.129) < 0.003
                and abs(x - self.source[0]) < 0.008
                and d.qpos[2] > 0.09
                and quiet,
                120,
            )
        elif k == "A10":
            if loose and abs(x) < 0.018 and abs(y) < 0.018 and not impact:
                self.worst_down = max(self.worst_down, float(-v[2]))
                self.flag("fall", 0.103 < z < 0.168 and v[2] < -0.18, 12)
            if impact and "impact" not in t:
                self.impact = self.worst_down
                if not 1.4 < self.impact < 1.8:
                    self.fail("invalid_impact_speed")
                self.flag("impact", True)
            self.flag("settled", impact and loose and quiet and abs(x) < 0.02 and abs(y) < 0.02, 120)
        if not np.isfinite(z) or z < -0.04:
            self.fail("off_table")

    def ramp(self, advance, t, targets):
        start = self.d.ctrl.copy()
        end = start.copy()
        for key, p in targets.items():
            if key == "rotor":
                end[8] = p
            else:
                end[key * 4 : key * 4 + 4] = p
        n = max(1, int(round(t / DT)))
        for j in range(1, n + 1):
            u = j / n
            self.d.ctrl[:] = start + (end - start) * (u * u * u * (10 + u * (-15 + 6 * u)))
            advance()
        self.targets[:] = end[:8].reshape(2, 4)

    @staticmethod
    def pose(i, x, y, z, yaw):
        return [
            x + (2 * i - 1) * SEP * math.cos(yaw),
            y + (2 * i - 1) * SEP * math.sin(yaw),
            z + TAB,
            yaw,
        ]

    def hold(self, advance, seconds):
        for _ in range(round(seconds / DT)):
            advance()

    def engage(self, i, k, advance):
        if self.attached[i] is not None:
            return False
        x, y, z = self.pos(k)
        yaw = self.yaw(k)
        target = self.pose(i, x, y, z, yaw)
        self.ramp(advance, 0.67, {i: self.pose(i, x, y, max(z + 0.06, 0.205), yaw)})
        self.ramp(advance, 0.6, {i: [target[0], target[1], target[2] - 0.0018, yaw]})
        self.hold(advance, 0.058)
        if not self.has(f"tool{i}", f"tab{k}_{i}"):
            return False
        m, d = self.m, self.d
        key = self.joints[i][k]
        head = d.body(f"head{i}")
        body = d.body(f"tray{k}")
        m.eq_data[key, 3:6] = head.xmat.reshape(3, 3).T @ (body.xpos - head.xpos)
        inv = np.empty(4)
        mj.mju_negQuat(inv, head.xquat)
        mj.mju_mulQuat(m.eq_data[key, 6:10], inv, body.xquat)
        d.eq_active[key] = 1
        self.attached[i] = k
        self.hold(advance, 0.12)
        return True

    def release(self, i, advance):
        k = self.attached[i]
        if k is None:
            return False
        self.d.eq_active[self.joints[i][k]] = 0
        self.attached[i] = None
        self.hold(advance, 0.1)
        pose = self.targets[i].copy()
        pose[2] = 0.256
        self.ramp(advance, 0.43, {i: pose})
        self.ramp(advance, 0.52, {i: [(0.416 if i else -0.416), -0.23, 0.237, 0.0]})
        return True

    def step(self, name, advance):
        if name not in self.skills:
            return {"status": "rejected", "detail": "技能不可用"}
        active = [i for i, k in enumerate(self.attached) if k is not None]
        commands = {
            "to_mid": (0.0, 0.0),
            "to_east": (END, 0.0),
            "to_west": (START, 0.0),
            "to_buffer": (0.0, 0.182),
            "to_north": (END, 0.178),
            "to_south": (END, -0.178),
        }
        ok = True
        if name in ("latch_left", "latch_right", "grip_lid"):
            ok = self.engage(int(name != "latch_left"), int(name == "grip_lid"), advance)
        elif name in ("off_left", "off_right", "drop_test"):
            ok = self.release(int(name == "off_right"), advance)
        elif name == "settle":
            self.hold(advance, 0.35)
        elif name == "turn":
            self.ramp(advance, 1.65, {"rotor": PI / 2})
            self.hold(advance, 0.26)
        elif name in ("approach", "push", "retract"):
            x, y, z = self.source
            if name == "approach":
                self.ramp(advance, 0.6, {0: [x, y - 0.073, 0.12, 0]})
                self.ramp(advance, 0.38, {0: [x, y - 0.073, 0.003, 0]})
            if name == "push":
                self.ramp(advance, 1.55, {0: [x, 0.072, 0.003, 0]})
            if name == "retract":
                self.ramp(advance, 0.36, {0: [x, -0.025, 0.003, 0]})
                self.ramp(advance, 0.46, {0: [x, -0.025, 0.147, 0]})
        elif not active:
            ok = False
        else:
            k = self.attached[active[0]]
            x, y, z = self.pos(k)
            yaw = self.yaw(k)
            sec = 0.72
            if name == "lift":
                z = MOVE
            elif name == "lower":
                z = 0.010
                if self.task == "A02" and abs(x) < 0.10:
                    z = 0.042
                if self.task == "A04" and abs(x - END) < 0.10:
                    z = 0.068
                if self.task == "A10" and abs(x) < 0.10:
                    z = 0.028
            elif name == "pull":
                x = 0.0
                z = 0.0125
                sec = 1.18
            elif name in commands:
                x, y = commands[name]
                sec = 1.28
            elif name in ("inspect_a", "inspect_b", "straight"):
                yaw = {"inspect_a": PI / 2, "inspect_b": -PI / 2, "straight": 0.0}[name]
                sec = 1.34
            self.ramp(advance, sec, {i: self.pose(i, x, y, z, yaw) for i in active})
        self.hold(advance, 0.30 if name in ("inspect_a", "inspect_b", "retract", "pull") else 0.076)
        if ok:
            self.history.append(name)
        return {
            "status": "completed" if ok else "rejected",
            "coupled": list(self.attached),
            "lamp": self.observe()["reader"],
            "fault": bool(self.errors),
        }

    def observe(self):
        reader = "pending"
        if self.task == "A07" and "front" in self.events and "rear" in self.events:
            reader = "north" if self.lane == 1 else "south"
        return {
            "position_mm": [int(round(a * 1000)) for a in self.pos()],
            "coupled": list(self.attached),
            "reader": reader,
            "quiet": self.quiet,
            "history": list(self.history),
            "interlock": bool(self.errors),
        }

    def expert(self, obs):
        recipe = SCRIPTS[self.task].split()
        i = len(obs["history"])
        if obs["interlock"] or i >= len(recipe):
            return "finish"
        action = recipe[i]
        return "to_" + obs["reader"] if action == "lane" else action

    def grade(self):
        goals = ROUTES[self.task].split()
        events = {k: self.events[k] for k in goals if k in self.events}
        ordered = list(events.values()) == sorted(events.values())
        violations = list(self.errors)
        if not ordered:
            violations.append("wrong_sequence")
        if goals[-1] in events:
            if self.task == "A09" and self.d.qpos[2] <= 0.09:
                violations.append("head_not_clear")
            x, y, z = self.pos()
            dest = {
                "A07": (END, self.lane * 0.178, PAD),
                "A09": (self.source[0], 0.129, PAD),
                "A10": (0.0, 0.0, 0.028),
                "A04": (END, 0.0, 0.068),
            }.get(self.task, (END, 0.0, PAD))
            if np.linalg.norm(self.pos() - dest) > 0.018 or not self.quiet or any(self.anchors):
                violations.append("terminal_pose")
            if self.task in ("A04", "A05", "A08"):
                other = {"A04": (END, 0.0, PAD), "A05": (0, 0.182, PAD), "A08": (START, 0.0, PAD)}[
                    self.task
                ]
                if np.linalg.norm(self.pos(1) - other) > 0.018 or any(a == 1 for a in self.attached):
                    violations.append("second_target")
        return dict(
            passed=bool(not violations and len(events) == len(goals)),
            events=events,
            violations=violations,
            requirements=goals,
            peak_z=round(self.lift_height, 6),
            impact_mps=round(self.impact, 6),
            final=self.pos().round(6).tolist(),
        )


def make(task_id, seed, object_id, visual=False):
    return Cell(task_id, seed, object_id, visual)
