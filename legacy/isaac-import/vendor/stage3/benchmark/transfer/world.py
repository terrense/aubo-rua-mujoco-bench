"""Physical skills and contact witnesses for the version 1.1 manipulation extension."""
import math
import copy
import numpy as np
import mujoco as mj
from benchmark.scenes import ITEMS, build_model, _bind
from .judge import TASKS, Frame, intervals, grade, witnesses
from baseline import Episode, sample_pose
import oldcell as cell
from oldcell import Z, PICK, GOAL, OPEN, ik

FACTORS = (
    "nominal",
    "mass",
    "friction",
    "com",
    "camera",
    "illumination",
    "joint_start",
    "scale",
    "combined",
)
BEAM = "lab_beam"
ITEMS_TEST = ("018_microphone", "032_screwdriver", "038_milk-box", "079_remotecontrol")


def make_model(item_id, factor):
    if factor not in FACTORS:
        raise ValueError(factor)
    if item_id == BEAM:
        item = copy.deepcopy(ITEMS["018_microphone"])
        item.update(label="长梁", extents=[0.272, 0.040, 0.040], sections=[[0.040, 0]] * 5, mass_kg=0.108)
        # Fixture primitive made of the existing five collision blocks; remove the source visual.
        m = cell.model_for(item)
        m.geom("render_item").rgba[3] = 0.0
        for i in range(5):
            g = m.geom(f"slice{i}")
            g.group[0] = 0
            g.rgba[:] = [0.14, 0.50, 0.70, 1.0] if i in (1, 3) else [0.82, 0.58, 0.19, 1.0]
        item["object_id"] = BEAM
    else:
        item = copy.deepcopy(ITEMS[item_id])
        if factor == "scale":
            item["extents"] = [v * 1.04 for v in item["extents"]]
            item["sections"] = [[v * 1.04 for v in p] for p in item["sections"]]
            m = cell.model_for(item)
            # Keep visual and collision representations consistent.
            source = m.mesh("source").id
            start = m.mesh_vertadr[source]
            n = m.mesh_vertnum[source]
            m.mesh_vert[start : start + n] *= 1.04
            m.geom("render_item").pos[:] *= 1.04
        else:
            m = build_model("bench", item_id)
    body = m.body("payload").id
    if factor in ("mass", "combined"):
        m.body_mass[body] *= 1.5
        m.body_inertia[body] *= 1.5
    if factor in ("friction", "combined"):
        for i in range(5):
            m.geom("slice" + str(i)).friction[0] = 0.60
        for arm in cell.ARMS:
            for j in range(2):
                m.geom(f"{arm}_jaw{j}_pad").friction[0] = 0.95
    if factor in ("com", "combined"):
        m.body_ipos[body, 0] += 0.05 * item["extents"][0]
    if factor == "camera":
        m.camera("overhead").pos[0] += 0.08
        m.camera("overhead").fovy[0] = 49
    if factor == "illumination":
        m.light_diffuse[:] *= 0.40
        m.vis.headlight.diffuse[:] *= 0.35
    mj.mj_setConst(m, mj.MjData(m))
    return m, item


def grasp_angle(x):
    return math.radians(x)


class Transfer(Episode):
    """Role mapping, 500 Hz physics and an independent observer. Actions do not score milestones."""

    def __init__(self, task, item, seed=11, factor="nominal", order=None):
        if task not in TASKS or ((task == "joint_carry") != (item == BEAM)):
            raise ValueError((task, item))
        self.task_name = task
        self.factor = factor
        self.giver = int(task == "reverse")
        self.receiver = 1 - self.giver
        self.goal_yaw = grasp_angle(22) if task == "orientation" else 0.0
        if task == "conditional":
            if order not in (-22, 22):
                raise ValueError("conditional order must be -22 or +22")
            self.goal_yaw = grasp_angle(order)
        elif order is not None:
            raise ValueError("unexpected order")
        self.goal_xy = {"joint_carry": (0.0, 0.070), "reverse": (PICK, 0.0)}.get(task, (GOAL, 0.0))
        self.log = []
        self.contact_span = {0: [1.0, -1.0], 1: [1.0, -1.0]}
        self.ready = [False, False]
        m, asset = make_model(item, factor)

        def reset(a, k):
            x, y, yaw = sample_pose(a, k) if item != BEAM else (0.0, -0.070, 0.0)
            if self.giver == 1:
                x += GOAL - PICK
            return x, y, yaw

        # Change only this instance's reset sampler, before any physics step.
        _bind(Episode.__init__, sample_pose=reset)(self, m, asset, "direct", "clean", seed)
        if factor == "joint_start":
            self.move(0, self.start[0] + np.array([0.0, 0.04, -0.02]))
            self.move(1, self.start[1] + np.array([0.0, -0.04, -0.02]))
        self.initial_joints = self.d.qpos[:16].round(6).tolist()

    def sensor(self):
        d = self.d
        touch = set()
        positions = [[], []]
        loc = d.qpos[-7:-4]
        length = self.item["extents"][0]
        body = d.body("payload")
        for j, (a, b) in enumerate(d.contact.geom):
            if a >= self.prop:
                c = b
            elif b >= self.prop:
                c = a
            else:
                if a != b:
                    self.error("non_payload_collision")
                continue
            touch.add(c)
            for i in range(2):
                if c in self.jaws[i]:
                    # Project each measured contact onto the material long axis.
                    u = float(
                        np.dot(d.contact.pos[j] - body.xpos, body.xmat.reshape(3, 3)[:, 0]) / length
                    )
                    positions[i].append(u)
                    span = self.contact_span[i]
                    span[0] = min(span[0], u)
                    span[1] = max(span[1], u)
        self.grip = [all(c in touch for c in jaw) for jaw in self.jaws]
        self.touch = [bool(p) for p in positions]
        self.surf = next((self.support[c] for c in touch if c in self.support), "air")
        g, r = self.giver, self.receiver
        valid = all(-0.42 <= p <= -0.09 for p in positions[0]) and all(
            0.09 <= p <= 0.42 for p in positions[1]
        )
        second = bool(positions[r]) and all(abs(p) < 0.13 for p in positions[r])
        x, y, z = loc
        if z < Z - 0.06:
            self.error("dropped")
        quiet = d.qvel[-6:-3] @ d.qvel[-6:-3] < 0.015 ** 2 and d.qvel[-3:] @ d.qvel[-3:] < 0.13 ** 2
        tx, ty = self.goal_xy
        angle = self.goal_yaw / 2
        aligned = abs(d.qpos[-4] * math.cos(angle) + d.qpos[-1] * math.sin(angle)) > math.cos(
            grasp_angle(1.5)
        )
        goal = abs(x - tx) < 0.026 and abs(y - ty) < 0.022
        f = Frame(
            giver=self.grip[g],
            receiver=self.grip[r],
            giver_touch=self.touch[g],
            receiver_touch=self.touch[r],
            surface=self.surf,
            high=bool(z > self.center_z + 0.035),
            stable=bool(quiet),
            in_goal=bool(goal and aligned and abs(z - self.center_z) < 0.006),
            valid_grip=valid,
            second_grip=second,
            over_goal=bool(goal),
        )
        intervals(self.log, f)
        for i in (0, 1):
            key = f"grip{i}"
            self.counts[key] = self.counts.get(key, 0) + 1 if self.grip[i] else 0
        if self.steps % 10 == 0:
            self.hist.append(
                (
                    d.time,
                    d.qpos.copy(),
                    d.qvel.copy(),
                    d.ctrl.copy(),
                    [*self.grip, self.surf, f.high, f.in_goal, second],
                )
            )

    def verdict(self):
        return grade(self.task_name, witnesses(self.log), self.errors)

    def stage_or_drop(self, i, x, y, yaw):
        self.up(i, 0.207)
        c, s = np.cos(yaw), np.sin(yaw)
        pos = [x + c * self.dx[i] - s * self.cy[i], y + s * self.dx[i] + c * self.cy[i]]
        self.move(i, [*pos, Z + 0.207], angle=yaw)
        self.move(i, [*pos, self.center_z], 1.0)
        self.wait(0.14)
        self.open(i)
        self.up(i)
        self.wait(0.32)

    def move_pair(self, delta, duration):
        # Use common jerk-limited time samples and solve both IKs before stepping.
        n = round(duration / 0.002)
        alpha = np.arange(1, n + 1)[:, None] / n
        alpha = alpha ** 3 * (10 + alpha * (-15 + 6 * alpha))
        q = np.tile(self.q, (n, 1))
        for i in (0, 1):
            p = self.p[i] + alpha * delta
            q[:, 8 * i : 8 * i + 6] = ik(i, p, self.angle[i])
            self.p[i] = p[-1].copy()
        vel = np.diff(q, axis=0, prepend=self.q[None, :]) / 0.002
        self.q = q[-1].copy()
        for u in q + vel * self.kv:
            self.d.ctrl[:] = u
            mj.mj_step(self.m, self.d)
            self.steps += 1
            self.sensor()
        self.wait(0.20)


class Adapter:
    def __init__(self, task, item, seed=11, factor="nominal", order=None):
        self.sim = s = Transfer(task, item, seed, factor, order)
        self.arms = ("i10h", "i5h")
        self.g, self.r = self.arms[s.giver], self.arms[s.receiver]
        self.caps = {
            f"{arm}.{name}": name for arm in self.arms for name in ("observe", "pick", "verify_grasp")
        }
        self.caps["station.verify_delivery"] = "核实过程和终局"
        self.yaw_order = order
        self.inspected = False
        self.task = f"{self.g} 将{self.sim.item['label']}在空中交给 {self.r}，送入" + (
            "左侧料框。" if s.giver else "右侧 B 台。"
        )
        if task == "joint_carry":
            self.task = "两臂抓住长梁两侧，共同提起并向后移动 14 cm，再稳定放置。"
            self.caps.update({"pair.lift": "双臂同步提起", "pair.cross": "同步移动", "pair.lower": "下降并松开"})
        else:
            self.caps[f"{self.g}.present"] = "向中央递出"
            self.caps[f"{self.g}.release"] = "松手撤离"
            self.caps[f"{self.r}.deliver"] = "送至指定位置"
        if task == "orientation":
            self.task += "最终物体长轴偏航 +22 度，误差小于 3 度。"
        if task == "conditional":
            self.task += "独立接收后读取工单，按工单指定的 +22° 或 -22° 放置。"
            self.caps["station.read_order"] = "扫描接收工单"
            del self.caps["i5h.deliver"]
            self.caps.update({"i5h.turn_plus": "按 +22° 放置", "i5h.turn_minus": "按 -22° 放置"})
        if task == "grip_zone":
            self.task += "双指不得触碰长轴中央 18% 或两端各 8% 的区域。"
        if task == "regrasp":
            self.task += "交接后在 A 台完全松开，改抓中央再交付。"
            self.caps[f"{self.r}.stage"] = "A 台松手并切换到中心抓区"
        self.verified = False
        self.view = None
        self.positioned = False
        self.staged = False
        self.pair_phase = 0

    def public(self):
        return dict(camera=self.sim.camera, source_arm=self.g, recipient_arm=self.r)

    def success(self):
        return self.verified and self.sim.verdict()["success"]

    def apply(self, name):
        s = self.sim

        def check(ok):
            if not ok:
                raise ValueError("工位互锁未满足")

        check(name in self.caps and not s.errors)
        a, k = name.split(".")
        out = dict(status="completed", skill=k, arm=a)
        if k == "read_order":
            check(not s.touch[0] and s.grip[1] and s.ready[1])
            s.wait(0.15)
            self.inspected = True
            out["order_deg"] = self.yaw_order
            return out, None
        if a == "station":
            s.wait(0.6)
            self.verified = True
            out["success"] = self.success()
            return out, out["success"]
        if a == "pair":
            phase = ("lift", "cross", "lower").index(k)
            check(phase == self.pair_phase and all(s.grip) and all(s.ready))
            delta = ([0.0, 0.0, 0.116], [0.0, 0.14, 0.0], [0.0, 0.0, -0.116])[phase]
            s.move_pair(np.array(delta), 1.2)
            self.pair_phase += 1
            if k == "lower":
                for i in (1, 0):
                    s.open(i)
                for i in (1, 0):
                    s.up(i)
            return out, None
        i = self.arms.index(a)
        arm = cell.ARMS[i]
        if k in ("observe", "pick", "verify_grasp"):
            check(i == s.giver or self.positioned or s.task_name == "joint_carry")
            if k == "pick":
                check(self.view == a and s.contact is not None and not s.touch[i])
            if k == "observe":
                check(not s.touch[i])
            obs = s.execute(dict(skill=k, arm=arm, args=dict(camera=s.camera, retry=0)))
            if k == "observe":
                self.view = a
            if k == "pick":
                self.view = None
                s.ready[i] = False
            if k == "verify_grasp":
                s.ready[i] = bool(obs["held"])
            return obs, obs.get("held", obs.get("visible"))
        check(s.ready[i] and s.grip[i])
        if k == "present":
            s.execute(dict(skill=k, arm=arm, args={}))
            self.positioned = True
        if k == "release":
            check(s.ready[s.receiver] and s.grip[s.receiver] and self.positioned)
            s.execute(dict(skill=k, arm=arm, args={}))
            s.ready[i] = False
        if k in ("stage", "deliver", "turn_plus", "turn_minus"):
            check(not s.touch[s.giver] and self.positioned)
            if k == "stage":
                check(not self.staged)
                s.stage_or_drop(i, 0.0, 0.0, 0.0)
                self.staged = True
                s.dx[i] = 0.0
                s.cy[i] = s.item["sections"][2][1]
                s.width[i] = s.item["sections"][2][0]
            elif k.startswith("turn_"):
                check(self.inspected)
                s.stage_or_drop(i, *s.goal_xy, grasp_angle(22 if k == "turn_plus" else -22))
            else:
                s.stage_or_drop(i, *s.goal_xy, s.goal_yaw)
            s.ready[i] = False
        return out, None

    def plan(self):
        def pickup(arm):
            return [f"{arm}.{k}" for k in ("observe", "pick", "verify_grasp")]

        if self.sim.task_name == "joint_carry":
            return (
                pickup(self.g)
                + pickup(self.r)
                + ["pair.lift", "pair.cross", "pair.lower", "station.verify_delivery"]
            )
        actions = pickup(self.g) + [self.g + ".present"] + pickup(self.r) + [self.g + ".release"]
        if self.sim.task_name == "regrasp":
            actions += [self.r + ".stage"] + pickup(self.r)
        if self.sim.task_name == "conditional":
            return actions + ["station.read_order", "i5h.turn_plus", "station.verify_delivery"]
        return actions + [self.r + ".deliver", "station.verify_delivery"]
