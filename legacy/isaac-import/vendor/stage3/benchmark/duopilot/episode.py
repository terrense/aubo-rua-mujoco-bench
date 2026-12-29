"""Run, measure and replay an AUBO pick with no attachment or kinematic payload."""
from __future__ import annotations
from pathlib import Path
import json, math
import numpy as np
import mujoco as mj
from .station import model_for, info, geometry, Z, cell, DT, ARMS, NAMES
from .plan import sense, rz, proposals, solve, grasps
from .judge import grade, COLUMNS


def millimetres(x):
    return np.round(1000 * np.array(x), 2).tolist()


def init(short, seed):
    gen = np.random.default_rng([int(short), seed])
    x, y = gen.uniform([cell.PICK - 0.026, -0.042], [cell.PICK + 0.026, 0.042])
    yaw = math.radians(gen.choice([-1, 1]) * gen.uniform(8, 29))
    return x, y, yaw


class Stop(Exception):
    pass


class Run:
    def __init__(self, short, route, seed=11, rank=0):
        self.route = route
        self.short = short
        self.m = m = model_for(short)
        self.d = d = mj.MjData(m)
        self.grips = None
        self.rank = rank
        self.current = [
            np.array([cell.PICK - 0.03, 0, Z + 0.247]),
            np.array([cell.GOAL - 0.03, 0, Z + 0.238]),
        ]
        self.home = [p.copy() for p in self.current]
        self.yaws = [0.0, 0.0]
        self.q = np.concatenate(
            [np.r_[cell.ik(i, p), cell.OPEN, cell.OPEN] for i, p in enumerate(self.current)]
        )
        self.kv = -m.actuator_biasprm[:, 2] / m.actuator_gainprm[:, 0]
        d.qpos[:16] = self.q
        d.ctrl[:] = self.q
        x, y, angle = init(short, seed)
        d.qpos[-7:-5] = x, y
        d.qpos[-4:] = math.cos(angle / 2), 0, 0, math.sin(angle / 2)
        mj.mj_forward(m, d)
        self.initial = d.qpos.copy()
        self.pads = {
            m.geom(arm + "_jaw" + str(j) + "_pad").id: 2 * i + j
            for i, arm in enumerate(ARMS)
            for j in (0, 1)
        }
        self.support = {m.geom(k).id: n + 1 for n, k in enumerate(("cart", "table_A", "table_B"))}
        self.obj = m.body("payload").id
        self.body = m.geom_bodyid.copy()
        self.names = [m.geom(i).name or m.body(b).name for i, b in enumerate(self.body)]
        self.signals = []
        self.positions = []
        self.steps = []
        self.forces = []
        self.actions = []
        self.collisions = {}
        self.measured = []
        self.meta = dict(
            short=short,
            object_id=info(short)["id"],
            label=info(short)["label"],
            route=route,
            seed=seed,
            rank=rank,
            initial_yaw_deg=round(math.degrees(angle), 3),
            initial_xy_mm=millimetres([x, y]),
            size_mm=millimetres(np.ptp(geometry(short)[0], axis=0)),
            mass_g=round(m.body("payload").mass[0] * 1000, 2),
            dt=DT,
            mujoco=mj.__version__,
            stages=self.steps,
            collisions=self.collisions,
        )
        self.normal = np.zeros(6)

    def observe(self):
        m, d = self.m, self.d
        force = [0.0, 0.0, 0.0, 0.0]
        touched = [False, False]
        surface = 0
        crash = False
        for k, (a, b) in enumerate(d.contact.geom):
            if self.body[a] == self.obj:
                g = b
            elif self.body[b] == self.obj:
                g = a
            else:
                crash = True
                key = self.names[a] + "/" + self.names[b]
                self.collisions.setdefault(key, len(self.signals))
                continue
            if g in self.pads:
                j = self.pads[g]
                touched[j // 2] = True
                mj.mj_contactForce(m, d, k, self.normal)
                force[j] += max(0.0, float(self.normal[0]))
            elif g in self.support:
                surface = self.support[g]
            else:
                surface = 4
                self.collisions.setdefault("payload/" + self.names[g], len(self.signals))
        grip = [min(force[:2]) > 0.10, min(force[2:]) > 0.10]
        v = d.qvel[-6:]
        quiet = v[:3] @ v[:3] < 0.015 ** 2 and v[3:] @ v[3:] < 0.13 ** 2
        x, y, z = d.qpos[-7:-4]
        goal = abs(x - cell.GOAL) < 0.026 and abs(y) < 0.022
        self.signals.append([*grip, *touched, surface, z > Z + 0.07, quiet, goal, crash, z < Z - 0.05])
        self.forces.append(force)
        self.positions.append(d.qpos.copy())
        self.actions.append(d.ctrl.copy())

    def begin(self, name):
        self.steps.append(dict(name=name, start=len(self.signals), end=len(self.signals)))

    def move(self, i=None, p=None, turn=None, opening=None, sec=None):
        if turn is None and i is not None:
            turn = self.yaws[i]
        if sec is None:
            sec = max(0.46, np.linalg.norm(self.current[i] - p) / 0.245, abs(self.yaws[i] - turn) / 0.63)
        n = round(sec / DT)
        cmd = np.tile(self.q, (n, 1))
        if i is not None:
            t = np.arange(1, n + 1)[:, None] / n
            t = t ** 3 * (10 + t * (-15 + 6 * t))
            start = 8 * i
            if p is not None:
                p = np.asarray(p)
                path = self.current[i] + (p - self.current[i]) * t
                angles = self.yaws[i] + (turn - self.yaws[i]) * t[:, 0]
                joints = cell.ik(i, path, angles)
                limits = self.m.jnt_range[start : start + 6]
                if np.any((joints < limits[:, 0]) | (joints > limits[:, 1])):
                    raise Stop("joint_limit")
                cmd[:, start : start + 6] = joints
                self.current[i] = p.copy()
                self.yaws[i] = turn
            if opening is not None:
                cmd[:, start + 6 : start + 8] += t * (opening - self.q[start + 6])
            velocity = np.diff(cmd, axis=0, prepend=self.q[None, :]) / DT
            self.q = cmd[-1].copy()
            cmd += velocity * self.kv
        for ctrl in cmd:
            self.d.ctrl[:] = ctrl
            mj.mj_step(self.m, self.d)
            self.observe()
        self.steps[-1]["end"] = len(self.signals)

    def wait(self, t):
        self.move(sec=t)

    def lift(self, i, z):
        self.move(i, np.r_[self.current[i][:2], z])

    def check(self, i):
        if not all(s[i] for s in self.signals[-40:]):
            raise Stop("no_stable_hold_" + ARMS[i])

    def pick(self, i, grip):
        p, R, yaw = sense(self.d)
        tcp = p + rz(yaw) @ grip.offset()
        self.measured.append(
            dict(
                arm=ARMS[i],
                tcp_mm=millimetres(tcp),
                angle_deg=round(math.degrees(yaw), 3),
                object_mm=millimetres(p),
                grip=grip.json(),
            )
        )
        self.move(i, np.r_[tcp[:2], max(Z + 0.17, tcp[2] + 0.105)], turn=yaw)
        self.move(i, tcp, sec=0.82)
        self.wait(0.085)
        self.move(i, opening=max(0.0045, grip.width * 0.5 + cell.FINGER - 0.0048), sec=0.34)
        self.wait(0.20)
        self.check(i)

    def release(self, i):
        self.move(i, opening=cell.OPEN, sec=0.28)
        self.wait(0.10)
        self.lift(i, Z + 0.266)
        self.move(i, self.home[i], turn=0.0)

    def bring(self, i, dest, angle, land):
        self.lift(i, Z + 0.207)
        self.wait(0.10)
        self.check(i)
        p, R, yaw = sense(self.d)
        offset = rz(-yaw) @ (self.current[i] - p)
        target = dest + rz(angle) @ offset
        turn = self.yaws[i] + angle - yaw
        self.move(i, np.r_[target[:2], Z + 0.207], turn=turn)
        self.wait(0.10)
        # Correct for slip using the pose at the end of the carry.
        self.check(i)
        p, R, yaw = sense(self.d)
        v = geometry(self.short)[0]
        desired = dest.copy()
        if land:
            desired[2] = Z + 0.0015 - (v @ R.T)[:, 2].min()
        target = self.current[i] + desired - p
        self.move(i, target, sec=0.9 if land else 0.58)
        self.wait(0.135)
        if land:
            self.release(i)

    def run(self):
        direct = self.route == "direct"
        self.begin("料筐内定位")
        self.wait(0.45)
        options = proposals(self.short, self.m, self.d, self.route)
        if not options:
            raise Stop("no_pair")
        if self.rank >= len(options):
            raise Stop("rank_out_of_range")
        a, b = options[self.rank]
        dest, angle, n = solve(self.short, self.m, self.d, self.route, (a, b))
        self.meta.update(
            candidates=len(options),
            ik_candidates=n,
            exchange_mm=millimetres(dest),
            exchange_yaw_deg=round(math.degrees(angle), 3),
            planned_grips=[a.json(), b.json()],
            width_mm=millimetres([a.width, b.width]),
        )
        self.begin("i10H 直接抓取")
        self.pick(0, a)
        self.begin("i10H 举升递出" if direct else "i10H 放到 A 台")
        self.bring(0, dest, angle, not direct)
        self.wait(0.18 if direct else 0.42)
        self.meta["measured_exchange_mm"] = millimetres(self.d.qpos[-7:-4])
        self.begin("i5H 接取" if direct else "i5H 重新定位抓取")
        picks = grasps(self.short, self.m, self.d)
        if direct:
            self.check(0)
            b = min(picks, key=lambda g: abs(g.x - b.x) + 0.1 * g.quality_cost)
            if b.x - a.x < 0.042:
                raise Stop("second_pad_unavailable")
        else:
            b = picks[0]
        self.meta["width_mm"][1] = round(b.width * 1000, 2)
        self.pick(1, b)
        if direct:
            self.begin("共持后 i10H 撤离")
            self.check(0)
            self.wait(0.16)
            self.check(1)
            self.release(0)
        self.begin("i5H 搬运至 B 台")
        self.bring(1, np.array([cell.GOAL, 0.0, Z]), 0.0, True)
        self.begin("核验最终放稳")
        self.wait(0.65)

    def execute(self):
        try:
            self.run()
        except (Stop, ValueError) as err:
            self.meta["stop"] = str(err)
        self.meta.update(measured=self.measured, final_xyz_mm=millimetres(self.d.qpos[-7:-4]))
        result = grade(self.route, np.array(self.signals), DT)
        self.meta["grade"] = result
        return self.meta

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as fp:
            np.savez_compressed(
                fp,
                initial=self.initial,
                qpos=np.array(self.positions),
                ctrl=np.array(self.actions),
                signals=np.array(self.signals, dtype=np.int8),
                columns=np.array(COLUMNS),
                forces_n=np.array(self.forces),
                meta=np.array(json.dumps(self.meta, ensure_ascii=False)),
            )


def replay(path):
    with np.load(path, allow_pickle=False) as f:
        cfg = json.loads(str(f["meta"]))
        r = Run(cfg["short"], cfg["route"], cfg["seed"], cfg["rank"])
        np.testing.assert_array_equal(r.initial, f["initial"])
        for cmd in f["ctrl"]:
            r.d.ctrl[:] = cmd
            mj.mj_step(r.m, r.d)
            r.observe()
        for key, obs in [("qpos", r.positions), ("signals", r.signals), ("forces_n", r.forces)]:
            np.testing.assert_array_equal(f[key], obs)
        if grade(cfg["route"], np.array(r.signals), DT) != cfg["grade"]:
            raise ValueError("grade drift")
        return cfg["grade"]
