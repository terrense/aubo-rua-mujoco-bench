"""Relay and contact-constrained two-arm work orders. All evidence is measured in MuJoCo."""
from __future__ import annotations

import math
import numpy as np
import mujoco as mj

from benchmark.scenes import _bind
from benchmark.duopilot import episode, station
from benchmark.duopilot.judge import grade as mesh_grade
from benchmark.transfer import judge as oldjudge, world
from baseline import Episode, yaw_deg
import oldcell as cell


def task(title, goal):
    return dict(title=title, goal=goal, arms="i10H + i5H", agv=False)


TASKS = {
    "B01": task("空中交接", "i10H 从左筐取出麦克风，在空中与 i5H 共持至少 80 毫秒，交接期间不得借用桌面。"),
    "B02": task("桌面中转", "把锤子放上 A 台，完全松开并放稳至少 300 毫秒后由 i5H 重定位并送到 B 台，禁止双持。"),
    "B03": task("反向限区交接", "从 B 台反向空中递送螺丝刀至左筐，两臂各夹指定半边，禁触中央和端部。"),
    "B04": task("读单定向交付", "接收臂独持遥控器后读取工单，按正负 22 度指示定向放置，姿态误差小于 3 度。"),
    "B05": task("换抓中心", "空中接收记号笔后先在 A 台完全松手，再抓中心段并举升送至 B 台。"),
    "B06": task("长梁同步共抬", "双臂同时夹紧长梁两头，全程双持抬高、跨区移至 A 台后侧并平稳放下。"),
    "F01": task("撑盖出库", "左臂压住弹簧箱盖，右臂取出麦克风并越过箱壁送达 B 台，最后闭盖。"),
    "F02": task("入箱合盖", "左臂开盖，右臂从 B 台抓取麦克风放入箱内并撤离，左臂缓降合盖。"),
    "F03": task("双件分格装箱", "两臂从两侧分别取件，按颜色进入中央隔箱各自的槽位，不得叠放。"),
    "F04": task("码垛装箱", "先装底件，再把上件放在底件上方，保持接触、对中和稳定。"),
    "F05": task("拆包换件", "先将箱中红色错件撤回左侧退料区，清空后才允许从右侧补入合格件。"),
    "F06": task("盖板封盒", "左臂装入内件，右臂把带提手的独立盖板横跨两侧箱壁，覆盖货物并撤手。"),
}
MESH = {"B01": ("018", "direct"), "B02": ("020", "relay")}
OLD = {
    "B03": ("reverse", "032_screwdriver"),
    "B04": ("conditional", "079_remotecontrol"),
    "B05": ("regrasp", "058_markpen"),
    "B06": ("joint_carry", world.BEAM),
}
DT = cell.DT
CAM = [-0.08, 0.05, 0.84, 1.88, 90, -24]


def sequence(values):
    """Compress an uninterrupted 500 Hz witness stream losslessly."""
    a = np.asarray(values, dtype=int)
    edges = np.r_[0, np.flatnonzero(np.any(a[1:] != a[:-1], axis=1)) + 1, len(a)]
    return np.column_stack([np.diff(edges), a[edges[:-1]]]).tolist()


def expand(rle):
    r = np.asarray(rle, dtype=int)
    if not r.size or r[:, 0].min() <= 0 or r[:, 0].sum() > 300000:
        raise ValueError("invalid physical sample lengths")
    return np.repeat(r[:, 1:], r[:, 0], axis=0)


def movie(qpos, initial, events, evidence, camera=CAM):
    idx = np.unique(np.r_[np.arange(0, len(qpos), 10), len(qpos) - 1])
    return dict(time=(idx + 1) * DT, qpos=np.asarray(qpos)[idx], initial=initial,
                events=events, evidence=evidence, camera=camera)


def _mesh(code, seed):
    short, route = MESH[code]
    sim = episode.Run(short, route, seed=seed)
    result = sim.execute()
    e = dict(samples=sequence(sim.signals), item=result["object_id"],
             grips=result.get("measured", []), exchange_mm=result.get("exchange_mm"),
             final_mm=result["final_xyz_mm"], error=result.get("stop", ""))
    e.update(mesh_grade(route, sim.signals))
    init = dict(item=result["object_id"], xy_mm=result["initial_xy_mm"], yaw_deg=result["initial_yaw_deg"])
    events = [[round(s["start"] * DT, 4), s["name"]] for s in sim.steps]
    return movie(sim.positions, init, events, e)


class _BeamReset:
    def __init__(self, m, item, route, condition, seed):
        # Keep the original two-arm lift, sampling a new pose *before* the first tick.
        gen = np.random.default_rng([seed, 606])
        x, y, yaw = gen.uniform([-.012, -.082, -4], [.012, -.058, 4])
        _bind(Episode.__init__, sample_pose=lambda a, k: (x, y, yaw))(self, m, item, route, condition, seed)


def _transfer(code, seed):
    op, item = OLD[code]
    order = int(np.random.default_rng([seed, 4]).choice([-22, 22])) if op == "conditional" else None

    class Trace(world.Transfer):
        def sensor(self):
            super().sensor()
            if self.steps % 10 == 1:
                self.stream.append(self.d.qpos.copy())

        def move_pair(self, delta, duration):
            if not delta[1]:
                return super().move_pair(delta, duration)
            # While translating the lifted beam, cancel measured yaw around
            # its center with the *same* rigid transform for the two grippers.
            center = self.d.qpos[-7:-5].copy()
            turn = -math.radians(yaw_deg(self.d.qpos[-4:]))
            u = np.arange(1, round(duration / DT) + 1) * DT / duration
            alpha = u**3 * (10 + u * (-15 + 6*u))
            phi = alpha * turn
            xy = center + alpha[:, None] * (np.array(self.goal_xy) - center)
            q = np.tile(self.q, (len(u), 1))
            for i in range(2):
                x, y = self.p[i][:2] - center
                v = np.tile(self.p[i], (len(u), 1))
                v[:, 0] = xy[:, 0] + x*np.cos(phi) - y*np.sin(phi)
                v[:, 1] = xy[:, 1] + x*np.sin(phi) + y*np.cos(phi)
                q[:, 8*i:8*i+6] = cell.ik(i, v, self.angle[i] + phi)
                self.p[i] = v[-1].copy()
                self.angle[i] += turn
            vel = np.diff(q, axis=0, prepend=self.q[None, :]) / DT
            self.q = q[-1].copy()
            for ctrl in q + vel * self.kv:
                self.d.ctrl[:] = ctrl
                mj.mj_step(self.m, self.d)
                self.steps += 1
                self.sensor()
            self.wait(.20)

        def __init__(self, *args):
            self.stream = []
            init = world.Transfer.__init__
            if op == "joint_carry":
                init = _bind(init, Episode=_BeamReset)
            init(self, *args)

    adapter = world.Adapter.__new__(world.Adapter)
    _bind(world.Adapter.__init__, Transfer=Trace)(adapter, op, item, seed, "nominal", order)
    sim = adapter.sim
    init = dict(item=item, x_y_yaw_deg=sim.initial_pose, order_deg=order)
    events = [[0., "定位工件"]]
    labels = {"observe": "定位", "pick": "抓取", "verify_grasp": "核验夹持", "present": "递出",
              "release": "撤离", "deliver": "交付", "stage": "放稳后更换抓位", "lift": "同步举升",
              "cross": "双臂横移", "lower": "下降双松手", "verify_delivery": "核验终态",
              "read_order": "读取工单", "turn_plus": "正向 22° 放置", "turn_minus": "负向 22° 放置"}
    scan = scan_s = None
    failed = ""
    for cmd in adapter.plan():
        if cmd == "i5h.turn_plus" and scan == -22:
            cmd = "i5h.turn_minus"
        arm, verb = cmd.split(".")
        events.append([round(sim.d.time, 3), {"i10h": "i10H ", "i5h": "i5H "}.get(arm, "") + labels[verb]])
        try:
            receipt, ok = adapter.apply(cmd)
        except ValueError as exc:
            failed = str(exc)
            break
        if verb == "read_order":
            scan = receipt["order_deg"]
            scan_s = round(sim.d.time, 4)
    seg = oldjudge.witnesses(sim.log)
    e = dict(item=item, segments=seg, errors=sim.errors, measured_span=sim.contact_span,
             order_deg=order, read_deg=scan, read_s=scan_s, yaw_deg=float(yaw_deg(sim.d.qpos[-4:])),
             final_m=sim.d.qpos[-7:-4].tolist(), controller_error=failed)
    e.update(oldjudge.grade(op, seg, sim.errors))
    return dict(time=(np.arange(len(sim.stream)) * 10 + 1) * DT,
                qpos=np.array(sim.stream), initial=init, events=events, evidence=e, camera=CAM)


def model(code, seed):
    if code in MESH:
        return station.model_for(MESH[code][0])
    if code in OLD:
        return world.make_model(OLD[code][1], "nominal")[0]
    from . import coop_pack
    return coop_pack.model(code, seed)


def run(code, seed):
    if code in MESH:
        return _mesh(code, seed)
    if code in OLD:
        return _transfer(code, seed)
    from . import coop_pack
    return coop_pack.run(code, seed)


def judge(code, evidence):
    e = evidence
    if code in MESH:
        result = mesh_grade(MESH[code][1], expand(e["samples"]))
        v = result["events"]
        middle = {"空中共持至少80ms": "cohold" in v} if code == "B01" else {"A台脱手静置至少300ms": "stage" in v}
        return {"左臂独立举升": "giver" in v, **middle, "右臂接管": "receiver" in v,
                "B台释放稳放500ms": "placed" in v, "无碰撞掉落或违规借力": not result["violations"]}
    if code in OLD:
        g = oldjudge.grade(OLD[code][0], e["segments"], e["errors"])
        names = dict(giver="递出臂独持", cohold="空中共持", receiver="接收臂独持", placed="落点释放稳放",
                     stage="换抓前脱手", regrip="中心段再抓举升", lift_together="两端共抬", cross_together="双持越界到位")
        out = {names[k]: True for k in g["milestones_s"]}
        out.update({names[k]: False for k in g["missing"]})
        out["全程无违规"] = not g["violations"]
        if code == "B03":
            out["夹指未触禁区"] = all(row["valid_grip"] for row in e["segments"])
        if code == "B04":
            v = g["milestones_s"]
            out["先独持后读取"] = e["read_s"] is not None and v.get("receiver", math.inf) < e["read_s"] < v.get("placed", 0)
            out["定向误差小于3度"] = e["order_deg"] in (-22, 22) and e["read_deg"] == e["order_deg"] and abs(e["yaw_deg"] - e["order_deg"]) < 3
        return out
    from . import coop_pack
    return coop_pack.judge(code, e)
