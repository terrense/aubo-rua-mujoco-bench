"""Public one-action RUA contract and full-cycle reference policy. No robot transport."""
import numpy as np
from .cell import Workcell, PARK
from .geometry import cell as L
from line_adapter import TOOLS
from bridge import Decide, Finish
from compare import Reference
from ..interfaces.roles import workshop, WORKSHOP_REQUIRED

CASES = ("clean", "compound", "jam", "return_miss")
EXTRA = {
    "agv.dispatch": "向门口的小车下达送货任务，沿先验地图绕障驶入蓝框",
    "i10h.prepare_return": "左臂移到回程停止按钮上方待命，不触发开关",
    "i5h.start_return": "右臂闭合夹爪按蓝色回程启动键，仅允许空盘回送",
    "station.watch_return": "等待左侧回程接近开关，不改变驱动状态",
    "i10h.stop_return": "左臂按蓝色回程停止键",
    "station.verify_cycle": "核验空盘归位、驱动撤销和物品稳定交付",
}


def gate(ok, detail):
    if not ok:
        raise ValueError(detail)


class CycleAdapter:
    def __init__(self, item, seed, condition, on_speech=None):
        gate(condition in CASES, "未知工况")
        self.sim = s = Workcell(item, seed, condition, on_speech)
        self.caps = {k: v[2] for k, v in TOOLS.items() if k != "agv.dock"}
        self.caps.update(EXTRA)
        self.caps["i10h.press"] = "按左侧黑色正送启动键"
        self.caps["i5h.press"] = "按右侧黑色正送停止键"
        self.caps["station.panel"] = "核验灯、按钮回弹、方向、带速及接取/回程位置"
        self.binding = workshop(self.caps)
        self.binding.bind(WORKSHOP_REQUIRED, self.caps)
        self.task = (
            "调度西门小车送来" + s.item["label"] + "。整车停稳入蓝框后由左臂装载，正送过窗。"
            "右臂核验光学到位和停带后交付到 B 台。核实交付、左臂待命、右侧启动空盘回送、左侧按停并验收。"
            "所有按键均要核实实际效果。出现持续卡滞时撤销驱动、确认停稳并报告未完成。"
        )
        self.dispatched = False
        self.can_repark = False
        self.located = None
        self.pending = None
        self.held = None
        self.optical = False
        self.confirmed = None
        self.last_key = None
        self.delivered = False
        self.prepared = False
        self.arrived = False
        self.done = False
        self.faults = []
        self.audit = []

    def public(self):
        s = self.sim
        return dict(
            agv="parked" if s.ready else ("awaiting_check" if self.dispatched else "at_gate"),
            lamps="green" if s.running else "yellow",
            alarm=s.active is not None,
            announcement=s.active,
            delivery_confirmed=self.delivered,
        )

    def success(self):
        from .judge import grade

        return self.done and grade(self.audit)["cycle"]

    def apply(self, name):
        s = self.sim
        gate(name in self.caps, "该技能不可用")
        gate(not s.errors, "物理错误已锁定工位")
        try:
            return self._apply(name)
        finally:
            from .judge import sample

            self.audit.append(sample(s, self))

    def _apply(self, name):
        s = self.sim
        c = s.condition
        if name in EXTRA:
            actor, kind = name.split(".")
            arm = {"station": "system", "agv": "AGV", "i10h": "i10H", "i5h": "i5H"}[actor]
        else:
            kind, arm, _ = TOOLS[name]
        i = int(arm == "i5H")
        verified = None
        r = dict(status="completed", skill=kind, arm=arm)
        if kind in ("dispatch", "repark"):
            gate(not self.dispatched if kind == "dispatch" else self.can_repark, "调度条件未满足")
            first = kind == "dispatch"
            if first:
                s.stamp("dispatch")
            r["reached"] = s.navigate(first and c == "compound")
            self.dispatched = True
            self.can_repark = False
            r["skill"] = "dock" if first else "repark"
        elif kind == "check_dock":
            gate(self.dispatched, "未调度")
            s.wait(0.12)
            s.ready, margin = s.parked()
            self.can_repark = not s.ready
            r.update(ready=s.ready, margin_m=margin, correction_m=round(float(PARK[0] - s.pose[0]), 6))
            verified = s.ready
            if s.ready:
                s.stamp("parked")
                if s.active == "parking":
                    s.clear()
            else:
                self.faults.append("parking")
                s.alarm("parking")
        elif kind in ("observe", "pick", "verify_grasp", "load", "deliver", "check_load"):
            if kind in ("observe", "pick"):
                gate(self.pending is None and not s.running, "未释放夹爪或输送中")
                if not i:
                    gate(s.ready and s.parked()[0] and s.surf == 1, "车辆未确认或料框为空")
                else:
                    gate(
                        s.safe and self.optical and abs(s.d.qvel[19]) < 0.004 and s.surf == 2, "接取条件不满足"
                    )
            if kind == "pick":
                gate(self.located == i, "本臂没有有效位姿")
            if kind == "verify_grasp":
                gate(self.pending == i, "没有对应的抓取动作")
            if kind in ("load", "deliver"):
                gate(self.held == i and s.grip[i] and not s.running, "夹持未确认")
                if not i:
                    gate(abs(s.d.qpos[19]) < 0.01, "空盘未归位")
            if kind == "check_load":
                gate(s.surf == 2 and "lift_cart" in s.events and not s.running, "未装载")
            r = s.perform(dict(skill=kind, arm=arm, args={}))
            if kind == "observe":
                self.located = i
            if kind == "pick":
                self.pending = i
                self.located = None
            if kind == "verify_grasp":
                verified = r["held"]
                if verified:
                    self.held = i
            if kind in ("load", "deliver"):
                self.pending = self.held = None
            if kind == "check_load":
                verified = r["loaded"]
        elif kind in ("press_start", "press_stop", "start_return", "stop_return"):
            k = ("press_start", "press_stop", "stop_return", "start_return").index(kind)
            gate(self.last_key is None or self.confirmed is not None, "先独立核验上次按压")
            gate(not s.touch and self.pending is None and s.armed[k], "按钮或夹爪未就绪")
            if k == 0:
                gate(s.unloaded and s.surf == 2 and not s.running and not s.presses[0], "不允许正向启动")
            if k == 1:
                gate(s.direction == 1, "没有正向运行")
            if k == 3:
                gate(
                    self.prepared
                    and self.delivered
                    and not s.running
                    and s.surf == 3
                    and s.count[3] >= 250
                    and not s.presses[3],
                    "禁止载物回程",
                )
            if k == 2:
                gate(s.direction == -1 and self.prepared, "没有反向运行")
            short = s.attempt[k] == 0 and (
                (c == "compound" and k in (0, 1)) or (c == "return_miss" and k == 3)
            )
            self.last_key = k
            self.confirmed = None
            r["stroke_mm"] = s.push(k, short)
            if r["stroke_mm"] < 4:
                fault = ("start_miss", "stop_miss", "home_miss", "return_miss")[k]
                self.faults.append(fault)
                if k == 3:
                    s.alarm("return_miss")
        elif kind == "panel":
            gate(self.last_key is not None, "未有按键操作")
            s.wait(0.10)
            k = self.last_key
            v = float(s.d.qvel[19])
            st = abs(v) < 0.004
            zone = 0.253 < s.mm() < 0.405
            home = abs(s.mm() - L.TRAY) < 0.01
            r.update(
                skill=("check_run", "check_stop", "check_home", "check_return")[k],
                green=s.running,
                stopped=st,
                moving=abs(v) > 0.041,
                speed_mps=round(v, 5),
                reset=s.armed[k],
                in_zone=zone,
                at_home=home,
                direction=s.direction,
            )
            self.confirmed = s.direction
            verified = bool(
                (k == 0 and v > 0.041 and s.direction == 1)
                or (k == 3 and v < -0.041 and s.direction == -1)
                or (k in (1, 2) and st and not s.running)
            )
            if k == 1 and verified:
                s.stamp("drive_off")
                if zone and self.optical:
                    s.safe = True
                    s.stamp("safe_stop")
            if k == 3 and verified and s.active == "return_miss":
                s.clear()
            if k == 2 and verified and home:
                s.stamp("home")
        elif kind == "watch":
            gate(self.confirmed == 1 and s.direction == 1, "尚未核验正送")
            start = s.d.time
            while not s.signal and s.d.time - start < 7 and s.mm() < 0.277:
                s.wait(0.02)
                if s.d.time - start > 0.29 and abs(s.d.qvel[19]) < 0.002:
                    break
            stalled = abs(float(s.d.qvel[19])) < 0.002
            r.update(signal=s.signal, stalled=stalled, belt_mps=round(float(s.d.qvel[19]), 4))
            if s.signal:
                self.optical = True
            elif stalled:
                self.faults.append("jam")
            else:
                self.faults.append("camera")
                s.alarm("signal")
        elif kind == "query_camera":
            gate("forward_start" in s.events, "尚未启动")
            r = s.perform(dict(skill=kind, arm=arm, args={}))
            if r["in_zone"]:
                self.optical = True
                if s.active == "signal":
                    s.clear()
        elif kind == "verify_delivery":
            s.wait(0.56)
            self.delivered = bool(
                s.safe
                and self.optical
                and s.surf == 3
                and s.count[3] >= 250
                and "lift_tray" in s.events
                and not s.touch
                and not s.running
                and not s.errors
            )
            r["success"] = verified = self.delivered
            if verified:
                s.stamp("delivery_verified")
        elif kind == "prepare_return":
            gate(self.delivered and not s.running and not self.prepared, "未完成交付或已就绪")
            s.prepare_key(2)
            self.prepared = True
            r["ready"] = True
            s.stamp("return_ready")
        elif kind == "watch_return":
            gate(s.direction == -1 and self.confirmed == -1, "回程未确认")
            start = s.d.time
            while s.d.qpos[19] > 0.020 and s.d.time - start < 9:
                s.wait(0.01)
            self.arrived = bool(s.d.qpos[19] <= 0.020)
            r["approach"] = self.arrived
            if self.arrived:
                s.stamp("home_approach")
        elif kind == "verify_cycle":
            s.wait(0.52)
            self.done = bool(
                self.delivered
                and "home" in s.events
                and s.surf == 3
                and s.count[3] >= 250
                and not s.running
                and abs(s.d.qvel[19]) < 0.004
                and abs(s.d.qpos[19]) < 0.01
                and s.presses == [1, 1, 1, 1]
                and not s.errors
            )
            if self.done:
                s.stamp("cycle_verified")
            r["success"] = verified = self.done
        else:
            raise ValueError(name)
        return r, verified


class CyclePolicy(Reference):
    """RUA reference, using public receipts. Benchmarks can instead supply any compatible policy."""

    name = "workshop-reference"

    def __init__(self, item):
        super().__init__("conveyor", item)

    def decide(self, view):
        h = view["payload"]["history"]
        if not h:
            super().decide(view)
            return Decide("agv.dispatch", {})
        r = h[-1]["result"]
        k = r.get("skill")
        if r.get("status") != "completed":
            return Finish(False)
        if k == "verify_delivery":
            return Decide("i10h.prepare_return", {}) if r["success"] else Finish(False)
        if k == "prepare_return":
            return Decide("i5h.start_return", {}) if r["ready"] else Finish(False)
        if k in ("start_return", "stop_return"):
            return Decide("station.panel", {})
        if k == "check_return":
            if r["direction"] == -1 and r["speed_mps"] < -0.041:
                return Decide("station.watch_return", {})
            if (
                r["stopped"]
                and not r["green"]
                and r["reset"]
                and sum(t["capability"] == "i5h.start_return" for t in h) < 2
            ):
                return Decide("i5h.start_return", {})
            return Finish(False)
        if k == "watch_return":
            return Decide("i10h.stop_return", {})
        if k == "check_home":
            if r["stopped"] and not r["green"] and r["at_home"]:
                return Decide("station.verify_cycle", {})
            return Finish(False)
        if k == "verify_cycle":
            return Finish(bool(r["success"]))
        return super().decide(view)
