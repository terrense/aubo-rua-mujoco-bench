"""双臂空中交接 · 严格协议示例，Python 3.8+，仅标准库。

python handoff.py                     运行合成信号测试
python handoff.py --plan              输出 60 行候选任务 JSONL，未经过仿真
python handoff.py --example           输出一段合成的成功记录 JSONL
python handoff.py --trace log.jsonl --giver L --goal blue --hz 200

这些阈值仅用于示范。接入时先按真实物理步长、抓取力噪声和物体尺寸标定。
每个物理步完成后，裁判端调用 update(Frame(...))。专家和策略共用这条路径。
不要用控制帧代替物理帧。不要将裁判端输入交给被评模型。

信号约定（都只跟踪同一目标物体）
  tick       从 0 开始的连续物理步序号。漏帧记为无效数据，须重测。
  left/right 0 已无接触，1 接触但未夹牢，2 已夹牢。建议结合两指对向
             接触力、夹爪间距、目标相对夹爪滑移判定，不能只看闭合命令。
  support    air 无外部支撑，source 起始台，table 其他台面，blue/orange
             两个交付垫。支撑要用接触法向与承重力判断。多重支撑归 table。
  gap_m      物体最低点到下方台面的间隙。inside 表示投影在目标垫内。
  v_m_s, w_rad_s   物体线速、角速的模。clear 表示双爪已退出交付安全距离。
  fault      严重碰撞、错误物体离开原位、越界等硬失败的原因，无则空串。
这些是已提取的物理信号，适配层需自行编写。仅用于有共持要求的直接交接，
不覆盖抛接、桌面接力、允许掉落后恢复等任务。记录首次终止，此后不再加分。
"""
import argparse
import json
import math
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Frame:
    tick: int
    left: int
    right: int
    support: str
    gap_m: float
    inside: bool
    v_m_s: float
    w_rad_s: float
    clear: bool
    fault: str = ""


class Monitor:
    # 连续独持、连续共持、接方连续独持、稳放撤手，均用仿真秒。
    periods = (0.10, 0.08, 0.10, 0.50)
    scores = (0, 20, 45, 70, 100)
    labels = ("giver_lift", "joint_hold", "receiver_hold", "stable_release")

    def __init__(self, giver="L", goal="blue", hz=200, timeout_s=30.0):
        if giver not in ("L", "R") or goal not in ("blue", "orange"):
            raise ValueError("invalid giver or goal")
        if type(hz) is not int or hz <= 0 or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid clock")
        self.giver, self.goal, self.hz = giver, goal, hz
        self.limit = math.ceil(timeout_s * hz)
        self.tick, self.stage, self.count = -1, 0, 0
        self.reason = None
        self.events = {}
        self.lift_started = self.landed = False

    def result(self):
        return dict(success=self.stage == 4, score=self.scores[self.stage],
                    reason=self.reason or "running", events_s=dict(self.events))

    def stop(self, reason):
        if not self.reason:
            self.reason = reason
        return self.result()

    def update(self, f):
        if self.reason:
            return self.result()
        if type(f.tick) is not int or f.tick != self.tick + 1:
            raise ValueError("incomplete or unordered physics trace")
        if (any(type(a) is not int or a not in (0, 1, 2) for a in (f.left, f.right))
                or f.support not in ("source", "table", "air", "blue", "orange")
                or not all(type(x) in (int, float) and math.isfinite(x)
                           for x in (f.gap_m, f.v_m_s, f.w_rad_s))
                or min(f.v_m_s, f.w_rad_s) < 0
                or type(f.inside) is not bool or type(f.clear) is not bool
                or not isinstance(f.fault, str)):
            raise ValueError("invalid physical measurement")
        self.tick = f.tick
        if f.tick == 0 and (f.support != "source" or f.left or f.right):
            raise ValueError("invalid reset")
        if f.fault:
            return self.stop(f.fault)
        if f.tick >= self.limit:
            return self.stop("timeout")
        give, take = (f.left, f.right) if self.giver == "L" else (f.right, f.left)
        air = f.support == "air"
        lifted = air and f.gap_m >= 0.03
        if air and not self.lift_started:
            if give != 2 or take != 0:
                return self.stop("wrong_initial_grasp")
            self.lift_started = True
        if not self.lift_started and f.support != "source":
            return self.stop("moved_without_lift")
        if self.lift_started and self.stage < 3 and not air:
            return self.stop("intermediate_support")
        if air and max(give, take) != 2:
            return self.stop("lost_grasp")
        if self.stage < 2 and self.lift_started and give != 2:
            return self.stop("early_release")
        if self.stage == 2 and take != 2:
            return self.stop("receiver_lost")
        if self.stage == 3:
            if not air and f.support != self.goal:
                return self.stop("wrong_support")
            if air and (take != 2 or give != 0 or self.landed):
                return self.stop("transfer_interrupted")
            if f.support == self.goal:
                self.landed = True
        tests = (lifted and give == 2 and take == 0,
                 lifted and give == take == 2,
                 lifted and give == 0 and take == 2,
                 f.support == self.goal and f.inside and give == take == 0
                 and f.clear and f.v_m_s <= 0.02 and f.w_rad_s <= 0.15)
        self.count = self.count + 1 if tests[self.stage] else 0
        # 每帧表征刚刚结束的一个完整物理步，按连续步数计时。
        if self.count >= math.ceil(self.periods[self.stage] * self.hz):
            self.events[self.labels[self.stage]] = (f.tick + 1) / self.hz
            self.stage += 1
            self.count = 0
            if self.stage == 4:
                return self.stop("success")
        return self.result()


def candidates():
    """候选规格。每对只改变目标指令，共用一个真实的场景快照。
    每组使用同一基础布局。建议校准时另用一组种子和资产，冻结后才正式测试。
    未指定的材质、位置、碰撞体、相机、夹点与可达性由仿真适配层负责。
    """
    changes = [{"baseline": True}, {"object_yaw_delta_deg": 15},
               {"mass_scale": 1.25}, {"external_camera_yaw_delta_deg": 8},
               {"add_distractor_outside_path": True}]
    for j, obj in enumerate(("长方块", "双端把手", "麦克风")):
        for k, (a, b) in enumerate((("左", "右"), ("右", "左"))):
            for i, change in enumerate(changes):
                base = 9000 + 2 * j + k
                layout = "S%d-V%d" % (base, i)
                for goal, name in (("blue", "蓝"), ("orange", "橙")):
                    yield dict(case_id=layout + "-" + goal, snapshot_id=layout,
                               base_seed=base, variation=change, asset_family=obj,
                               giver="LR"[k], goal=goal, validated=False,
                               instruction=f"用{a}臂拿起{obj}，在空中交给{b}臂，由{b}臂放稳在{name}色垫上并撤手。")


def example(kind="ok", reverse=False, goal="blue"):
    """合成接触信号。每个三元组均为给予方、接收方、支撑面。"""
    pad = ("blue" if goal == "orange" else "orange") if kind == "wrong" else goal
    events = [(40, 0, 0, "source"), (60, 2, 0, "air")]
    if kind == "table":
        events += [(40, 0, 0, "table")]
    if kind == "drop":
        events += [(1, 0, 0, "air")]
    if kind == "single":
        events += [(100, 2, 0, "air")]
    else:
        events += [(6 if kind == "short" else 40, 2, 1 if kind == "touch" else 2, "air"),
                   (60, 0, 2, "air")]
    events += [(40, 2, 0, pad) if kind == "single" else (40, 0, 2, pad),
               (120, 0, 0, pad)]
    tick = 0
    for n, a, b, support in events:
        left, right = (b, a) if reverse else (a, b)
        for _ in range(n):
            yield Frame(tick, left, right, support, 0.09 if support == "air" else 0.,
                        support == goal and kind != "edge",
                        0.1 if kind == "unstable" or support == "air" else 0.,
                        0., not (a or b) and kind != "unclear")
            tick += 1


def run(frames, **kwargs):
    monitor = Monitor(**kwargs)
    for frame in frames:
        monitor.update(frame)
        if monitor.reason:
            break
    return monitor.stop("trace_ended")


def tests():
    checks = {"ok": (100, "success"), "single": (20, "intermediate_support"),
              "table": (20, "intermediate_support"), "drop": (20, "lost_grasp"),
              "short": (20, "early_release"), "touch": (20, "early_release"),
              "wrong": (70, "wrong_support"), "unstable": (70, "trace_ended"),
              "edge": (70, "trace_ended"), "unclear": (70, "trace_ended")}
    for case, expected in checks.items():
        for reverse in (False, True):
            for goal in ("blue", "orange"):
                r = run(example(case, reverse, goal), giver="R" if reverse else "L", goal=goal)
                if (r["score"], r["reason"]) != expected or r["success"] != (case == "ok"):
                    raise AssertionError((case, r))
        print("%-10s %3d  %s" % (case, *expected))
    rows = list(candidates())
    assert len(set(x["case_id"] for x in rows)) == len(rows) == 60
    assert len(set(x["snapshot_id"] for x in rows)) == 30
    print("40 synthetic traces passed. 30 planned snapshots, 60 paired cases. No physics run.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--plan", action="store_true")
    g.add_argument("--example", action="store_true")
    g.add_argument("--trace", metavar="JSONL")
    p.add_argument("--hz", type=int, default=200)
    p.add_argument("--goal", choices=("blue", "orange"), default="blue")
    p.add_argument("--giver", choices=("L", "R"), default="L")
    args = p.parse_args()
    if args.plan:
        for row in candidates():
            print(json.dumps(row, ensure_ascii=False))
    elif args.example:
        for frame in example(reverse=args.giver == "R", goal=args.goal):
            print(json.dumps(asdict(frame)))
    elif args.trace:
        with open(args.trace, encoding="utf-8-sig") as file:
            print(json.dumps(run((Frame(**json.loads(s)) for s in file if s.strip()),
                                 giver=args.giver, goal=args.goal, hz=args.hz)))
    else:
        tests()
