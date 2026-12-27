"""复核 base、line 两组仿真记录并导出逐步决策样本。运行 python export_data.py run。"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


EFFECT = {
    "observe": "定位目标并计算抓点",
    "switch_view": "切换到斜视相机",
    "pick": "按本次定位闭合夹爪",
    "query_gripper": "独立查询夹爪开度和接触",
    "verify_grasp": "核验是否持续持物",
    "retreat": "张开夹爪并撤离",
    "present": "移动至空中交接区并保持夹持",
    "stage": "放在桌面 A 并撤离",
    "release": "接收臂夹稳后松手并撤离",
    "dock": "小车驶入停车区",
    "check_dock": "检查车身入框且已停稳",
    "repark": "按纠偏量重新停车",
    "load": "把物体放进输送盒并撤离",
    "check_load": "核验放稳、夹爪已撤离",
    "press_start": "按左侧启动按钮",
    "check_run": "核验带速、灯色和按钮回弹",
    "watch": "等待到位信号并监测输送状态",
    "query_camera": "主动查询全局相机",
    "press_stop": "按右侧停止按钮",
    "check_stop": "核验停带和接取区到位",
    "deliver": "送到桌面 B 并释放",
    "verify_delivery": "核验交接顺序和最终放置",
    "finish": "结束回合并报告结果",
}

# 数据契约只允许公开回执、技能参数。新增传感器须先确认其字段可对策略公开。
RESULT_FIELDS = set("""
    arm skill status message estimated_xyz_m grasp_xyz_m command_gap_mm held
    success outcome camera visible two_fingers opening_mm estimated_yaw_deg
    ready correction_m loaded moving green stopped reset signal stalled in_zone
    margin_m yaw_deg stroke_mm speed_mps belt_mps
""".split())
ARG_TYPES = {
    "arm": "i10H | i5H | system | AGV", "object_id": "string",
    "route": "direct | relay | conveyor", "retry": "integer",
    "outcome": "success | failure | unknown", "success": "boolean | null",
    "camera": "overhead | oblique", "correction_m": "number",
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def check_public(record, keys, location):
    extra = set(record).difference(keys)
    require(not extra, f"{location} 未声明公开字段 {sorted(extra)}")
    for key, value in record.items():
        values = value if isinstance(value, list) else [value]
        require(not any(isinstance(x, (dict, list)) for x in values),
                f"{location} 不支持嵌套字段 {key}")
    compact(record)  # 同时检查 NaN 和 Inf。


def normalize(raw, location):
    args = dict(arm=raw["arm"], **raw["args"])
    check_public(args, ARG_TYPES, location)
    require(isinstance(raw["reason"], str) and isinstance(raw["skill"], str),
            f"{location} 非法动作名或动作依据")
    return dict(skill="aubo", action=raw["skill"], args=args, reason=raw["reason"])


def read_trace(root, suite, row):
    file = (root / suite / row["log"]).resolve()
    require(file.parent == (root / suite / "logs").resolve(), f"日志路径越界 {file}")
    return [json.loads(line) for line in file.read_text(encoding="utf-8-sig").splitlines()]


def audit_trace(row, trace, signatures):
    eid = row["id"]
    require(len(trace) == row["steps"] > 0, f"{eid} 步数不匹配")
    require(all(type(row[k]) is bool for k in ("success", "triggered", "recovered")),
            f"{eid} 判分字段须为布尔值")
    require(len(row["initial_pose"]) == 3 and all(map(math.isfinite, row["initial_pose"])),
            f"{eid} 无效初始位姿")
    instruction = trace[0]["observation"]["instruction"]
    require(isinstance(instruction, str) and instruction, f"{eid} 无效指令")
    prev, end, symptoms = None, 0, []
    for i, step in enumerate(trace, 1):
        loc = f"{eid} 第 {i} 步"
        require(step["step"] == i and end <= step["t0"] <= step["t1"] < math.inf,
                f"{loc} 时序错误")
        end = step["t1"]
        require(step["observation"] == dict(instruction=instruction, last_result=prev),
                f"{loc} 指令、上一步回执或观察字段不匹配")
        act = normalize(step["action"], loc)
        args = act["args"]
        require(all(args.get(k, row[k]) == row[k] for k in ("object_id", "route")),
                f"{loc} 动作与任务不匹配")
        signatures[act["action"]].append(set(args))
        prev = step["result"]
        check_public(prev, RESULT_FIELDS, loc)
        require("status" in prev and prev.get("skill", act["action"]) == act["action"]
                and prev.get("arm", args["arm"]) == args["arm"], f"{loc} 回执未配对")
        if step.get("symptom"):
            symptoms.append(i)
        if act["action"] == "finish":
            require(i == len(trace) and (args.get("success") is True) == row["success"],
                    f"{loc} 终止判定不一致")
    require(abs(end - row["sim_s"]) <= 0.001, f"{eid} 仿真时长不一致")
    # 非预设故障也可能引发自发抓空，不把它算入指定故障的分母。
    require(not row["triggered"] or symptoms, f"{eid} 缺少故障症状")
    require(row["recovered"] == bool(row["success"] and row["triggered"] and row["recovery"]),
            f"{eid} 恢复标签与症状、恢复操作、最终结果不一致")
    require(not row["recovered"] or symptoms[0] < len(trace) - 1, f"{eid} 症状后没有恢复动作")
    if row["success"]:
        require(len(trace) >= 2 and trace[-1]["action"]["skill"] == "finish"
                and trace[-2]["action"]["skill"] == "verify_delivery"
                and trace[-2]["result"].get("success") is True, f"{eid} 缺少最终核验")
    return instruction


def audit_pairs(groups, conditions):
    checked = exempt = 0
    missing = []
    for (suite, route, obj, seed), variants in groups.items():
        absent = (conditions[suite, route] | {"clean"}) - variants.keys()
        if absent:
            missing.append(dict(suite=suite, route=route, object_id=obj,
                                seed=seed, conditions=sorted(absent)))
        if "clean" not in variants:
            continue
        ref, prompt = variants["clean"]
        for condition, (row, instruction) in variants.items():
            if condition == "clean":
                continue
            require(instruction == prompt, f"{row['id']} 同一任务的指令随故障变化")
            if condition == "parking" and row["initial_pose"] != ref["initial_pose"]:
                exempt += 1  # 停车越界允许改变真实初始位置。
                continue
            require(row["initial_pose"] == ref["initial_pose"],
                    f"{row['id']} 与 clean 的初始位姿不匹配")
            checked += 1
    return dict(groups=len(groups), pose_pairs_checked=checked, parking_exempt=exempt,
                incomplete_groups=missing)


def stats(rows):
    n = len(rows)
    success, triggered, recovered, steps = (
        sum(row[key] for row in rows) for key in ("success", "triggered", "recovered", "steps"))
    require(0 <= recovered <= triggered <= n and recovered <= success <= n, "分子分母错误")
    return dict(episodes=n, successes=success, success_rate=success / n if n else None,
                triggered=triggered, recovered=recovered,
                recovery_rate=recovered / triggered if triggered else None, steps=steps)


def registry(signatures):
    specs = {}
    for name, seen in sorted(signatures.items()):
        fields = set.union(*seen)
        args = {k: v for k, v in ARG_TYPES.items() if k in fields}
        specs["aubo." + name] = dict(required=sorted(set.intersection(*seen)), args=args,
                                     risk="simulation_only", requires_confirmation=False,
                                     effect=EFFECT.get(name, name))
    return dict(version="2.0.0", description="MuJoCo 双臂仿真，供离线决策训练和验证。", actions=specs)


def system_prompt(reg):
    options = "。".join(k[5:] + " " + v["effect"] for k, v in reg["actions"].items())
    return ("你控制仿真中的 i10H（递出）和 i5H（接收）。根据任务和历史回执决定下一步。"
            "每次只输出一个 JSON 对象，含 skill、action、args 和简短的动作依据 reason。"
            "skill 固定为 aubo。args 含 arm（i10H、i5H、system 或 AGV）、object_id 和 route。"
            "direct、relay 另含重试次数 retry，观测和切换视角时给出 camera。"
            "conveyor 的 repark 需给出纠偏量 correction_m。finish 另含 outcome 和 success。"
            "完成回执不代表已经抓稳或交付。核验通过才能报告成功。可用动作有 " + options + "。")


def export(dest, episodes, reg):
    system = system_prompt(reg)
    count = 0
    decisions = {}
    with (dest / "sft.jsonl").open("w", encoding="utf8") as out, \
            (dest / "sft.index.jsonl").open("w", encoding="utf8") as idx:
        for suite, row, trace in episodes:
            history = []
            for step in trace:
                x = dict(instruction=step["observation"]["instruction"],
                         route=row["route"], object_id=row["object_id"], previous=history)
                y = normalize(step["action"], row["id"])
                # 两个回合若公开历史完全相同，不允许因隐藏故障标签而提前改选动作。
                key = hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).digest()
                require(decisions.setdefault(key, y) == y, f"{row['id']} 同一公开历史出现冲突决策")
                messages = [dict(role="system", content=system), dict(role="user", content=compact(x)),
                            dict(role="assistant", content=compact(y))]
                out.write(compact(dict(messages=messages)) + "\n")
                count += 1
                index = dict(line=count, suite=suite, episode_id=row["id"], step=step["step"],
                             t0=step["t0"], t1=step["t1"], condition=row["condition"], seed=row["seed"])
                idx.write(compact(index) + "\n")
                # 当前结果在写完样本后才进入历史。真值、故障标签、种子均留在训练输入之外。
                history.append(dict(action=y, result=step["result"]))
    return count, len(decisions)


def write_json(file, value):
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main(root):
    episodes, failures, untriggered = [], [], []
    groups, signatures = defaultdict(dict), defaultdict(list)
    conditions, seen = defaultdict(set), set()
    by_route, by_condition = defaultdict(list), defaultdict(list)
    for suite in ("base", "line"):
        rows = json.loads((root / suite / "results.json").read_text(encoding="utf-8-sig"))
        require(isinstance(rows, list) and rows, f"{suite} 缺少回合")
        for row in rows:
            eid, route, cond = row["id"], row["route"], row["condition"]
            group = groups[suite, route, row["object_id"], row["seed"]]
            require((suite, eid) not in seen and cond not in group, f"{suite}/{eid} 重复回合")
            seen.add((suite, eid))
            trace = read_trace(root, suite, row)
            group[cond] = row, audit_trace(row, trace, signatures)
            episodes.append((suite, row, trace))
            conditions[suite, route].add(cond)
            by_route[suite, route].append(row)
            by_condition[suite, route, cond].append(row)
            if not row["success"]:
                failures.append(dict(suite=suite, id=eid, reason=row["reason"], log=row["log"]))
            if cond != "clean" and not row["triggered"]:
                untriggered.append(dict(suite=suite, id=eid))

    audit = audit_pairs(groups, conditions)
    audit["untriggered"] = untriggered
    overall = stats([r for _, r, _ in episodes])
    routes = [dict(suite=s, route=r, **stats(rows)) for (s, r), rows in sorted(by_route.items())]
    rates = [dict(suite=s, route=r, condition=c, **stats(rows))
             for (s, r, c), rows in sorted(by_condition.items())]
    reg = registry(signatures)
    # 所有检查成功后再替换导出文件，不触碰源日志。
    with TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp)
        n, unique = export(tmp, episodes, reg)
        audit["unique_prompts"] = unique
        require(n == overall["steps"] == sum(r["steps"] for r in rates), "决策总数不一致")
        summary = dict(overall=overall, by_route=routes, rates=rates, audit=audit,
                       failures=failures, samples=n)
        write_json(tmp / "summary.json", summary)
        write_json(tmp / "aubo_skills.json", reg)
        with (tmp / "rates.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rates[0]))
            writer.writeheader()
            writer.writerows(rates)
        (root / "rua").mkdir(exist_ok=True)
        for file in tmp.iterdir():
            parent = root if file.name in ("summary.json", "rates.csv") else root / "rua"
            file.replace(parent / file.name)
    print(compact(overall), f"样本 {n}，未配齐组 {len(audit['incomplete_groups'])}，未触发 {len(untriggered)}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
