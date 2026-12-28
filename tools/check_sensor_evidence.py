"""Offline D01 negative controls against sealed evidence. Never modify the evidence tree."""
import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

from show_sensor_run import check_pair, compare_cases, isolation
from benchmark.pairing import sensor_audit as audit
from benchmark.pairing.shared.wire import read, records, write, require, verify


def challenge(gate, root):
    start = verify(root)
    check_pair(gate, root, read(root / "run.json"))
    checked = []

    def reject(name, fn):
        try:
            fn()
        except ValueError as e:
            checked.append(dict(test=name, rejected=str(e)))
            return
        raise AssertionError("unexpected acceptance: " + name)

    plan = records(root / "hosted" / "plan.jsonl")
    reject("missing case", lambda: compare_cases(plan[:-1], plan))
    reject("different order", lambda: compare_cases(plan[::-1], plan))
    changed = copy.deepcopy(plan)
    changed[0]["clock"] = "1" if changed[0]["clock"] != "1" else "0"
    reject("different clock", lambda: compare_cases(changed, plan))
    changed = copy.deepcopy(plan)
    changed[0]["budget"] += 1
    reject("larger budget", lambda: compare_cases(changed, plan))
    changed = copy.deepcopy(plan)
    changed[0]["episode_id"] = changed[1]["episode_id"]
    reject("reuse episode", lambda: compare_cases(changed, plan))

    security = read(root / "isolation.json")
    security[0]["checks"].pop("net")
    with patch("show_sensor_run.read", return_value=security):
        reject("omitted network check", lambda: isolation(root))
    security = read(root / "isolation.json")
    security[1]["runtime"]["uid"] = 0
    with patch("show_sensor_run.read", return_value=security):
        reject("privileged guest", lambda: isolation(root))

    def episode(c):
        return root / "hosted" / "episodes" / c["episode_id"]

    def with_forecast(c):
        return any(
            "forecast" in json.loads(x["request"]["messages"][1]["content"])
            for x in records(episode(c) / "calls.jsonl")
        )

    selected = next((c for c in plan if with_forecast(c)), plan[0])
    folder = episode(selected)
    logs = records(folder / "calls.jsonl")
    require(
        len(logs) > 1 and audit.audit_calls(folder, "hosted", set()) == len(logs), "clean receipt audit"
    )

    def mutate(name, file, change):
        data = records(folder / file)
        change(data)

        def proxy(p):
            return data if p == folder / file else records(p)

        with patch.object(audit, "records", side_effect=proxy):
            reject(name, lambda: audit.audit_calls(folder, "hosted", set()))

    def user_change(logs, field):
        for event in logs:
            msg = event["request"]["messages"][1]
            x = json.loads(msg["content"])
            if field == "forecast" and field not in x:
                continue
            if field == "forecast":
                x[field] = [
                    {"skill": "inspect", "samples": 1000, "status": "observed", "changes": {"score": 1}}
                ]
            else:
                x["view"]["obs"][field] = selected.get(field, "forged")
            msg["content"] = json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            return
        raise RuntimeError("required event missing")

    for field in ("seed", "variant", "score", "mujoco_start_qpos"):
        mutate(
            "private field in model input: " + field, "calls.jsonl", lambda data: user_change(data, field)
        )
    if with_forecast(selected):
        mutate("invented prediction", "calls.jsonl", lambda data: user_change(data, "forecast"))
    mutate(
        "altered system instructions",
        "calls.jsonl",
        lambda rows: rows[0]["request"]["messages"][0].update(content="extra instruction"),
    )
    mutate(
        "inserted sensor in guest frame",
        "frames.jsonl",
        lambda rows: rows[0]["sensors"].update(holding=True),
    )
    mutate(
        "altered observation in guest frame",
        "frames.jsonl",
        lambda rows: rows[0]["sensors"].update(dock_switch=not rows[0]["sensors"]["dock_switch"]),
    )
    mutate("reused model response identifier", "calls.jsonl", lambda rows: rows[1].update(id=rows[0]["id"]))
    mutate("omitted model delay", "calls.jsonl", lambda rows: rows[0].update(elapsed_ns=10 ** 18))
    mutate(
        "substituted model action",
        "calls.jsonl",
        lambda rows: rows[0].update(raw='{"capability":"cell.wait","arguments":{"ticks":111}}'),
    )
    mutate("extra response", "calls.jsonl", lambda rows: rows.append(rows[-1]))
    require(start == verify(root), "run changed")
    return dict(digest=start, original_ok=True, rejected=len(checked), tests=checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gate", "run", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "fresh file")
    report = challenge(args.gate, args.run)
    write(args.output, report)
    print("in-memory negative controls rejected", report["rejected"])
