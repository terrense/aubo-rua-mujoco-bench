"""MuJoCo 1.1 handoff challenge. Offline RUA plans, independent evidence grading."""
import argparse
import json
import gzip
import hashlib
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .judge import TASKS, grade, witnesses, synthetic_cases
from .world import Adapter, FACTORS, ITEMS, BEAM
from baseline import yaw_deg
from bridge import play, Decide
from agent_harness.agent.policies import PlanMacroPolicy


class OrderPolicy(PlanMacroPolicy):
    """Only the final branch is chosen from an observed receipt; everything else is a fixed script."""

    def decide(self, view):
        d = super().decide(view)
        if isinstance(d, Decide) and d.capability == "i5h.turn_plus":
            last = view["payload"]["history"][-1]
            if last["capability"] != "station.read_order":
                raise ValueError("missing work order")
            if last["result"]["order_deg"] == -22:
                return Decide("i5h.turn_minus", {})
        return d


def suite():
    for asset in ITEMS:
        for task in TASKS[:5]:
            yield task, asset, 11, "nominal", None, False
    yield "joint_carry", BEAM, 11, "nominal", None, False
    for item in ("018_microphone", "032_screwdriver"):
        for factor in FACTORS[1:]:
            yield "forward", item, 11, factor, None, False
        for order in (-22, 22):
            yield "conditional", item, 11, "nominal", order, False
    # Real negative control. The policy ignores the minus sign and executes +22 degrees.
    yield "conditional", "018_microphone", 11, "nominal", -22, True


def evaluate(config, return_sim=False):
    task, item, seed, factor, order, ignore = config
    env = Adapter(task, item, seed, factor, order)
    name = "__".join(map(str, config))
    policy = (OrderPolicy if task == "conditional" and not ignore else PlanMacroPolicy)(
        [(action, {}) for action in env.plan()]
    )
    s = env.sim
    initial = s.d.qpos.copy()
    with tempfile.TemporaryDirectory() as tmp:
        rt, outcome = play(env, policy, Path(tmp))
    log = witnesses(s.log)
    score = grade(task, log, s.errors)
    steps = [{k: v for k, v in t.items() if k not in ("command_id", "evidence")} for t in rt.turns]
    body = s.m.body("payload").id
    result = dict(
        id=name,
        task=task,
        item=item,
        seed=seed,
        factor=factor,
        order_deg=order,
        ignore_order_control=ignore,
        instruction=env.task,
        policy=type(policy).__name__,
        initial_qpos=initial.tolist(),
        initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
        mass_kg=float(s.m.body_mass[body]),
        center_of_mass_m=s.m.body_ipos[body].tolist(),
        payload_friction=float(s.m.geom("slice0").friction[0]),
        pad_friction=float(s.m.geom("i5H_jaw1_pad").friction[0]),
        extents_m=s.item["extents"],
        camera_xyz=s.m.camera("overhead").pos.tolist(),
        camera_fovy_deg=float(s.m.camera("overhead").fovy[0]),
        light_diffuse=s.m.light_diffuse.tolist(),
        grip_extrema={str(i): v if v[0] <= v[1] else None for i, v in s.contact_span.items()},
        final_xyz=s.d.qpos[-7:-4].tolist(),
        final_yaw_deg=yaw_deg(s.d.qpos[-4:]),
        goal_yaw_deg=float(np.degrees(s.goal_yaw)),
        goal_xy_m=s.goal_xy,
        claimed=outcome.claimed_success,
        termination=outcome.failure,
        sim_errors=s.errors,
        steps=steps,
        segments=log,
        score=score,
    )
    if return_sim:
        return result, s
    return result


def summary(rows):
    cases = [r for r in rows if not r["ignore_order_control"]]
    scores = {}
    for group in ("task", "factor"):
        scores[group] = {}
        for key in sorted(set(x[group] for x in cases)):
            sub = [x for x in cases if x[group] == key]
            scores[group][key] = dict(cases=len(sub), passed=sum(x["score"]["success"] for x in sub))
    return dict(
        episodes=len(cases),
        successes=sum(x["score"]["success"] for x in cases),
        failed=[x["id"] for x in cases if not x["score"]["success"]],
        physical_negative_controls=sum(x["ignore_order_control"] for x in rows),
        synthetic_examples=len(synthetic_cases()),
        grouped=scores,
    )


def write(path, value):
    path.write_bytes(
        (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8")
    )


def audit(folder):
    rows = [
        json.loads(line)
        for line in gzip.decompress((folder / "evidence.jsonl.gz").read_bytes()).splitlines()
    ]
    if [x["id"] for x in rows] != ["__".join(map(str, c)) for c in suite()]:
        raise ValueError("manifest drift")
    for row in rows:
        if grade(row["task"], row["segments"], row["sim_errors"]) != row["score"]:
            raise ValueError(row["id"])
    pairs = [r for r in rows if r["task"] == "conditional" and r["item"] == "018_microphone"]
    if len({x["initial_sha256"] for x in pairs}) != 1:
        raise ValueError("unmatched work order poses")
    if not (pairs[0]["steps"][:8] == pairs[1]["steps"][:8] == pairs[2]["steps"][:8]):
        raise ValueError("pre-order histories differ")
    if pairs[-1]["score"]["success"] or abs(pairs[-1]["final_yaw_deg"] - 22) > 3:
        raise ValueError("wrong-order control did not reach the opposing orientation")
    if json.loads((folder / "synthetic.json").read_bytes()) != synthetic_cases():
        raise ValueError("synthetic grading changed")
    report = summary(rows)
    if json.loads((folder / "summary.json").read_bytes()) != report:
        raise ValueError("statistics changed")
    print(json.dumps(report, ensure_ascii=False))


def run(folder, jobs):
    folder.mkdir(exist_ok=False, parents=True)
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for r in pool.map(evaluate, list(suite())):
            rows.append(r)
            if not r["score"]["success"] or len(rows) % 10 == 0:
                print(len(rows), r["id"], r["score"]["missing"], r["score"]["violations"], flush=True)
    data = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for r in rows
    )
    (folder / "evidence.jsonl.gz").write_bytes(gzip.compress(data.encode("utf8"), mtime=0))
    write(folder / "summary.json", summary(rows))
    write(folder / "synthetic.json", synthetic_cases())
    write(
        folder / "work_orders.json",
        [r for r in rows if r["task"] == "conditional" and r["item"] == "018_microphone"],
    )
    audit(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--audit", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.audit:
        audit(a.audit)
    else:
        run(a.out, a.jobs)
