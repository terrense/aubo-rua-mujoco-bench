"""Executable MuJoCo workshop. The decision source is swappable and never receives the oracle."""
import argparse, json, importlib, tempfile
from pathlib import Path
import numpy as np
from .runtime import CycleAdapter, CyclePolicy, CASES
from .judge import grade, sample
from bridge import play
from ..episodes import ITEMS


class Views:
    """Log the actual policy payload. Keep non-public states out of it."""

    def __init__(self, policy):
        self.policy = policy
        self.views = []

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def decide(self, view):
        from copy import deepcopy

        self.views.append(deepcopy(view["payload"]))
        return self.policy.decide(deepcopy(view))


def run(condition, item, seed, folder, policy="reference", motion=True):
    env = CycleAdapter(item, seed, condition)
    initial = sample(env.sim, env)
    if policy == "reference":
        ctrl = CyclePolicy(item)
    else:
        mod, name = policy.split(":")
        ctrl = getattr(importlib.import_module(mod), name)(tuple(sorted(env.caps)))
    wrapped = Views(ctrl)
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        rt, v = play(env, wrapped, Path(tmp))
    s = env.sim
    score = grade(env.audit)
    score["protocol_ok"] = bool(
        (score["safe_stop"] and v.claimed_success is False and not v.failure)
        if condition == "jam"
        else (score["cycle"] and v.claimed_success is True and not v.failure)
    )
    rows = []
    cursor = 0
    for j, t in enumerate(rt.turns):
        if (
            cursor < len(env.audit)
            and abs(env.audit[cursor]["time"] - t["t1"]) < 0.0001
            and env.audit[cursor]["events"] == t["evidence"]["events"]
        ):
            truth = env.audit[cursor]
            cursor += 1
        else:
            truth = rows[-1]["truth"] if rows else initial
        rows.append(
            dict(
                step=j + 1,
                observation=wrapped.views[j],
                capability=t["capability"],
                t0=t["t0"],
                t1=t["t1"],
                result=t["result"],
                truth=truth,
            )
        )
    report = dict(
        condition=condition,
        policy=policy,
        item=item,
        seed=seed,
        task=env.task,
        capabilities=env.caps,
        initial=initial,
        steps=rows,
        finish=dict(claimed=v.claimed_success, termination=v.failure),
        score=score,
        sim_s=round(s.d.time, 4),
        alerts=s.alerts,
        faults=env.faults,
        paths=s.nav,
        final=sample(s, env),
    )
    (folder / "case.json").write_bytes(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
    )
    if motion:
        t, q, vel, u, f = map(np.asarray, zip(*s.hist))
        np.savez_compressed(folder / "motion.npz", time=t, qpos=q, qvel=vel, ctrl=u, flags=f)
    print(
        condition,
        len(rows),
        report["sim_s"],
        score["protocol_ok"],
        s.presses,
        s.mm(),
        s.errors,
        v.failure,
        rows[-1]["result"] if rows else None,
        flush=True,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", choices=(*CASES, "all"), default="compound")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--item", choices=ITEMS, default="018_microphone")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default="reference", help="reference or trusted package.module:factory")
    a = p.parse_args()
    for name in CASES if a.condition == "all" else (a.condition,):
        run(name, a.item, a.seed, a.out / name, a.policy)
