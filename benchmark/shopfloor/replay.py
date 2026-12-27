"""Reintegrate every action in MuJoCo, then try cue-triggered substitutions without API calls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
from pathlib import Path
import tempfile

import numpy as np
from .run import Adapter, CyclePolicy, play, judge, dump, sample, RATES, CONDITIONS
from bridge import Decide, Finish


def same(actual, expected, label):
    if actual != expected:
        raise ValueError(f"non-reproducible {label}")


def cue(trace, name):
    # Choose interventions only from observable receipts, not hidden fault IDs or motor positions.
    for i, row in enumerate(trace["steps"][:-1]):
        r = row.get("result", {})
        if name == "optical":
            if r.get("skill") == "query_camera" and r.get("in_zone"):
                return i + 1
        elif r.get("skill") == "watch" and not r.get("signal"):
            return i + 1
        elif r.get("skill") == "check_run" and r.get("green") and r.get("stopped"):
            return i + 1
    return None


class Replay(CyclePolicy):
    def __init__(self, env, original, fork, cost):
        super().__init__(original["item"])
        self.env, self.original = env, original
        self.fork, self.cost = fork, cost
        self.rows = []

    def decide(self, view):
        i = len(self.rows)
        e, sim = self.env, self.env.sim
        before = sample(sim, e)
        if i <= self.fork:
            old = self.original["steps"][i]
            same(before, old["before"], f"decision state {i+1}")
            same(view["payload"], old["view"]["payload"], f"public observation {i+1}")
        if i < self.fork:
            ms = old["sim_age_ms"]
            args = dict(old["choice"])
            decision = Finish(**args) if args.pop("finish", False) else Decide(**args)
        else:
            if i == self.fork:
                # Initialize the receipt-driven expert from published history, even after
                # a prefix different from what that expert would have chosen.
                hist = view["payload"]["history"]
                rs = [h["result"] for h in hist if h["result"].get("status") == "completed"]
                last = rs[-1]
                self.policy.last = last["skill"], last["arm"]
                self.policy.count = Counter(r["skill"] for r in rs)
            ms = old["sim_age_ms"] if self.cost == "first_measured" and i == self.fork else self.cost_ms
            last = view["payload"]["history"][-1]["result"]
            if last.get("skill") == "check_run" and last.get("green") and last.get("stopped"):
                self.policy.blocked = True
                self.policy.emit("press_stop", "i5H", "绿灯且静止，撤销驱动")
                decision = Decide("i5h.press", {}, "绿灯且静止，撤销驱动")
            else:
                decision = super().decide(view)
        sim.wait(ms / 1000)
        arrival = sample(sim, e)
        e.audit.extend((before, arrival))
        if i < self.fork:
            same(arrival, old["arrival"], f"arrival {i+1}")
        choice = dataclasses.asdict(decision)
        if isinstance(decision, Finish):
            choice["finish"] = True
        self.rows.append(dict(step=i + 1, before=before, arrival=arrival,
                              choice=choice, sim_age_ms=ms, latency_ms=None, view=view))
        return decision

    @property
    def cost_ms(self):
        return 0 if self.original["mode"] == "offline" else 2


def replay(trace, variant, where=None):
    literal = variant == "replay"
    fork = len(trace["steps"]) if literal else cue(trace, variant)
    if fork is None:
        return None
    env = Adapter(trace["item"], trace["seed"], trace["condition"])
    sim = env.sim
    same(sample(sim, env), trace["initial"], "initial state")
    policy = Replay(env, trace, fork, variant)
    with tempfile.TemporaryDirectory() as folder:
        rt, verdict = play(env, policy, Path(folder))
    final = sample(sim, env)
    for i, row in enumerate(policy.rows):
        if i < len(rt.turns):
            t = rt.turns[i]
            row.update(result=t["result"], verified=t["physical_effect_verified"],
                       action_start=t["t0"], action_end=t["t1"])
        row["after"] = policy.rows[i+1]["before"] if i+1 < len(policy.rows) else final
        if i < fork:
            old = trace["steps"][i]
            for field in ("result", "verified", "after", "action_start", "action_end"):
                same(row.get(field), old.get(field), f"{field} {i+1}")
    finish = dict(claimed=verdict.claimed_success, failure=verdict.failure)
    sim_s = round(final["time"] - trace["initial"]["time"], 4)
    # Synthetic forks have no measured wall clock or AT. Use the original clock only for exact replays.
    clock = trace["clock"] if literal else dict(mode="offline", wall_s=0, sim_s=sim_s, infra_valid=True,
                                                monitor=[], start_sim_s=trace["initial"]["time"], synthetic=True)
    score = judge(env.audit + [final], trace["condition"], finish, clock)
    if literal:
        same(final, trace["final"], "final state")
        same(finish, trace["finish"], "declaration")
        same(score, trace["score"], "judgement")
    summary = dict(source=trace["policy"], mode=trace["mode"], condition=trace["condition"],
                   variant=variant, matched_actions=fork, original_pass=trace["score"]["counted_pass"],
                   passed=score["counted_pass"], delivery=score["delivery"], safe_stop=score["safe_stop"],
                   first_ms=None if literal else policy.rows[fork]["sim_age_ms"],
                   next_ms=None if literal else policy.cost_ms, points=score["score"], sim_s=sim_s,
                   failure=score["failure_class"], drive=final["drive"], tray_m=final["tray_m"],
                   suffix=[r["choice"].get("capability", "finish") for r in policy.rows[fork:]])
    if where is not None and not literal:
        where.mkdir(parents=True, exist_ok=True)
        out = dict(policy="counterfactual", seed=trace["seed"], item=trace["item"], mode=trace["mode"],
                   condition=trace["condition"], initial=trace["initial"], final=final, alerts=sim.alerts,
                   score=score, clock=clock, finish=finish, fork=summary, steps=policy.rows, api_calls=0,
                   decisions=len(policy.rows), actions=len(rt.turns), evidence=env.audit + [final],
                   task=env.task, grasp_log=sim.grasp_log, model=[], reached_faults=env.faults)
        if variant == "early" and trace["mode"] == "realtime":
            t, q, vel, u, f = map(np.asarray, zip(*sim.hist))
            np.savez_compressed(where / "motion.npz", time=t, qpos=q, qvel=vel, ctrl=u, flags=f)
        dump(where / "record.json", out)
    return summary


def case(job):
    root, name, mode, condition, variant = job
    path = root / "runs" / name / mode / condition / "record.json"
    trace = json.loads(path.read_bytes())
    row = replay(trace, variant, root / "counterfactual" / mode / condition / variant)
    if row:
        print(name, mode, condition, variant, row["matched_actions"], row["passed"], row["failure"], flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--mode", choices=[*RATES, "all"], default="all")
    a = p.parse_args()
    jobs = []
    modes = list(RATES) if a.mode == "all" else [a.mode]
    for mode in modes:
        for condition in CONDITIONS:
            variants = ["early", "replay"]
            if mode != "offline":
                variants.append("first_measured")
            if condition == "compound":
                variants.append("optical")
            jobs.extend((a.root, "deepseek", mode, condition, v) for v in variants)
            jobs.append((a.root, "rule", mode, condition, "replay"))
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = [row for row in pool.map(case, jobs) if row]
    dump(a.root / f"replay-{a.mode}.json", rows)


if __name__ == "__main__":
    main()
