"""Run only the AUBO transfer cell. Use fresh directories, one policy per process."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import contextlib
import getpass
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from ..scenes import _bind
from ..online.run import INTRO, ITEM, dump, TracePolicy as BaseTrace, Clock as BaseClock
from ..workshop.runtime import CycleAdapter, CyclePolicy, CASES
from ..workshop.judge import sample
from ..workshop.cell import DT
from .geometry import NAMES, asset
from .grasp import Workcell
from .score import RATES, score as judge
from bridge import play as play_rua, registry, CapabilityDescriptor, HostedModelPolicy, compact, INSTRUCTIONS
from flash import Flash, Limit

CONDITIONS = ("compound", "jam")
SIM_LIMIT_S = 90.0


class Adapter(CycleAdapter):
    __init__ = _bind(CycleAdapter.__init__, Workcell=Workcell)


def long_action(**kwargs):
    # A 7 s drive at 1/8 speed takes 56 wall seconds. Protocol time is scored separately.
    kwargs["timeout_s"] = max(kwargs["timeout_s"], 180.0)
    return CapabilityDescriptor(**kwargs)


play = _bind(play_rua, registry=_bind(registry, CapabilityDescriptor=long_action))


class Clock(BaseClock):
    """Physics has one writer. During network/model waits the same 2 ms tick still runs."""

    def __init__(self, sim, mode):
        super().__init__(sim, mode)
        self.rate = RATES[mode]
        if self.rate:
            sim.tick = self.tick

    def lag(self):
        return self.elapsed() * self.rate - (self.sim.d.time - self.start_sim)

    def tick(self):
        lead = DT - self.lag()
        if lead > 0:
            time.sleep(lead / self.rate)
        self.tick0()
        lag = self.lag()
        self.peak_lag = max(self.peak_lag, lag)
        if lag > 0.25:
            if self.since is None:
                self.since = self.elapsed()
            self.longest = max(self.longest, self.elapsed() - self.since)
        else:
            self.since = None
        if self.sim.ticks % 25 == 0:
            self.scheduled.append(
                [round(self.sim.d.time, 4), round(self.elapsed(), 6), round(lag * 1000, 3)]
            )

    def dispatch(self, pool, func, view):
        if not self.rate:
            return func(view)
        future = pool.submit(func, view)
        while not future.done() or self.lag() >= DT:
            lag = self.lag()
            if lag >= DT:
                self.tick()
            elif not future.done():
                time.sleep(min(0.001, (DT - lag) / self.rate))
        return future.result()

    def report(self):
        info = super().report()
        info.update(start_sim_s=round(self.start_sim, 4), rho=self.rate,
                    peak_lag_ms=round(1000 * self.peak_lag, 3) if self.rate else None,
                    infra_valid=self.peak_lag <= 0.25 + 0.25 * self.rate and self.longest < 0.25)
        return info


class TracePolicy(BaseTrace):
    def decide(self, view):
        try:
            return super().decide(view)
        finally:
            row = self.rows[-1]
            self.env.audit.extend((row["before"], row["arrival"]))


def one(root, name, mode, condition, key=None, limit=None, item=ITEM, seed=11):
    path = root / name / mode / condition
    path.mkdir(parents=True, exist_ok=False)
    env = Adapter(item, seed, condition)
    sim = env.sim
    initial = sample(sim, env)
    clock = Clock(sim, mode)
    disclosure = "策略决定期间物理世界暂停。" if mode == "offline" else f"仿真以{clock.rate:g}倍速持续运行，决策和网络耗时也会让物体移动。"
    system = INTRO + disclosure + "\n" + INSTRUCTIONS + compact(dict(sorted(env.caps.items())))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
        channel = None
        if name == "deepseek":
            if not key or limit is None:
                raise ValueError("missing DeepSeek configuration")
            channel = Flash(Path(tmp), key, limit)
            source = HostedModelPolicy(
                sorted(env.caps),
                provider="deepseek",
                system_prompt=system,
                temperature=0.1,
                timeout_sec=40,
            )
            context = channel.connect()
        elif name == "rule":
            source = CyclePolicy(item)
            context = contextlib.nullcontext()
        else:
            raise ValueError(name)
        wrapped = TracePolicy(source, env, clock, pool)
        with context:
            rt, v = play(env, wrapped, Path(tmp))
        clock_info = clock.report()
        calls = channel.calls if channel else []
    rows = wrapped.rows
    for i, row in enumerate(rows):
        if channel and i < len(calls):
            call = calls[i]
            if call["request"]["view"] != row["view"]:
                raise ValueError("provider view mismatch")
            row["provider"] = {k: v for k, v in call.items() if k not in ("request", "response_id")}
        if i < len(rt.turns):
            turn = rt.turns[i]
            assert turn["capability"] == row["choice"]["capability"]
            row.update(
                action_start=turn["t0"],
                action_end=turn["t1"],
                result=turn["result"],
                verified=turn["physical_effect_verified"],
            )
        row["after"] = rows[i + 1]["before"] if i + 1 < len(rows) else sample(sim, env)
    final = sample(sim, env)
    finish = {"claimed": v.claimed_success, "failure": v.failure}
    service_error = any("error" in c and "response" not in c for c in calls)
    evidence = env.audit + [final]
    score = judge(evidence, condition, finish, clock_info, provider_error=service_error)
    ret = dict(
        policy=name,
        mode=mode,
        condition=condition,
        item=env.sim.item['object_id'],
        seed=seed,
        budget={"decision_cap": 32, "simulation_s": SIM_LIMIT_S, "time_rule": "post-hoc deadline"},
        task=env.task,
        system=system if channel else None,
        capabilities=sorted(env.caps),
        model=sorted({c["model_returned"] for c in calls if c.get("model_returned")}),
        usage={
            k: sum((c.get("usage") or {}).get(k, 0) for c in calls)
            for k in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens")
        },
        api_calls=len(calls),
        decisions=len(rows),
        actions=len(rt.turns),
        clock=clock_info,
        finish=finish,
        provider_error=service_error,
        grasp_log=sim.grasp_log,
        evidence=evidence,
        score=score,
        initial=initial,
        final=final,
        reached_faults=list(dict.fromkeys(env.faults + (["jam"] if "jam" in final["events"] else []))),
        alerts=sim.alerts,
        steps=rows,
    )
    t, q, vel, u, f = map(np.asarray, zip(*sim.hist))
    np.savez_compressed(path / "motion.npz", time=t, qpos=q, qvel=vel, ctrl=u, flags=f)
    dump(path / "record.tmp", ret)
    (path / "record.tmp").replace(path / "record.json")
    print(
        "DONE",
        name,
        mode,
        condition,
        score["counted_pass"],
        v.failure,
        len(calls),
        sim.errors,
        flush=True,
    )
    return ret


def task(job):
    root, name, mode, condition, item, seed, key = job
    # Keep concurrent logging and each (process-local) RUA provider hook isolated.
    log = root / f"{name}-{mode}-{condition}.log"
    with log.open("x", encoding="utf8") as out, contextlib.redirect_stdout(out):
        r = one(root, name, mode, condition, key, Limit(32), item, seed)
    return [r["item"], name, mode, condition, r["api_calls"], r["score"]["score"],
            r["score"]["failure_class"], r["clock"]["sim_s"], r["clock"]["peak_lag_ms"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--policy", required=True, choices=["deepseek", "rule"])
    p.add_argument("--mode", choices=(*RATES, "all"), default="all")
    p.add_argument("--condition", choices=(*CASES, "both", "all"), default="both")
    p.add_argument("--item", default="018", choices=(*NAMES, "all"))
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not 1 <= a.jobs <= 8:
        p.error("choose 1-8 workers")
    if a.policy == "deepseek" and (a.item == "all" or a.condition == "all"):
        p.error("select one object and at most two cases per API run")
    modes = ("low", "medium", "realtime", "offline") if a.mode == "all" else [a.mode]
    cases = {"both": CONDITIONS, "all": CASES}.get(a.condition, [a.condition])
    key = None
    if a.policy == "deepseek":
        key = (os.getenv("DEEPSEEK_API_KEY") or getpass.getpass("Private API key (hidden): ")).strip()
        if not key:
            p.error("missing credential")
    jobs = []
    for short in NAMES if a.item == "all" else [a.item]:
        root = a.out / short if a.item == "all" else a.out
        root.mkdir(parents=True, exist_ok=True)
        for mode in modes:
            for c in cases:
                if (root / a.policy / mode / c).exists():
                    p.error("choose a fresh run directory")
                jobs.append((root, a.policy, mode, c, asset(short)["object_id"], a.seed, key))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for row in pool.map(task, jobs):
            print(*row, flush=True)


if __name__ == "__main__":
    main()
