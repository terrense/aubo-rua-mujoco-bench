"""Counterfactuals at exact logged LLM decision boundaries. No network requests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from .run import CycleAdapter, CyclePolicy, ITEM, sample, grade, Finish, dump, play
from .report import load
from tempfile import TemporaryDirectory

# Number of initial DeepSeek decisions retained, first replacement wait, subsequent waits (ms).
PLAN = [
    ("compound", "paused", 15, 2, 2),
    ("compound", "realtime", 15, 2, 2),
    ("compound", "realtime", 15, "measured", 2),
    ("compound", "realtime", 14, 2, 2),
    ("jam", "paused", 10, 2, 2),
    ("jam", "realtime", 10, "measured", 2),
    ("jam", "realtime", 10, 2, 2),
]


class Branch(CyclePolicy):
    def __init__(self, env, trace, prefix, first, rest):
        super().__init__(ITEM)
        self.env, self.trace = env, trace
        self.prefix, self.first, self.rest = prefix, first, rest
        self.rows = []

    def decide(self, view):
        j = len(self.rows)
        env = self.env
        s = env.sim
        before = sample(s, env)
        decision = super().decide(view)
        action = "finish" if isinstance(decision, Finish) else decision.capability
        if j <= self.prefix:
            old = self.trace["steps"][j]
            assert before == old["before"] and view["payload"] == old["view"]["payload"]
        if j < self.prefix:
            assert action == old["choice"]["capability"] and old["choice"]["arguments"] == {}
        ms = (
            old["sim_age_ms"]
            if j < self.prefix or (j == self.prefix and self.first == "measured")
            else self.first
            if j == self.prefix
            else self.rest
        )
        s.wait(ms / 1000)
        arrival = sample(s, env)
        if j < self.prefix:
            assert arrival == old["arrival"]
        self.rows.append(dict(step=j + 1, action=action, ms=ms, before=before, arrival=arrival))
        return decision


def trial(job):
    root, (case, mode, n, first, rest) = job
    original = load(root / "deepseek" / mode / case / "record.json")
    env = CycleAdapter(ITEM, 0, case)
    ctrl = Branch(env, original, n, first, rest)
    with TemporaryDirectory() as tmp:
        rt, v = play(env, ctrl, Path(tmp))
    for row, turn in zip(ctrl.rows, rt.turns):
        row["result"] = turn["result"]
        if row["step"] <= n:
            assert turn["result"] == original["steps"][row["step"] - 1]["result"]
    final = sample(env.sim, env)
    score = grade(env.audit + [final])
    ok = bool(
        (score["safe_stop"] if case == "jam" else score["cycle"])
        and v.claimed_success is (case != "jam")
        and not v.failure
    )
    return dict(
        case=case,
        mode=mode,
        prefix=n,
        first_ms=ctrl.rows[n]["ms"],
        rest_ms=rest,
        matched=True,
        claim=v.claimed_success,
        passed=ok,
        steps=ctrl.rows,
        final=final,
        score=score,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(trial, [(args.root, plan) for plan in PLAN]))
    for r in results:
        print(
            r["case"],
            r["mode"],
            r["prefix"],
            r["first_ms"],
            r["passed"],
            r["final"]["drive"],
            r["final"]["tray_m"],
        )
    if args.check:
        if results != load(args.root / "branches.json"):
            raise ValueError("branch mismatch")
    else:
        dump(args.root / "branches.json", results)


if __name__ == "__main__":
    main()
